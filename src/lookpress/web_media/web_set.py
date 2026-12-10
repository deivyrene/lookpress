"""Use case: one real product photo -> the whole web/social set (ecommerce, lifestyle, on-model, posts,
story, banner).

Fidelity by design:
- The ecommerce shot and, by default, every social format are built from a background-removed
  cut-out of the real photo, composited locally. The print and collar logo are only scaled.
- AI is used only when asked: a lifestyle scene (`lifestyle_scene`), the garment worn by a model
  (`on_model`) and, optionally, outpainted margins. Assets derived from an AI image carry the
  fidelity warnings of `EditFromPhoto`.

Every output is stored and recorded in history (one design per format); paid steps are charged
to the cost ledger and checked against today's budget before any call. Once that check passes, the
background removal and the AI edits run concurrently, and a failing step only drops the formats that
depend on it (reported as warnings): a late failure never throws away the paid steps.
"""

import asyncio
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from lookpress.core.application.edit_from_photo import (
    EditFromPhoto,
    EditMode,
    PhotoEditRequest,
    PhotoEditResult,
)
from lookpress.core.application.generate_variants import BudgetExceededError
from lookpress.core.domain import BrandKit, Design, OutputProfile, ProfileRegistry, Variant
from lookpress.core.ports import (
    AssetStorage,
    BackgroundRemover,
    CostLedger,
    GenerationRepository,
    ImageEditor,
)
from lookpress.web_media.adapt_formats import FillStrategy, WebAsset, adapt_formats
from lookpress.web_media.compose_overlay import OverlayContent
from lookpress.web_media.on_model_backgrounds import DEFAULT_BACKGROUND, on_model_scene
from lookpress.web_media.on_model_poses import DEFAULT_POSE, get_pose
from lookpress.web_media.product_shot import cut_out_product

ECOMMERCE = "ecommerce"
LIFESTYLE = "lifestyle"
ON_MODEL = "on_model"
AI_EDIT_FORMATS = (LIFESTYLE, ON_MODEL)  # whole-image AI edits of the real photo, never outpainted
DEFAULT_WEB_FORMATS: tuple[str, ...] = (ECOMMERCE, "ig_post_4x5", "ig_post_1x1", "story", "banner_hero")
REMOVE_BACKGROUND_MODEL = "remove-background"
DEFAULT_MAX_CONCURRENT_EDITS = 3  # AI edits in flight at once (one per pose, plus lifestyle)
HISTORY_TEMPLATE_ID = "web_set"


@dataclass(frozen=True)
class WebSetRequest:
    photo: bytes = field(repr=False)
    media_type: str = "image/png"
    name: str = "product"
    formats: Sequence[str] = DEFAULT_WEB_FORMATS
    lifestyle_scene: str = ""
    on_model: bool = False  # adds the on-model format: the garment worn by a model (AI edit)
    model_description: str = ""  # who wears the garment; empty = the editor's neutral default
    background_preset: str = DEFAULT_BACKGROUND  # on-model background, made in the same AI edit
    on_model_scene: str = ""  # free-text background, used only by the custom preset
    poses: Sequence[str] = (DEFAULT_POSE,)  # on-model pose ids: one AI edit (and output) per pose
    film_grain: bool = True  # subtle local grain on on-model outputs (free)
    social_base: Literal["cutout", "lifestyle"] = "cutout"
    fill: FillStrategy | str = FillStrategy.SOLID
    background: str | None = None
    overlay: OverlayContent | None = None
    editor_provider: str = "openrouter"
    editor_model: str | None = None
    brand_kit: BrandKit | None = None  # overrides the use case's default kit (e.g. edited in the UI)


@dataclass(frozen=True)
class WebSetResult:
    assets: list[WebAsset]
    files: dict[str, str]
    lifestyle: PhotoEditResult | None
    warnings: list[str]  # set-level warnings plus every asset's own, deduplicated
    cost_usd: float
    on_model: PhotoEditResult | None = None  # the first successful pose
    on_model_poses: dict[str, PhotoEditResult] = field(default_factory=dict)  # by pose id


class BuildWebSet:
    def __init__(
        self,
        profiles: ProfileRegistry,
        storage: AssetStorage,
        *,
        brand_kit: BrandKit | None = None,
        background_remover: BackgroundRemover | None = None,
        edit_from_photo: EditFromPhoto | None = None,
        editors: Mapping[str, ImageEditor] | None = None,
        ledger: CostLedger | None = None,
        repository: GenerationRepository | None = None,
        max_concurrent_edits: int = DEFAULT_MAX_CONCURRENT_EDITS,
    ) -> None:
        if max_concurrent_edits < 1:
            raise ValueError("max_concurrent_edits must be at least 1")
        self._profiles = profiles
        self._storage = storage
        self._brand_kit = brand_kit
        self._remover = background_remover
        self._edit = edit_from_photo
        self._editors = editors or {}
        self._ledger = ledger
        self._repository = repository
        self._max_concurrent_edits = max_concurrent_edits

    async def __call__(self, request: WebSetRequest) -> WebSetResult:
        """Raises `KeyError` for an unknown format, pose or background, `ValueError` for a lifestyle
        request without a scene or for an AI edit without an editor, and `BudgetExceededError`
        before any paid call when over budget.

        After that check nothing raises: a failing paid step (background removal, an AI edit), a
        format that fails to render or store, or a failing history save is reported as a warning
        that keeps the original error, and the rest of the set is still returned. Cancellation is
        the exception: it is re-raised once every pending paid step is stopped and the edits that
        already finished (and were charged) are saved to history."""
        fill = FillStrategy(request.fill)
        formats = _formats(request)
        scene = request.lifestyle_scene.strip()
        if LIFESTYLE in formats and not scene:
            raise ValueError("the lifestyle format needs a lifestyle_scene")
        if request.social_base == "lifestyle" and not scene:
            raise ValueError("social_base='lifestyle' needs a lifestyle_scene")
        if (scene or ON_MODEL in formats) and self._edit is None:
            raise ValueError(
                "a lifestyle scene or an on-model photo needs an image editor (configure OpenRouter)"
            )
        profiles = {pid: self._profiles.get(pid) for pid in formats}
        # The on-model pose and background ids are checked (here, before any paid call) only when
        # an on-model photo is asked for; otherwise they are ignored.
        outputs = _outputs(request, formats)
        model_scene = ""
        if ON_MODEL in formats:
            model_scene = on_model_scene(request.background_preset, request.on_model_scene)
        self._check_budget(request)
        brand_kit = request.brand_kit or self._brand_kit

        warnings: list[str] = []
        edits: dict[str, PhotoEditResult] = {}  # filled as each paid edit finishes
        needs_cutout = any(_uses_cutout(pid, request) for pid in formats)
        steps = [
            asyncio.ensure_future(
                self._product_base(request, warnings) if needs_cutout else _no_cutout(request)
            ),
            asyncio.ensure_future(
                self._ai_edits(request, outputs, profiles, scene, model_scene, brand_kit, edits, warnings)
            ),
        ]
        try:
            cutout, _ = await asyncio.gather(*steps)
        except BaseException:  # cancellation and the like: stop every step, keep what was paid
            for step in steps:
                step.cancel()
            await asyncio.gather(*steps, return_exceptions=True)
            for key, _pid in outputs:
                if key in edits:
                    self._save_history(edits[key].design, key, warnings)
            raise
        lifestyle = edits.get(LIFESTYLE)
        edit_costs = {key: edit.design.total_cost_usd for key, edit in edits.items()}
        base, cutout_cost = cutout if cutout is not None else (None, 0.0)

        assets, files = [], {}
        total = cutout_cost + sum(edit_costs.values())
        charged = cutout_cost  # remove-bg is attributed to the first asset built from the cut-out
        for key, pid in outputs:
            if pid in AI_EDIT_FORMATS and key not in edits:
                continue  # its failed edit is already reported
            if missing := _missing_input(pid, request, base, edits):
                warnings.append(f"{key}: not built because {missing} failed")
                continue
            try:
                asset = await self._render(request, key, profiles[pid], fill, base, edits, brand_kit)
                ref = self._store(request, asset)
            except Exception as exc:  # a late failure must not throw away the paid steps
                warnings.append(f"{key}: could not be built ({_describe(exc)})")
                continue
            extra = charged if _uses_cutout(pid, request) else 0.0
            extra += edit_costs.get(key, 0.0)
            self._save_history(
                self._design(request, asset, ref, asset.cost_usd + extra, edits.get(key)), key, warnings
            )
            files[key] = ref
            if _uses_cutout(pid, request):
                charged = 0.0
            total += asset.cost_usd
            assets.append(asset)
        # Paid edits that were not exported still go to history, so their cost shows there.
        for key, _pid in outputs:
            if key in edits and key not in files:
                self._save_history(edits[key].design, key, warnings)
        # Set-level warnings plus every asset's own (deduplicated, in order) so callers that only
        # read `warnings` still see the AI-fidelity flags of AI-derived assets.
        poses = {pose: edits[key] for key, _pid in outputs if (pose := pose_of_key(key)) and key in edits}
        all_warnings = list(dict.fromkeys([*warnings, *(w for a in assets for w in a.warnings)]))
        return WebSetResult(
            assets=assets,
            files=files,
            lifestyle=lifestyle,
            warnings=all_warnings,
            cost_usd=total,
            on_model=next(iter(poses.values()), None),
            on_model_poses=poses,
        )

    async def _ai_edits(
        self,
        request: WebSetRequest,
        outputs: Sequence[tuple[str, str]],
        profiles: Mapping[str, OutputProfile],
        scene: str,
        model_scene: str,
        brand_kit: BrandKit | None,
        edits: dict[str, PhotoEditResult],
        warnings: list[str],
    ) -> None:
        """Run the requested whole-image AI edits (lifestyle, one per on-model pose) concurrently,
        at most `max_concurrent_edits` at a time, each asked at its profile's aspect ratio. Every
        successful edit is put in `edits` (by output) as soon as it finishes, so a cancellation
        never loses a paid one; a failing edit becomes a warning (with the original error). Once
        all have settled, a non-`Exception` failure (e.g. cancellation) is re-raised."""
        jobs = {key: pid for key, pid in outputs if pid in AI_EDIT_FORMATS}
        if not jobs:
            return
        assert self._edit is not None
        edit = self._edit
        limit = asyncio.Semaphore(self._max_concurrent_edits)

        def options(key: str, pid: str) -> dict:
            if pid == LIFESTYLE:
                return dict(mode=EditMode.LIFESTYLE, scene=scene, brand_kit=brand_kit)
            pose = get_pose(pose_of_key(key) or DEFAULT_POSE)
            return dict(
                mode=EditMode.ON_MODEL,
                scene=model_scene,
                model_description=request.model_description,
                pose=pose.instruction,
                view=pose.view,
            )

        async def run(key: str, pid: str) -> None:
            async with limit:
                edits[key] = await edit(
                    PhotoEditRequest(
                        photo=request.photo,
                        media_type=request.media_type,
                        provider=request.editor_provider,
                        model_id=request.editor_model,
                        profile_id=pid,
                        aspect_ratio=profiles[pid].aspect_ratio,
                        save_to_history=False,  # recorded once, as the exported asset
                        **options(key, pid),
                    )
                )

        results = await asyncio.gather(*(run(key, pid) for key, pid in jobs.items()), return_exceptions=True)
        fatal: BaseException | None = None
        for key, result in zip(jobs, results, strict=True):
            if isinstance(result, Exception):
                warnings.append(f"{key}: AI edit failed ({_describe(result)})")
            elif isinstance(result, BaseException):  # cancellation and the like
                fatal = fatal or result
        if fatal is not None:
            raise fatal

    def _save_history(self, design: Design, pid: str, warnings: list[str]) -> None:
        """Record a design; a failing repository never discards the (possibly paid) set."""
        if self._repository is None:
            return
        try:
            self._repository.save(design)
        except Exception as exc:
            warnings.append(f"{pid}: could not be saved to history ({_describe(exc)})")

    async def _product_base(self, request: WebSetRequest, warnings: list[str]) -> tuple[bytes, float] | None:
        """The cut-out (and its cost), the raw photo without a remover, or None when removal fails."""
        if self._remover is None:
            warnings.append(
                "no background remover configured (Stability): the whole photo is used as is; "
                "ecommerce shots will keep the original background"
            )
            return request.photo, 0.0
        try:
            cutout, call = await cut_out_product(request.photo, self._remover)
        except Exception as exc:
            warnings.append(f"background removal failed ({_describe(exc)})")
            return None
        cost = call.cost_usd or 0.0
        if self._ledger is not None and call.cost_usd is not None:
            self._ledger.record(provider=call.provider, model_id=call.model_id, cost_usd=call.cost_usd)
        buf = io.BytesIO()
        cutout.save(buf, format="PNG")
        return buf.getvalue(), cost

    async def _render(
        self,
        request: WebSetRequest,
        key: str,
        profile: OutputProfile,
        fill: FillStrategy,
        base: bytes | None,
        edits: Mapping[str, PhotoEditResult],
        brand_kit: BrandKit | None,
    ) -> WebAsset:
        editor = self._editors.get(request.editor_provider)
        lifestyle = edits.get(LIFESTYLE)
        pid = profile.id
        if pid == ECOMMERCE:
            assert base is not None  # guarded by `_missing_input`
            # Clean catalog shot: the real cut-out on the profile's white, no text, no AI.
            [asset] = await adapt_formats(base, [profile])
        elif pid in AI_EDIT_FORMATS:
            # The AI image (asked at the profile's aspect), cover-cropped when it is slightly
            # off; blurred bands only when cropping would lose too much of the scene.
            edit = edits[key]
            grain = pid == ON_MODEL and request.film_grain
            [asset] = await adapt_formats(
                edit.image.data, [profile], fill=FillStrategy.CROP, film_grain=grain
            )
            asset = replace(asset, output_id=key if key != pid else "", pose=pose_of_key(key))
            return _with_warnings(asset, edit.warnings)
        elif request.social_base == "lifestyle":
            assert lifestyle is not None
            [asset] = await adapt_formats(
                lifestyle.image.data,
                [profile],
                fill=FillStrategy.BLUR if fill is FillStrategy.SOLID else fill,
                background=request.background,
                overlay=request.overlay,
                brand_kit=brand_kit,
                editor=editor,
                editor_model=request.editor_model,
                ledger=self._ledger,
            )
        else:
            assert base is not None  # guarded by `_missing_input`
            [asset] = await adapt_formats(
                base,
                [profile],
                fill=fill,
                background=request.background,
                overlay=request.overlay,
                brand_kit=brand_kit,
                editor=editor,
                editor_model=request.editor_model,
                ledger=self._ledger,
            )
        if lifestyle is not None and request.social_base == "lifestyle":
            asset = _with_warnings(asset, lifestyle.warnings)
        return asset

    def estimate(self, request: WebSetRequest) -> float:
        """USD the request would spend on paid steps (unknown prices count as zero).

        Mirrors `__call__`: background removal only when a format uses the cut-out, and outpaint
        only for social formats built from an opaque base (the lifestyle scene, or the raw photo
        when there is no background remover); cut-outs are never outpainted."""
        formats = _formats(request)
        estimate = 0.0
        if self._remover is not None and any(_uses_cutout(pid, request) for pid in formats):
            estimate += _price(self._remover, REMOVE_BACKGROUND_MODEL)
        if self._edit is not None:
            per_edit = self._edit.estimate(request.editor_provider, request.editor_model) or 0.0
            estimate += per_edit * sum(pid in AI_EDIT_FORMATS for _, pid in _outputs(request, formats))
        opaque_base = request.social_base == "lifestyle" or self._remover is None
        if (
            FillStrategy(request.fill) is FillStrategy.OUTPAINT
            and opaque_base
            and (editor := self._editors.get(request.editor_provider))
        ):
            outpainted = [p for p in formats if p != ECOMMERCE and p not in AI_EDIT_FORMATS]
            model = request.editor_model or getattr(editor, "default_model", "")
            estimate += _price(editor, model) * len(outpainted)
        return estimate

    def _check_budget(self, request: WebSetRequest) -> None:
        if self._ledger is None:
            return
        estimate = self.estimate(request)
        remaining = self._ledger.remaining_today()
        if estimate > remaining:
            raise BudgetExceededError(estimate, remaining)

    def _store(self, request: WebSetRequest, asset: WebAsset) -> str:
        return self._storage.save(asset.data, name=f"{request.name}-{asset.key}", media_type=asset.media_type)

    @staticmethod
    def _design(
        request: WebSetRequest, asset: WebAsset, ref: str, cost: float, edit: PhotoEditResult | None
    ) -> Design:
        model_id, provider = f"web/{asset.strategy}", "local"
        if edit is not None:  # an AI-edit format: credit the model that made the image
            model_id, provider = edit.image.model_id, edit.image.provider
        return Design(
            prompt=f"web set '{request.name}': {asset.key} ({asset.strategy})",
            profile_id=asset.profile_id,
            template_id=HISTORY_TEMPLATE_ID,
            variants=[
                Variant(
                    model_id=model_id,
                    provider=provider,
                    image_path=Path(ref),
                    media_type=asset.media_type,
                    cost_usd=cost,
                    latency_s=asset.latency_s,
                )
            ],
        )


def _formats(request: WebSetRequest) -> list[str]:
    """Requested formats, deduplicated, plus lifestyle whenever a scene is given and on-model
    whenever it is enabled."""
    formats = list(dict.fromkeys(request.formats))
    if request.lifestyle_scene.strip() and LIFESTYLE not in formats:
        formats.append(LIFESTYLE)
    if request.on_model and ON_MODEL not in formats:
        formats.append(ON_MODEL)
    return formats


def _poses(request: WebSetRequest) -> list[str]:
    """Requested on-model pose ids, deduplicated (front when none); raises `KeyError` if unknown."""
    poses = list(dict.fromkeys(request.poses)) or [DEFAULT_POSE]
    for pose in poses:
        get_pose(pose)
    return poses


def on_model_key(pose: str) -> str:
    """Output id of an on-model pose (`on_model_<pose>`, the same for every pose)."""
    return f"{ON_MODEL}_{pose}"


def pose_of_key(key: str) -> str | None:
    """The pose id of an on-model output id, or None for any other output."""
    prefix = f"{ON_MODEL}_"
    return key.removeprefix(prefix) or None if key.startswith(prefix) else None


def _outputs(request: WebSetRequest, formats: Sequence[str]) -> list[tuple[str, str]]:
    """(output id, profile id) of every output: one per format, one per pose for on-model."""
    outputs = []
    for pid in formats:
        if pid == ON_MODEL:
            outputs += [(on_model_key(pose), pid) for pose in _poses(request)]
        else:
            outputs.append((pid, pid))
    return outputs


async def _no_cutout(request: WebSetRequest) -> tuple[bytes, float]:
    return request.photo, 0.0


def _missing_input(
    pid: str, request: WebSetRequest, base: bytes | None, edits: Mapping[str, PhotoEditResult]
) -> str | None:
    """The failed step a format is built from (already reported), or None when it can be built."""
    if pid in AI_EDIT_FORMATS:
        return None
    if _uses_cutout(pid, request):
        return None if base is not None else "the background removal"
    if request.social_base == "lifestyle" and LIFESTYLE not in edits:
        return "the lifestyle scene it is built from"
    return None


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _uses_cutout(profile_id: str, request: WebSetRequest) -> bool:
    return profile_id == ECOMMERCE or (profile_id not in AI_EDIT_FORMATS and request.social_base == "cutout")


def _price(port: object, model_id: str) -> float:
    estimate = getattr(port, "estimate_cost", None)
    return (estimate(model_id, 1) or 0.0) if estimate else 0.0


def _with_warnings(asset: WebAsset, extra: list[str]) -> WebAsset:
    return replace(asset, warnings=[*extra, *asset.warnings])
