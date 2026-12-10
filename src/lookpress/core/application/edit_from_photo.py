"""Use case: edit a real product photo with an AI image editor (lifestyle, on-model, background, relight).

AI edits regenerate every pixel, so even with explicit instructions a model can garble the printed
text or the collar logo (spikes/FINDINGS.md: Nano Banana dropped an accent in one of two runs).
Every result therefore carries a fidelity warning, and when a `fidelity` scorer is injected the
print region of the original is searched in the output and a low score adds a specific warning.
Use the local cut-out composite (`web_media.product_shot`) whenever exact fidelity matters.

On-model edits put the garment on a person, so its geometry (drape, folds, perspective of the
print) changes on purpose. The print-similarity heuristic searches for the flat print and would
report a low score for a perfectly faithful result, so each mode declares whether the check applies
(`EditMode.checks_print_similarity`); results of modes that skip it say so in an explicit warning and
the print must be checked by eye.
"""

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from lookpress.core.application.generate_variants import BudgetExceededError, RetryPolicy, Sleep
from lookpress.core.domain import BrandKit, Design, Variant
from lookpress.core.domain.generation import GeneratedImage, ProviderError
from lookpress.core.ports import CostLedger, GenerationRepository, ImageEditor

FidelityScorer = Callable[[bytes, bytes], float]

DEFAULT_FIDELITY_THRESHOLD = 0.55

PRESERVE_PRODUCT_CLAUSE = (
    "Keep the garment exactly as in the reference photo: same cut, color, fabric and folds. "
    "Reproduce the printed design and the small logo at the collar pixel-faithfully: identical "
    "text, letters, spelling, colors, proportions and position. Do not redraw, retouch, translate, "
    "restyle, crop or cover the print or the logo. Do not add any text, watermark or extra logo."
)

# Models like to "brand" a scene: a fake neck label, the print's logo on a cup. Forbid it explicitly.
NO_INVENTED_BRANDING_CLAUSE = (
    "Do NOT add any text, letters, labels, tags, logos, stickers or graphics that are not in the "
    "input photo, anywhere in the image: no neck label, size tag or care label inside the collar, "
    "no brand mark on the garment, and never copy the print or the logo onto anything else. "
    "All props and set pieces (cups, packaging, books, signs) must be plain and unbranded, "
    "with no writing or logos on them."
)

# On a person the garment cannot keep the flat photo's cut and folds; only its identity must hold.
ON_MODEL_GARMENT_CLAUSE = (
    "The model wears the exact garment from the reference photo: same garment type, color, fabric "
    "and neckline, with the same sleeve length. Its fit, drape and folds follow the body naturally."
)

ON_MODEL_PRINT_CLAUSE = (
    "Reproduce the printed design and the small logo at the collar faithfully: identical text, "
    "letters, spelling, colors, proportions and position on the chest, only following the natural "
    "curve of the fabric. Do not redraw, retouch, translate, restyle, simplify, mirror, crop or cover "
    "the print or the logo; arms, hands and hair stay clear of them. Never move the logo: if it is "
    "printed on the inside back of the neck, the wearer's neck may hide it, but it must not appear "
    "on the front of the garment or anywhere else."
)

# A back-view mockup has its main design on the back: the model must be shot from behind, and
# nothing may be invented on the front, which the input photo never shows.
ON_MODEL_BACK_PRINT_CLAUSE = (
    "Reproduce the printed design on the back of the garment faithfully: identical text, letters, "
    "spelling, colors, proportions and position on the back, only following the natural curve of the "
    "fabric. Do not redraw, retouch, translate, restyle, simplify, mirror, crop or cover it; arms, "
    "hands and hair stay clear of it. The front of the garment is not shown in the input photo: do not "
    "invent any print, text or logo on the front, and never move the back print to the front. Keep "
    "any small logo at the collar exactly where it is in the input photo."
)

DEFAULT_MODEL_DESCRIPTION = "an adult model"


class OnModelView(StrEnum):
    """Which side of the garment faces the camera in an on-model photo."""

    FRONT = "front"
    BACK = "back"


# Chin-down crop: no face to generate, approve or get likeness rights for. It holds whatever the
# (free-text, possibly Spanish) model description asks for.
ON_MODEL_FRAMING = (
    "Front view torso shot cropped from the chin down to the mid-thigh: the top edge of the photo is "
    "at the chin or lower, so the head and the face (no mouth, lips or nose) are entirely outside the "
    "frame, whatever the model description says."
)

# Back view: the model faces away, so there is no face either; the back of the head may show.
ON_MODEL_BACK_FRAMING = (
    "Back view torso shot with the camera behind the model, cropped from around the nape of the neck "
    "down to the mid-thigh: the top edge of the photo may show the back of the head and some hair, "
    "but the model faces away from the camera, so the face is never visible, whatever the model "
    "description says."
)

ON_MODEL_DEFAULT_POSE = "Standing straight, facing the camera, with arms relaxed at the sides"

ON_MODEL_DEFAULT_BACK_POSE = (
    "Standing straight with the back to the camera, arms relaxed at the sides, the whole back of the "
    "garment flat towards the camera"
)

ON_MODEL_PRINT_VISIBLE = (
    "Whatever the pose, the print stays fully visible and readable, facing the camera: arms, hands "
    "and hair never cover the print or the logo."
)

ON_MODEL_BACK_PRINT_VISIBLE = (
    "Whatever the pose, the print on the back stays fully visible, flat and readable to the "
    "camera: arms, hands and hair never cover it (long hair is tied up or falls in front of the "
    "shoulders, and no hand rests on the back)."
)

# A real studio, not a flat #FFFFFF void: a soft contact shadow and light falloff keep it believable.
ON_MODEL_DEFAULT_SCENE = (
    "a white seamless paper studio backdrop with a soft natural contact shadow at the model's feet "
    "and a gentle light falloff towards the edges; soft diffused commercial lighting"
)

# The background is generated in the same edit, so light and shadows match the model.
ON_MODEL_ONE_SHOT = (
    "The model, the garment and the background are one single photograph with the same light, "
    "shadows and perspective, never a cut-out composited onto a backdrop."
)

AI_FIDELITY_WARNING = (
    "AI-edited image: the printed design or the logo may have been altered. Compare it with the "
    "original photo before publishing; use the local ecommerce shot when exact fidelity matters."
)


class EditMode(StrEnum):
    BACKGROUND = "background"
    LIFESTYLE = "lifestyle"
    ON_MODEL = "on_model"
    RELIGHT = "relight"

    @property
    def checks_print_similarity(self) -> bool:
        """Whether the flat-print similarity heuristic applies: not to modes that reshape the garment
        on purpose (worn on a body), where it would report a low score for a faithful result."""
        return self not in _RESHAPES_GARMENT

    @property
    def label(self) -> str:
        return self.value.replace("_", "-")


_RESHAPES_GARMENT = frozenset({EditMode.ON_MODEL})


def unchecked_print_warning(mode: EditMode) -> str:
    return (
        f"print fidelity not checked automatically for {mode.label} photos: compare the print and "
        "the logo with the original by eye"
    )


_DEFAULT_SCENES = {
    EditMode.BACKGROUND: "a clean seamless light neutral studio background",
    EditMode.RELIGHT: "soft, even natural daylight with gentle realistic shadows",
}


def build_edit_instruction(
    mode: EditMode,
    scene: str,
    *,
    brand_kit: BrandKit | None = None,
    model_description: str = "",
    pose: str = "",
    view: OnModelView = OnModelView.FRONT,
) -> str:
    """Instruction for the editor. `scene` is required for LIFESTYLE, optional otherwise.

    `model_description` (who wears the garment), `pose` (how they stand; empty = the view's default,
    arms relaxed) and `view` (which side of the garment, and so of its print, faces the camera) are
    only used by ON_MODEL."""
    scene = scene.strip()
    if mode is EditMode.ON_MODEL:
        shot = _ON_MODEL_SHOTS[view]
        return _on_model_instruction(
            scene,
            model_description.strip().rstrip(".") or DEFAULT_MODEL_DESCRIPTION,
            pose.strip().rstrip(".") or shot.default_pose,
            shot,
        )
    if mode is EditMode.LIFESTYLE:
        if not scene:
            raise ValueError("a lifestyle edit needs a scene description")
        task = (
            f"Place this exact product in a realistic lifestyle photo: {scene}. Photographic, natural "
            "light, the product is the clear hero, fully visible and with the print facing the camera."
        )
        if brand_kit and (fragment := brand_kit.prompt_fragment()):
            task += f" Styling of the scene (props and set only, never the product): {fragment}."
    elif mode is EditMode.BACKGROUND:
        task = (
            f"Replace only the background with {scene or _DEFAULT_SCENES[mode]}. "
            "Keep the product's framing, size and position."
        )
    else:
        task = (
            f"Improve only the lighting: {scene or _DEFAULT_SCENES[mode]}. "
            "Do not change the composition or the background."
        )
    return f"{task} {PRESERVE_PRODUCT_CLAUSE} {NO_INVENTED_BRANDING_CLAUSE}"


@dataclass(frozen=True)
class _OnModelShot:
    """The view-dependent sentences of an on-model instruction."""

    framing: str
    default_pose: str
    print_visible: str
    print_clause: str


_ON_MODEL_SHOTS = {
    OnModelView.FRONT: _OnModelShot(
        ON_MODEL_FRAMING, ON_MODEL_DEFAULT_POSE, ON_MODEL_PRINT_VISIBLE, ON_MODEL_PRINT_CLAUSE
    ),
    OnModelView.BACK: _OnModelShot(
        ON_MODEL_BACK_FRAMING,
        ON_MODEL_DEFAULT_BACK_POSE,
        ON_MODEL_BACK_PRINT_VISIBLE,
        ON_MODEL_BACK_PRINT_CLAUSE,
    ),
}


def _on_model_instruction(scene: str, model: str, pose: str, shot: _OnModelShot) -> str:
    parts = [
        "Commercial e-commerce product photography of a model wearing the garment from the input photo.",
        f"The model: {model}.",
        shot.framing,
        f"Pose: {pose}.",
        shot.print_visible,
        f"Set: {scene or ON_MODEL_DEFAULT_SCENE}.",
        ON_MODEL_ONE_SHOT,
        "Crisp focus on the fabric texture and the print, minimalist apparel catalog style, photorealistic.",
        ON_MODEL_GARMENT_CLAUSE,
        shot.print_clause,
        NO_INVENTED_BRANDING_CLAUSE,
    ]
    return " ".join(parts)


@dataclass(frozen=True)
class PhotoEditRequest:
    photo: bytes = field(repr=False)
    mode: EditMode
    scene: str = ""
    model_description: str = ""  # ON_MODEL only: who wears the garment
    pose: str = ""  # ON_MODEL only: English pose instruction; empty = the view's default pose
    view: OnModelView = OnModelView.FRONT  # ON_MODEL only: which side of the garment faces the camera
    media_type: str = "image/png"
    provider: str = "openrouter"
    model_id: str | None = None
    brand_kit: BrandKit | None = None
    profile_id: str | None = None
    aspect_ratio: str | None = None  # target "w:h" of the output, sent to the editor
    # False when the caller stores the final asset itself (one history entry per image).
    save_to_history: bool = True


@dataclass(frozen=True)
class PhotoEditResult:
    image: GeneratedImage
    instruction: str
    design: Design
    fidelity_score: float | None
    warnings: list[str]


class EditFromPhoto:
    def __init__(
        self,
        editors: Mapping[str, ImageEditor],
        *,
        fidelity: FidelityScorer | None = None,
        fidelity_threshold: float = DEFAULT_FIDELITY_THRESHOLD,
        ledger: CostLedger | None = None,
        repository: GenerationRepository | None = None,
        retry: RetryPolicy | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._editors = editors
        self._fidelity = fidelity
        self._threshold = fidelity_threshold
        self._ledger = ledger
        self._repository = repository
        self._retry = retry or RetryPolicy()
        self._sleep = sleep

    @property
    def providers(self) -> list[str]:
        return sorted(self._editors)

    def estimate(self, provider: str, model_id: str | None) -> float | None:
        editor = self._editors.get(provider)
        estimate = getattr(editor, "estimate_cost", None)
        return estimate(model_id or _default_model(editor), 1) if estimate else None

    async def __call__(self, request: PhotoEditRequest) -> PhotoEditResult:
        """Raises `KeyError` for an unconfigured provider, `BudgetExceededError` before calling when
        the estimate does not fit today's budget, and `ProviderError` once retries are exhausted."""
        editor = self._editors.get(request.provider)
        if editor is None:
            raise KeyError(f"no image editor configured for provider: {request.provider}")
        instruction = build_edit_instruction(
            request.mode,
            request.scene,
            brand_kit=request.brand_kit,
            model_description=request.model_description,
            pose=request.pose,
            view=request.view,
        )
        estimate = self.estimate(request.provider, request.model_id)
        if self._ledger is not None and estimate is not None:
            remaining = self._ledger.remaining_today()
            if estimate > remaining:
                raise BudgetExceededError(estimate, remaining)

        image = await self._edit_with_retries(editor, request, instruction)
        cost = image.cost_usd if image.cost_usd is not None else estimate
        if self._ledger is not None and cost is not None:
            self._ledger.record(provider=image.provider, model_id=image.model_id, cost_usd=cost)

        if request.mode.checks_print_similarity:
            # The FFT-based scorer is CPU-bound: keep it off the event loop.
            score, warnings = await asyncio.to_thread(self._check_fidelity, request.photo, image.data)
        else:
            score, warnings = None, [AI_FIDELITY_WARNING, unchecked_print_warning(request.mode)]
        design = Design(
            prompt=instruction,
            profile_id=request.profile_id,
            variants=[
                Variant(
                    model_id=image.model_id,
                    provider=image.provider,
                    image_bytes=image.data,
                    media_type=image.media_type,
                    cost_usd=cost,
                    latency_s=image.latency_s,
                )
            ],
        )
        if self._repository is not None and request.save_to_history:
            self._repository.save(design)
        return PhotoEditResult(
            image=image, instruction=instruction, design=design, fidelity_score=score, warnings=warnings
        )

    async def _edit_with_retries(
        self, editor: ImageEditor, request: PhotoEditRequest, instruction: str
    ) -> GeneratedImage:
        attempt = 0
        while True:
            attempt += 1
            try:
                return await asyncio.wait_for(
                    editor.edit(
                        request.photo,
                        instruction,
                        model_id=request.model_id,
                        media_type=request.media_type,
                        aspect_ratio=request.aspect_ratio,
                    ),
                    self._retry.timeout_s,
                )
            except TimeoutError:
                if attempt >= self._retry.max_attempts:
                    raise
            except ProviderError as exc:
                if not exc.retryable or attempt >= self._retry.max_attempts:
                    raise
            await self._sleep(self._retry.delay_before_retry(attempt))

    def _check_fidelity(self, original: bytes, edited: bytes) -> tuple[float | None, list[str]]:
        warnings = [AI_FIDELITY_WARNING]
        if self._fidelity is None:
            return None, warnings
        try:
            score = float(self._fidelity(original, edited))
        except Exception as exc:  # a scorer failure must not throw away a paid edit
            warnings.append(f"print fidelity could not be checked ({type(exc).__name__})")
            return None, warnings
        if score < self._threshold:
            warnings.append(
                f"print similarity {score:.2f} is below {self._threshold:.2f}: the printed design "
                "may have changed in the edit. This is a heuristic check (it also drops when the AI "
                "rotates, rescales or tilts the garment), so compare the print with the original"
            )
        return score, warnings


def _default_model(editor: ImageEditor | None) -> str:
    return getattr(editor, "default_model", None) or ""
