"""UI handlers: plain functions over an `AppContainer`, returning view models.

They only call use cases and format their results (in English); Gradio wiring lives in
`gradio_app`, so these stay testable with fake providers and no rendering.
"""

import io
import mimetypes
import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageColor

from lookpress.app_factory import DEFAULT_MODEL, AppContainer
from lookpress.core.application.generate_variants import (
    BudgetExceededError,
    GenerationResult,
    ModelSelection,
    VariantsRequest,
)
from lookpress.core.domain import BrandKit, PromptTemplate, Variant
from lookpress.core.domain.generation import ProviderError, nearest_supported_aspect_ratio
from lookpress.core.slug import slugify
from lookpress.printing.gang_sheet import (
    ROLL_PROFILES,
    ROLL_PROFILES_BY_ID,
    SheetItem,
    build_gang_sheet,
)
from lookpress.printing.placement import PLACEMENTS, PLACEMENTS_BY_ID, assess_resolution
from lookpress.printing.print_job import PrintJob
from lookpress.web_media.adapt_formats import WebAsset
from lookpress.web_media.compose_overlay import (
    DEFAULT_BODY_FONT,
    DEFAULT_DISPLAY_FONT,
    DEFAULT_FONTS_DIR,
    OverlayContent,
    compose_overlay,
)
from lookpress.web_media.on_model_backgrounds import BACKGROUNDS, CUSTOM_BACKGROUND, DEFAULT_BACKGROUND
from lookpress.web_media.on_model_poses import DEFAULT_POSE, POSES, get_pose
from lookpress.web_media.web_set import (
    AI_EDIT_FORMATS,
    LIFESTYLE,
    ON_MODEL,
    WebSetRequest,
    WebSetResult,
    pose_of_key,
)

_SEPARATOR = "::"
_FREE_TEXT = PromptTemplate(id="free", name="No template", template="{subject}")
HISTORY_HEADERS = ["Date", "Prompt", "Profile", "Model", "Cost (USD)", "Favorite"]

GalleryItem = tuple[Image.Image, str]


# --- shared ------------------------------------------------------------------------------


def _local_time(moment: datetime) -> str:
    return f"{moment.astimezone():%Y-%m-%d %H:%M}"


def _usd(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"${value:.{digits}f}"


def _model_value(selection: ModelSelection) -> str:
    return f"{selection.provider}{_SEPARATOR}{selection.model_id}"


def parse_models(values: Sequence[str]) -> list[ModelSelection]:
    selections = []
    for value in values:
        provider, _, model_id = value.partition(_SEPARATOR)
        selections.append(ModelSelection(provider, model_id))
    return selections


def providers_notice(container: AppContainer) -> str:
    if not container.generators:
        return (
            "⚠️ **No AI providers configured.** Add at least one API key in `.env` "
            "(for example `FAL_KEY` or `OPENROUTER_API_KEY`) and restart the app. "
            "Local tools like **Gang Sheet** work without API keys."
        )
    active = ", ".join(sorted(container.generators))
    notice = f"Active providers: **{active}**."
    if missing := container.missing_providers():
        notice += f" Not configured: {', '.join(missing)}."
    if container.background_remover is None:
        notice += (
            " No background remover configured (`FAL_KEY` or `STABILITY_API_KEY`): "
            "print prep skips bg removal & AI upscale."
        )
    return notice


def budget_markdown(container: AppContainer) -> str:
    spend = container.history.spend()
    return (
        f"Spent today: **{_usd(spend.spent_today_usd)}** of {_usd(spend.daily_budget_usd)} · "
        f"Remaining: **{_usd(spend.remaining_today_usd)}**"
    )


# --- Print -------------------------------------------------------------------------------


def model_choices(container: AppContainer) -> list[tuple[str, str]]:
    """(label, value) pairs for a multi-select."""
    return [
        (
            f"{o.selection.provider} · {o.selection.model_id} ({_usd(o.price_per_image_usd, 3)}/img)",
            _model_value(o.selection),
        )
        for o in container.model_options()
    ]


def default_model_values(container: AppContainer) -> list[str]:
    values = [value for _, value in model_choices(container)]
    default = _model_value(DEFAULT_MODEL)
    if default in values:
        return [default]
    return values[:1]


def template_choices(container: AppContainer) -> list[tuple[str, str]]:
    return [(_FREE_TEXT.name, "")] + [(t.name, t.id) for t in container.templates.values()]


def profile_choices(container: AppContainer) -> list[tuple[str, str]]:
    return [(p.name, p.id) for p in container.print_profiles()]


def placement_choices() -> list[tuple[str, str]]:
    return [(p.name, p.id) for p in PLACEMENTS]


def placement_width_cm(placement_id: str) -> float:
    preset = PLACEMENTS_BY_ID.get(placement_id)
    return preset.width_cm if preset else 28.0


def assess_uploaded_artwork(file_path: str | None, width_cm: float) -> str:
    if not file_path:
        return "Upload a PNG, JPG, or WebP artwork file to check print resolution at 300 DPI."
    try:
        with Image.open(file_path) as img:
            w, h = img.size
        assessment = assess_resolution(w, h, float(width_cm))
    except (OSError, ValueError) as exc:
        return f"⚠️ Could not inspect image: {exc}"
    icon = {"ready": "✅", "upscale_recommended": "⚠️", "too_low": "⛔"}[assessment.status]
    return (
        f"{icon} **{assessment.message}** "
        f"(Source: {w}x{h}px -> Target at 300 DPI: "
        f"{assessment.target_width_px}x{assessment.target_height_px}px)"
    )


def compose_prompt(container: AppContainer, text: str, template_id: str | None, profile_id: str) -> str:
    """User text through the template (if any), then the profile's prompt rules and suffix."""
    template = container.templates.get(template_id) if template_id else None
    profile = container.profiles.get(profile_id)
    return (template or _FREE_TEXT).render({"subject": text.strip()}, profile=profile)


def _build_request(
    container: AppContainer,
    text: str,
    template_id: str | None,
    profile_id: str,
    model_values: Sequence[str],
    variants: int,
) -> VariantsRequest:
    if not text or not text.strip():
        raise ValueError("Enter a prompt.")
    if not model_values:
        raise ValueError("Select at least one model.")
    profile = container.profiles.get(profile_id)
    return VariantsRequest(
        prompt=compose_prompt(container, text, template_id, profile_id),
        models=parse_models(model_values),
        variants_per_model=int(variants),
        aspect_ratio=nearest_supported_aspect_ratio(profile.aspect_ratio),
        profile_id=profile_id,
        template_id=template_id or None,
    )


def estimate_markdown(
    container: AppContainer,
    text: str,
    template_id: str | None,
    profile_id: str,
    model_values: Sequence[str],
    variants: int,
) -> str:
    if not model_values:
        return "Select at least one model to estimate cost."
    # The estimate does not depend on the prompt, so it is shown while the prompt is still empty.
    try:
        request = _build_request(
            container, (text or "").strip() or "-", template_id, profile_id, model_values, variants
        )
    except (ValueError, KeyError) as exc:
        return f"⚠️ Could not estimate cost: {exc}"
    estimate = container.generate_variants.estimate(request)
    remaining = container.history.spend().remaining_today_usd
    images = len(request.models) * request.variants_per_model
    text_out = (
        f"Estimated cost: **{_usd(estimate.total_usd)}** ({images} image(s)) · "
        f"Remaining budget today: **{_usd(remaining)}**"
    )
    if estimate.unpriced:
        names = ", ".join(s.model_id for s in estimate.unpriced)
        text_out += f"\n\n⚠️ Unpriced models (not included): {names}"
    if estimate.total_usd > remaining:
        text_out += "\n\n⛔ Exceeds daily budget: reduce models or variants."
    return text_out


@dataclass(frozen=True)
class GenerateView:
    items: list[GalleryItem] = field(default_factory=list)
    variants: list[Variant] = field(default_factory=list)
    summary_markdown: str = ""
    errors_markdown: str = ""


async def generate(
    container: AppContainer,
    text: str,
    template_id: str | None,
    profile_id: str,
    model_values: Sequence[str],
    variants: int,
) -> GenerateView:
    """Run the generation use case; every problem is reported in the view, never raised."""
    try:
        request = _build_request(container, text, template_id, profile_id, model_values, variants)
        result = await container.generate_variants(request)
    except BudgetExceededError as exc:
        return GenerateView(errors_markdown=f"⛔ Daily budget exceeded: {exc}")
    except ValueError as exc:
        return GenerateView(errors_markdown=f"⚠️ {exc}")
    return _generate_view(result)


def _generate_view(result: GenerationResult) -> GenerateView:
    items, shown, problems = [], [], []
    for variant in result.design.variants:
        image = _open_image(variant.image_bytes)
        if image is None:
            problems.append(f"- {variant.provider} / {variant.model_id}: unpreviewable format")
            continue
        items.append((image, _caption(variant)))
        shown.append(variant)
    problems += [
        f"- {e.provider} / {e.model_id}: {e.message} (attempts: {e.attempts})" for e in result.errors
    ]
    summary = (
        f"{len(result.design.variants)} result(s) · actual cost {_usd(result.actual_cost_usd)} "
        f"(estimated {_usd(result.estimate.total_usd)})"
    )
    if result.design.variants:  # the use case only saves designs with at least one variant
        summary += " · saved to history"
    errors = "**Provider errors (non-fatal):**\n" + "\n".join(problems) if problems else ""
    return GenerateView(items=items, variants=shown, summary_markdown=summary, errors_markdown=errors)


def _open_image(data: bytes | None) -> Image.Image | None:
    if data is None:
        return None
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (OSError, ValueError):
        return None
    return image


def _caption(variant: Variant) -> str:
    star = "★ " if variant.favorite else ""
    cost = _usd(variant.cost_usd, 3)
    return f"{star}{variant.provider} / {variant.model_id} · {cost} · {variant.latency_s:.1f}s"


@dataclass(frozen=True)
class PrepareView:
    file_path: str | None
    report_markdown: str
    mockups: list[GalleryItem] = field(default_factory=list)


async def prepare(
    container: AppContainer, variants: Sequence[Variant], selected: int | None, profile_id: str
) -> PrepareView:
    if selected is None or not 0 <= selected < len(variants):
        return PrepareView(None, "Select a result from the gallery before preparing for print.")
    variant = variants[selected]
    image = (
        variant.image_bytes
        if variant.image_bytes is not None
        else container.storage.load(str(variant.image_path))
    )
    return await _run_prepare(container, image, profile_id, name=variant.model_id)


async def prepare_uploaded(container: AppContainer, file_path: str | None, profile_id: str) -> PrepareView:
    if not file_path:
        return PrepareView(None, "⚠️ Upload an artwork file first.")
    try:
        path = Path(file_path)
        image = path.read_bytes()
    except OSError as exc:
        return PrepareView(None, f"⛔ Could not read file: {exc}")
    return await _run_prepare(container, image, profile_id, name=slugify(path.stem, default="artwork"))


async def _run_prepare(container: AppContainer, image: bytes, profile_id: str, *, name: str) -> PrepareView:
    try:
        job = await container.prepare_print(image, profile_id, name=name)
    except BudgetExceededError as exc:
        return PrepareView(None, f"⛔ Daily budget exceeded for post-processing: {exc}")
    except Exception as exc:  # a provider/pipeline failure must not crash the UI
        return PrepareView(None, f"⛔ Could not prepare print file: {exc}")
    return PrepareView(
        file_path=job.file_ref,
        report_markdown=_report_markdown(job),
        mockups=[(m.image, m.name) for m in job.mockups],
    )


def _report_markdown(job: PrintJob) -> str:
    result, report = job.print_result, job.print_result.report
    status = "✅ Passes profile" if report.ok else "⚠️ Profile issues found"
    lines = [
        f"**{status} `{report.profile_id}`** · {report.width}x{report.height}px · {report.mode} · "
        f"DPI {report.dpi or '—'} · post-process cost {_usd(result.cost_usd, 3)}",
        f"Steps: {', '.join(result.steps) or '—'} · semi-transparent pixels: {report.semi_transparent_px}",
    ]
    if report.issues:
        lines.append("**Issues:**\n" + "\n".join(f"- `{i.code}`: {i.message}" for i in report.issues))
    if warnings := [*result.warnings, *job.warnings]:
        lines.append("**Warnings:**\n" + "\n".join(f"- {w}" for w in warnings))
    return "\n\n".join(lines)


# --- Gang Sheet (DTF Roll) ---------------------------------------------------------------


def roll_profile_choices() -> list[tuple[str, str]]:
    return [(p.name, p.id) for p in ROLL_PROFILES]


@dataclass(frozen=True)
class GangSheetView:
    previews: list[GalleryItem] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    summary_markdown: str = ""
    errors_markdown: str = ""


def build_gang_sheet_view(
    container: AppContainer,
    file_paths: Sequence[str] | None,
    roll_profile_id: str,
    width_cm: float,
    quantity: int,
    price_per_sheet: float | None = None,
) -> GangSheetView:
    """Pack one or more uploaded artwork files into 300 DPI DTF gang sheet PNG(s) locally."""
    if not file_paths:
        return GangSheetView(errors_markdown="⚠️ Upload at least one transparent PNG artwork file.")
    profile = ROLL_PROFILES_BY_ID.get(roll_profile_id)
    if profile is None:
        return GangSheetView(errors_markdown=f"⚠️ Unknown roll profile: {roll_profile_id}")

    try:
        items = [
            SheetItem(
                name=slugify(Path(fp).stem, default=f"art-{idx + 1}"),
                image_bytes=Path(fp).read_bytes(),
                width_cm=float(width_cm),
                quantity=int(quantity),
            )
            for idx, fp in enumerate(file_paths)
        ]
        result = build_gang_sheet(
            items,
            profile,
            price_per_sheet=float(price_per_sheet) if price_per_sheet and price_per_sheet > 0 else None,
        )
    except (OSError, ValueError) as exc:
        return GangSheetView(errors_markdown=f"⚠️ Could not build gang sheet: {exc}")

    folder = container.storage.root / EXPORTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex[:8]
    saved_files: list[str] = []
    previews: list[GalleryItem] = []
    for idx, (png_bytes, preview) in enumerate(zip(result.sheets, result.previews, strict=True), start=1):
        out_path = folder / f"{run_id}-gang-sheet-{profile.id}-{idx}.png"
        out_path.write_bytes(png_bytes)
        saved_files.append(str(out_path))
        previews.append(
            (preview, f"Sheet {idx} · {profile.roll_width_cm:.0f} x {profile.max_length_cm:.0f} cm (300 DPI)")
        )

    summary = (
        f"✅ **{len(result.sheets)} sheet(s)** · **{result.total_prints} prints** · "
        f"Film utilization: **{result.utilization_pct:.1f}%**"
    )
    if result.cost_per_print is not None:
        summary += f" · Estimated cost per print: **${result.cost_per_print:.2f}**"
    if result.warnings:
        summary += "\n\n" + "\n".join(f"- ⚠️ {w}" for w in result.warnings)

    return GangSheetView(previews=previews, files=saved_files, summary_markdown=summary)


# --- Gallery -----------------------------------------------------------------------------


@dataclass(frozen=True)
class GalleryView:
    items: list[tuple[str, str]]
    variant_ids: list[str]


def gallery_view(container: AppContainer, favorites_only: bool) -> GalleryView:
    rows = container.history.gallery(favorites_only=favorites_only)
    items = [
        (
            str(r.image_path),
            f"{'★ ' if r.favorite else ''}{r.provider} / {r.model_id} · {_usd(r.cost_usd, 3)} · "
            f"{_local_time(r.created_at)}",
        )
        for r in rows
    ]
    return GalleryView(items=items, variant_ids=[r.variant_id for r in rows])


def toggle_favorite(container: AppContainer, variant_ids: Sequence[str], selected: int | None) -> str:
    if selected is None or not 0 <= selected < len(variant_ids):
        return "Select an image from the gallery."
    try:
        favorite = container.history.toggle_favorite(variant_ids[selected])
    except KeyError:
        return "Image is no longer in recent history."
    return "★ Marked as favorite." if favorite else "Removed from favorites."


# --- History -----------------------------------------------------------------------------


def history_table(container: AppContainer) -> list[list]:
    return [
        [
            _local_time(r.created_at),
            r.prompt,
            r.profile_id or "",
            f"{r.provider} / {r.model_id}",
            r.cost_usd,
            "★" if r.favorite else "",
        ]
        for r in container.history.rows()
    ]


# --- Web & Social ------------------------------------------------------------------------

WEB_FORMAT_LABELS = {
    "ecommerce": "E-commerce (white background)",
    "ig_post_4x5": "Instagram post 4:5",
    "ig_post_1x1": "Instagram post 1:1",
    "story": "Story / Reel 9:16",
    "banner_hero": "Web hero banner",
    LIFESTYLE: "Lifestyle (AI scene)",
    ON_MODEL: "On-model photo (AI)",
}
MODEL_DESCRIPTION_PLACEHOLDER = "adult woman, medium build, dark blue jeans"
ON_MODEL_SCENE_PLACEHOLDER = "with 'Custom' background: rooftop at sunset (blank = studio white)"
FILL_CHOICES = [
    ("Solid color", "solid"),
    ("Blurred photo", "blur"),
    ("AI scene extension (paid)", "outpaint"),
]
SOCIAL_BASE_CHOICES = [
    ("Product cutout (true to photo)", "cutout"),
    ("Lifestyle scene (AI)", "lifestyle"),
]
EXPORTS_DIR = "exports"


@dataclass(frozen=True)
class WebSetForm:
    """Values of the Web & Social form, as Gradio delivers them."""

    name: str = "product"
    formats: Sequence[str] = ()
    lifestyle_scene: str = ""
    social_base: str = "cutout"
    fill: str = "solid"
    background: str | None = None
    headline: str = ""
    price: str = ""
    cta: str = ""
    promo: str = ""
    show_logo: bool = False
    on_model: bool = False
    model_description: str = ""
    on_model_scene: str = ""
    poses: Sequence[str] = ()  # on-model pose ids; none = the front pose
    background_preset: str = DEFAULT_BACKGROUND
    film_grain: bool = True

    def __post_init__(self) -> None:
        # Gradio sends None for untouched textboxes on some events: normalize to "".
        text_fields = ("lifestyle_scene", "headline", "price", "cta", "promo")
        for name in (*text_fields, "model_description", "on_model_scene"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, "")
        if not (self.name or "").strip():
            object.__setattr__(self, "name", "product")
        if not self.background_preset:
            object.__setattr__(self, "background_preset", DEFAULT_BACKGROUND)
        for name in ("formats", "poses"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, ())

    def overlay(self, brand_kit: BrandKit | None) -> OverlayContent | None:
        """What will actually be drawn; None (no band reserved) when that is nothing."""
        show_logo = bool(self.show_logo) and _has_logo(brand_kit)
        content = OverlayContent(self.headline, self.price, self.cta, self.promo, show_logo)
        return content if content.has_text or content.show_logo else None

    def overlay_notice(self, brand_kit: BrandKit | None) -> str | None:
        if not self.show_logo or _has_logo(brand_kit):
            return None
        if self.overlay(brand_kit) is None:
            return "Brand Kit has no logo: no text or logo was added to social posts."
        return "Brand Kit has no logo: social posts include text only."


def _has_logo(brand_kit: BrandKit | None) -> bool:
    return brand_kit is not None and brand_kit.logo_path is not None and brand_kit.logo_path.is_file()


@dataclass(frozen=True)
class WebSetView:
    items: list[tuple[str, str]] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    zip_path: str | None = None
    summary_markdown: str = ""
    warnings_markdown: str = ""
    errors_markdown: str = ""


def background_choices() -> list[tuple[str, str]]:
    return [(background.label, background.id) for background in BACKGROUNDS]


def custom_scene_enabled(on_model: bool, background_preset: str | None) -> bool:
    """The free-text scene only applies to an on-model photo with the custom background."""
    return bool(on_model) and background_preset == CUSTOM_BACKGROUND


def pose_choices() -> list[tuple[str, str]]:
    return [(pose.label, pose.id) for pose in POSES]


def web_format_label(container: AppContainer, profile_id: str) -> str:
    """Label of an output id: a format, or an on-model pose (`on_model_<pose>`)."""
    if pose := pose_of_key(profile_id):
        return _pose_label(pose)
    if profile_id in WEB_FORMAT_LABELS:
        return WEB_FORMAT_LABELS[profile_id]
    return container.profiles.get(profile_id).name


def web_format_choices(container: AppContainer) -> list[tuple[str, str]]:
    """Formats offered as checkboxes; AI edits are requested through their own fields instead."""
    return [
        (web_format_label(container, p.id), p.id)
        for p in container.web_profiles()
        if p.id not in AI_EDIT_FORMATS
    ]


def normalize_color(value: str | None) -> str | None:
    """`#RRGGBB` from a hex or CSS `rgb()/rgba()` color (Gradio's picker may send either)."""
    value = (value or "").strip()
    if not value:
        return None
    if match := re.fullmatch(r"rgba?\(([^)]*)\)", value):
        channels = [float(c) for c in match.group(1).split(",")[:3]]
        if len(channels) != 3:
            raise ValueError(f"invalid color: {value}")
        return "#" + "".join(f"{round(min(max(c, 0), 255)):02X}" for c in channels)
    try:
        r, g, b = ImageColor.getrgb(value)[:3]
    except ValueError as exc:
        raise ValueError(f"invalid color: {value}") from exc
    return f"#{r:02X}{g:02X}{b:02X}"


def _web_request(container: AppContainer, form: WebSetForm, photo: bytes, media_type: str) -> WebSetRequest:
    if not form.formats and not form.lifestyle_scene.strip() and not form.on_model:
        raise ValueError("Select at least one format.")
    return WebSetRequest(
        photo=photo,
        media_type=media_type,
        name=(form.name or "").strip() or "product",
        formats=list(form.formats),
        lifestyle_scene=form.lifestyle_scene or "",
        on_model=bool(form.on_model),
        model_description=form.model_description,  # blank falls back in build_edit_instruction
        on_model_scene=form.on_model_scene,
        poses=list(form.poses) or [DEFAULT_POSE],
        background_preset=form.background_preset,
        film_grain=bool(form.film_grain),
        social_base="lifestyle" if form.social_base == "lifestyle" else "cutout",
        fill=form.fill or "solid",
        background=normalize_color(form.background),
        overlay=form.overlay(container.brand_kit),
        brand_kit=container.brand_kit,
    )


def web_estimate_markdown(container: AppContainer, form: WebSetForm) -> str:
    try:
        request = _web_request(container, form, b"", "image/png")
    except ValueError as exc:
        return str(exc)
    estimate = container.build_web_set.estimate(request)
    remaining = container.history.spend().remaining_today_usd
    text = f"Estimated cost: **{_usd(estimate)}** · Remaining budget today: **{_usd(remaining)}**"
    if estimate > remaining:
        text += (
            "\n\n⛔ Exceeds daily budget: remove the lifestyle scene, on-model photo, or AI scene extension."
        )
    return text


async def generate_web_set(container: AppContainer, photo_path: str | None, form: WebSetForm) -> WebSetView:
    """Run the web-set use case; every problem is reported in the view, never raised."""
    if not photo_path:
        return WebSetView(errors_markdown="⚠️ Upload a real product photo first.")
    try:
        photo = Path(photo_path).read_bytes()
        media_type = mimetypes.guess_type(photo_path)[0] or "image/png"
        request = _web_request(container, form, photo, media_type)
        result = await container.build_web_set(request)
    except BudgetExceededError as exc:
        return WebSetView(errors_markdown=f"⛔ Daily budget exceeded: {exc}")
    except (ValueError, KeyError, OSError) as exc:
        return WebSetView(errors_markdown=f"⚠️ Could not generate set: {exc}")
    except ProviderError as exc:
        return WebSetView(errors_markdown=f"⛔ AI provider failed: {exc}")
    if not result.assets:
        problems = "\n".join(f"- {w}" for w in result.warnings)
        cost = _usd(result.cost_usd)
        return WebSetView(
            errors_markdown=f"⛔ No formats were generated (cost already incurred: **{cost}**):\n{problems}"
        )
    notice = form.overlay_notice(container.brand_kit)
    return _web_set_view(container, request.name, result, [notice] if notice else [])


def _web_set_view(
    container: AppContainer, name: str, result: WebSetResult, notices: list[str] | None = None
) -> WebSetView:
    items = [(result.files[a.key], _asset_label(container, a)) for a in result.assets]
    zip_path = _zip_outputs(container, name, result)
    per_asset = {w for asset in result.assets for w in asset.warnings}
    warnings = [f"- {w}" for w in [*(notices or []), *dict.fromkeys(result.warnings)] if w not in per_asset]
    for asset in result.assets:
        label = _asset_label(container, asset)
        warnings += [f"- **{label}:** {w}" for w in dict.fromkeys(asset.warnings)]
    count, cost = len(result.assets), _usd(result.cost_usd)
    summary = f"{count} format(s) · total cost **{cost}** · saved to history"
    return WebSetView(
        items=items,
        files=[path for path, _ in items] + [zip_path],
        zip_path=zip_path,
        summary_markdown=summary,
        warnings_markdown="### ⚠️ Fidelity warnings\n" + "\n".join(warnings) if warnings else "",
    )


def _asset_label(container: AppContainer, asset: WebAsset) -> str:
    """Format label; on-model outputs also name their pose."""
    return _pose_label(asset.pose) if asset.pose else web_format_label(container, asset.profile_id)


def _pose_label(pose: str) -> str:
    return f"{WEB_FORMAT_LABELS[ON_MODEL]} · {get_pose(pose).label}"


def _zip_outputs(container: AppContainer, name: str, result: WebSetResult) -> str:
    slug = slugify(name, default="product")
    folder = container.storage.root / EXPORTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid4().hex[:8]}-{slug}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for profile_id, ref in result.files.items():
            archive.write(ref, f"{slug}-{profile_id}{Path(ref).suffix}")
    return str(path)


# --- Brand Kit ---------------------------------------------------------------------------

PREVIEW_PROFILE = "ig_post_4x5"
PREVIEW_CANVAS = "#D9D9D9"
PREVIEW_SCALE = 0.5
PREVIEW_SAMPLE = OverlayContent(headline="New Season Drop", price="$29", cta="Shop now", promo="-20%")


@dataclass(frozen=True)
class BrandKitForm:
    """Values of the Brand Kit form; `logo_path` is the stored logo or a fresh upload."""

    name: str
    primary: str
    accent: str
    light: str
    display_font: str
    body_font: str
    tone: str = ""
    logo_path: str | None = None


def font_choices(fonts_dir: Path = DEFAULT_FONTS_DIR) -> list[str]:
    return sorted(p.name for p in fonts_dir.iterdir() if p.suffix.lower() in {".ttf", ".otf"})


def brand_kit_form(container: AppContainer) -> BrandKitForm:
    kit = container.brand_kit
    roles = kit.roles()
    return BrandKitForm(
        name=kit.name,
        primary=roles.primary,
        accent=roles.accent,
        light=roles.light,
        display_font=kit.fonts[0] if kit.fonts else DEFAULT_DISPLAY_FONT,
        body_font=kit.fonts[1] if len(kit.fonts) > 1 else DEFAULT_BODY_FONT,
        tone=kit.tone or "",
        logo_path=str(kit.logo_path) if kit.logo_path else None,
    )


def _brand_kit(form: BrandKitForm, logo_path: Path | None) -> BrandKit:
    if not (form.name or "").strip():
        raise ValueError("Brand name is required.")
    colors = [c for c in (normalize_color(v) for v in (form.primary, form.accent, form.light)) if c]
    if len(colors) != 3:
        raise ValueError("Define all three colors (primary, accent, and panel background).")
    return BrandKit(
        name=form.name.strip(),
        colors=colors,
        fonts=[form.display_font or DEFAULT_DISPLAY_FONT, form.body_font or DEFAULT_BODY_FONT],
        tone=(form.tone or "").strip() or None,
        logo_path=logo_path,
    )


def brand_preview(container: AppContainer, form: BrandKitForm) -> tuple[Image.Image | None, str]:
    """A sample overlay with the form's (unsaved) values on a neutral canvas."""
    try:
        kit = _brand_kit(form, Path(form.logo_path) if form.logo_path else None)
        profile = container.profiles.get(PREVIEW_PROFILE)
        size = (round(profile.width_px * PREVIEW_SCALE), round(profile.height_px * PREVIEW_SCALE))
        content = replace(PREVIEW_SAMPLE, show_logo=kit.logo_path is not None)
        image = compose_overlay(Image.new("RGB", size, PREVIEW_CANVAS), content, profile, kit)
    except (ValueError, OSError) as exc:
        return None, f"⚠️ {exc}"
    return image, ""


def save_brand_kit(container: AppContainer, form: BrandKitForm) -> str:
    """Persist the kit as the user copy under the data dir; a new logo upload is stored there too."""
    store = container.brand_kits
    try:
        logo = Path(form.logo_path) if form.logo_path else None
        kit = _brand_kit(form, logo)  # validate before touching any file
        # The form edits the three color roles; keep the rest of the palette (prompt colors).
        kit = kit.model_copy(update={"colors": [*kit.colors, *container.brand_kit.extra_colors]})
        current = container.brand_kit.logo_path
        if logo is not None and (current is None or logo.resolve() != Path(current).resolve()):
            kit = kit.model_copy(update={"logo_path": store.save_logo(logo.read_bytes())})
        path = store.save(kit)
    except (ValueError, OSError) as exc:
        return f"⚠️ Not saved: {exc}"
    return f"✅ Brand kit saved to `{path}`. It will be used in upcoming web sets."
