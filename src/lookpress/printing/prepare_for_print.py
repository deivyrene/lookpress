"""Print pipeline: turn a generated design into a file a print shop can use as-is.

The steps come from the `OutputProfile.post_process` list, in order. Paid operations
(background removal, AI upscaling) go through ports; everything else is local Pillow/numpy.
The final file is always re-read and validated against the profile, so the attached
`ValidationReport` describes the exact bytes returned. CPU-bound Pillow/numpy work runs in a
worker thread (`asyncio.to_thread`) so the UI event loop stays responsive.

DTF notes (spikes/FINDINGS.md): remove-bg leaves many semi-transparent pixels that print as
halos, so `harden_alpha` thresholds the alpha channel; `upscale/fast` only takes 1 MP, so when
the provider cannot reach the target size the pipeline finishes with a Lanczos resample.
"""

import asyncio
import io
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from lookpress.core.domain import OutputProfile, Transparency
from lookpress.core.domain.generation import ProviderError
from lookpress.core.ports import BackgroundRemover, CostLedger, Upscaler

_PIL_FORMATS = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP"}
_MEDIA_TYPES = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}


@dataclass(frozen=True)
class PrintOptions:
    alpha_threshold: int = 128
    soft_alpha_warning_ratio: float = 0.25
    max_upscale_passes: int = 2
    remove_specks: bool = True
    decontaminate_edges: bool = True
    palette_colors: int = 4
    upscale_prompt: str | None = None


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    profile_id: str
    width: int
    height: int
    mode: str
    format: str | None
    dpi: int | None
    semi_transparent_px: int
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def long_side_px(self) -> int:
        return max(self.width, self.height)


@dataclass(frozen=True)
class PrintResult:
    data: bytes = field(repr=False)
    media_type: str
    width: int
    height: int
    report: ValidationReport
    soft_alpha_ratio: float
    cost_usd: float
    steps: list[str]
    warnings: list[str]


# --- pure image operations -------------------------------------------------------------


def soft_alpha_ratio(image: Image.Image) -> float:
    """Share of visible pixels (alpha > 0) that are semi-transparent (0 < alpha < 255)."""
    if "A" not in image.getbands():
        return 0.0
    alpha = np.asarray(image.getchannel("A"))
    visible = np.count_nonzero(alpha)
    if not visible:
        return 0.0
    return float(np.count_nonzero(alpha < 255) - (alpha.size - visible)) / visible


def decontaminate_edges(image: Image.Image) -> Image.Image:
    """Replace RGB of semi-transparent edge pixels with the mean RGB of opaque 8-neighbours.

    Prevents white/gray background halos from bleeding into edges when alpha is hardened for DTF.
    """
    if "A" not in image.getbands():
        return image
    rgba = np.array(image.convert("RGBA"))
    alpha = rgba[..., 3]
    semi = (alpha > 0) & (alpha < 255)
    if not semi.any():
        return image
    opaque = alpha == 255
    if not opaque.any():
        return image

    h, w = alpha.shape
    pad_rgb = np.pad(rgba[..., :3].astype(np.float32), ((1, 1), (1, 1), (0, 0)))
    pad_mask = np.pad(opaque.astype(np.float32), ((1, 1), (1, 1)))
    sum_rgb = np.zeros((h, w, 3), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            m = pad_mask[dy : dy + h, dx : dx + w]
            sum_rgb += pad_rgb[dy : dy + h, dx : dx + w] * m[..., None]
            count += m
    replace_mask = semi & (count > 0)
    if replace_mask.any():
        rgba[replace_mask, :3] = np.clip(
            np.round(sum_rgb[replace_mask] / count[replace_mask, None]), 0, 255
        ).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def harden_alpha(image: Image.Image, threshold: int = 128) -> Image.Image:
    """Alpha >= threshold becomes fully opaque, the rest fully transparent (color cleared)."""
    rgba = np.array(image.convert("RGBA"))
    opaque = rgba[..., 3] >= threshold
    rgba[..., 3] = np.where(opaque, 255, 0)
    rgba[~opaque] = 0
    return Image.fromarray(rgba, "RGBA")


def remove_specks(image: Image.Image) -> tuple[Image.Image, int]:
    """Drop opaque pixels with no opaque 8-neighbour (stray dust left by bg removal)."""
    rgba = np.array(image.convert("RGBA"))
    opaque = rgba[..., 3] > 0
    padded = np.pad(opaque, 1)
    h, w = opaque.shape
    neighbours = np.zeros(opaque.shape, dtype=np.uint8)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            neighbours += padded[dy : dy + h, dx : dx + w]
    specks = opaque & (neighbours == 0)
    rgba[specks] = 0
    return Image.fromarray(rgba, "RGBA"), int(np.count_nonzero(specks))


def flatten_on_white(image: Image.Image) -> Image.Image:
    if "A" not in image.getbands():
        return image.convert("RGB")
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, image.convert("RGBA")).convert("RGB")


def resize_long_side(image: Image.Image, long_side: int) -> Image.Image:
    scale = long_side / max(image.size)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.LANCZOS)


def resize_cover(image: Image.Image, width: int, height: int) -> Image.Image:
    """Scale to cover `width x height` and center-crop the overflow."""
    scale = max(width / image.width, height / image.height)
    scaled = image.resize(
        (max(width, round(image.width * scale)), max(height, round(image.height * scale))), Image.LANCZOS
    )
    left, top = (scaled.width - width) // 2, (scaled.height - height) // 2
    return scaled.crop((left, top, left + width, top + height))


def reduce_palette(image: Image.Image, colors: int) -> Image.Image:
    """Quantize RGB to `colors` flat inks, keeping the alpha channel untouched.

    Only visible pixels are quantized, so fully transparent areas (stored as black) do not
    claim one of the inks.
    """
    if "A" not in image.getbands():
        return _quantize(image.convert("RGB"), colors)
    rgba = np.array(image.convert("RGBA"))
    visible = rgba[..., 3] > 0
    if not visible.any():
        return image.convert("RGBA")
    pixels = rgba[visible][:, :3]
    strip = Image.fromarray(pixels.reshape(1, -1, 3), "RGB")
    rgba[visible, :3] = np.asarray(_quantize(strip, colors)).reshape(-1, 3)
    return Image.fromarray(rgba, "RGBA")


def _quantize(image: Image.Image, colors: int) -> Image.Image:
    return image.quantize(colors=colors, method=Image.Quantize.MEDIANCUT).convert("RGB")


# --- validation ------------------------------------------------------------------------


def validate_against_profile(image: Image.Image | bytes, profile: OutputProfile) -> ValidationReport:
    """Check format, color mode, transparency, size, DPI and (DTF) hard alpha."""
    if isinstance(image, bytes):
        image = Image.open(io.BytesIO(image))
        image.load()
    issues: list[ValidationIssue] = []

    def issue(code: str, message: str) -> None:
        issues.append(ValidationIssue(code, message))

    expected_format = _PIL_FORMATS[profile.format.value]
    if image.format is not None and image.format != expected_format:
        issue("format", f"format is {image.format}, expected {expected_format}")

    if image.mode != profile.color_mode:
        issue("color_mode", f"color mode is {image.mode}, expected {profile.color_mode}")

    has_alpha = "A" in image.getbands()
    if profile.transparency is Transparency.REQUIRED and not has_alpha:
        issue("transparency", "transparency required but the image has no alpha channel")
    elif profile.transparency is Transparency.REQUIRED and image.getchannel("A").getextrema()[0] == 255:
        issue("transparency", "transparency required but every pixel is opaque (background not removed?)")
    if profile.transparency is Transparency.FORBIDDEN and has_alpha:
        issue("transparency", "transparency forbidden but the image has an alpha channel")

    width, height = image.size
    if profile.width_px and profile.height_px and (width, height) != (profile.width_px, profile.height_px):
        issue("size", f"size is {width}x{height}, expected {profile.width_px}x{profile.height_px}")
    if profile.min_long_side_px and max(width, height) < profile.min_long_side_px:
        issue("min_size", f"long side is {max(width, height)}px, needs >= {profile.min_long_side_px}px")

    dpi = _read_dpi(image)
    # WebP has no resolution field, so its DPI cannot be checked (irrelevant on screens anyway).
    if dpi != profile.dpi and expected_format != "WEBP":
        issue("dpi", f"dpi is {dpi or 'missing'}, expected {profile.dpi}")

    semi = 0
    if has_alpha:
        alpha = np.asarray(image.getchannel("A"))
        semi = int(np.count_nonzero((alpha > 0) & (alpha < 255)))
        if profile.transparency is Transparency.REQUIRED and semi:
            issue("semi_transparent", f"{semi} semi-transparent pixels would print as halos")

    return ValidationReport(
        profile_id=profile.id,
        width=width,
        height=height,
        mode=image.mode,
        format=image.format,
        dpi=dpi,
        semi_transparent_px=semi,
        issues=issues,
    )


def _read_dpi(image: Image.Image) -> int | None:
    dpi = image.info.get("dpi")
    if not dpi:
        return None
    return round(float(dpi[0]))


# --- pipeline --------------------------------------------------------------------------


class _Run:
    """Mutable state of one pipeline execution."""

    def __init__(self, image: Image.Image, profile: OutputProfile, options: PrintOptions) -> None:
        self.image = image
        self.profile = profile
        self.options = options
        self.cost_usd = 0.0
        self.steps: list[str] = []
        self.warnings: list[str] = []
        self.soft_ratio: float | None = None

    def measure_soft_alpha(self) -> None:
        if self.soft_ratio is not None:
            return
        self.soft_ratio = soft_alpha_ratio(self.image)
        if (
            self.profile.transparency is Transparency.REQUIRED
            and self.soft_ratio > self.options.soft_alpha_warning_ratio
        ):
            self.warnings.append(
                f"design depends on soft transparency ({self.soft_ratio:.0%} of visible pixels are "
                "semi-transparent); hardening the alpha will change how it looks"
            )


async def prepare_for_print(
    image: bytes,
    profile: OutputProfile,
    *,
    background_remover: BackgroundRemover | None = None,
    upscaler: Upscaler | None = None,
    ledger: CostLedger | None = None,
    options: PrintOptions | None = None,
) -> PrintResult:
    """Run the profile's post-process steps and export a validated file.

    Paid steps are skipped with a warning when their port is missing. Provider costs are
    summed in `PrintResult.cost_usd` and, when a `ledger` is given, recorded there too.
    """
    options = options or PrintOptions()
    source = await asyncio.to_thread(_decode, image)
    run = _Run(source, profile, options)

    async def remove_background() -> bool:
        if background_remover is None:
            run.warnings.append(
                "remove_background skipped: no background remover configured; the design keeps its "
                "background and will print as an opaque rectangle"
            )
            return False
        result = await background_remover.remove_background(await asyncio.to_thread(_encode_png, run.image))
        _charge(run, ledger, result.provider, result.model_id, result.cost_usd)
        run.image = await asyncio.to_thread(_decode, result.data)
        return True

    async def upscale() -> bool:
        await asyncio.to_thread(run.measure_soft_alpha)
        await _upscale(run, upscaler, ledger)
        return True

    def _harden_sync() -> None:
        run.measure_soft_alpha()
        if options.decontaminate_edges:
            run.image = decontaminate_edges(run.image)
        run.image = harden_alpha(run.image, options.alpha_threshold)
        if options.remove_specks:
            run.image, removed = remove_specks(run.image)
            if removed:
                run.warnings.append(f"removed {removed} stray pixels")
        if not np.asarray(run.image.getchannel("A")).any():
            run.warnings.append("image is fully transparent after hardening the alpha")

    async def harden() -> bool:
        await asyncio.to_thread(_harden_sync)
        return True

    async def resize_to_profile() -> bool:
        if profile.width_px and profile.height_px:
            run.image = await asyncio.to_thread(resize_cover, run.image, profile.width_px, profile.height_px)
        return True

    async def palette() -> bool:
        run.image = await asyncio.to_thread(reduce_palette, run.image, options.palette_colors)
        return True

    async def noop() -> bool:
        # DPI is written at export and validation always runs on the exported bytes.
        return True

    steps: dict[str, Callable[[], Awaitable[bool]]] = {
        "remove_background": remove_background,
        "upscale": upscale,
        "harden_alpha": harden,
        "resize_to_profile": resize_to_profile,
        "reduce_palette": palette,
        "set_dpi": noop,
        "validate": noop,
    }

    for name in profile.post_process:
        step = steps.get(name)
        if step is None:
            run.warnings.append(f"unknown post-process step '{name}' skipped")
            continue
        if await step():
            run.steps.append(name)

    data, report = await asyncio.to_thread(_export_and_validate, run.image, profile)
    soft_ratio = (
        run.soft_ratio if run.soft_ratio is not None else await asyncio.to_thread(soft_alpha_ratio, source)
    )
    return PrintResult(
        data=data,
        media_type=_MEDIA_TYPES[profile.format.value],
        width=report.width,
        height=report.height,
        report=report,
        soft_alpha_ratio=soft_ratio,
        cost_usd=run.cost_usd,
        steps=run.steps,
        warnings=run.warnings,
    )


async def _upscale(run: _Run, upscaler: Upscaler | None, ledger: CostLedger | None) -> None:
    target = run.profile.long_side_px
    if target is None or max(run.image.size) >= target:
        return
    passes = 0
    while upscaler is not None and passes < run.options.max_upscale_passes and max(run.image.size) < target:
        passes += 1
        before = run.image
        try:
            result = await upscaler.upscale(
                await asyncio.to_thread(_encode_png, before), prompt=run.options.upscale_prompt
            )
        except ProviderError as exc:
            # Earlier paid steps already ran: keep their output and finish locally.
            run.warnings.append(f"provider upscale failed ({exc}); continuing with a local resample")
            break
        _charge(run, ledger, result.provider, result.model_id, result.cost_usd)
        upscaled = await asyncio.to_thread(_decode_upscaled, before, result.data)
        if max(upscaled.size) <= max(before.size):
            run.warnings.append("provider upscale did not enlarge the image")
            break
        run.image = upscaled
    if max(run.image.size) < target:
        reason = "no upscaler configured; " if upscaler is None else ""
        run.warnings.append(
            f"{reason}resampled locally with Lanczos from {max(run.image.size)}px to {target}px"
        )
        run.image = await asyncio.to_thread(resize_long_side, run.image, target)


def _decode_upscaled(before: Image.Image, data: bytes) -> Image.Image:
    """Decode a provider upscale, restoring the alpha channel when the provider dropped it."""
    upscaled = _decode(data)
    if "A" in before.getbands() and "A" not in upscaled.getbands():
        upscaled = upscaled.convert("RGBA")
        upscaled.putalpha(before.getchannel("A").resize(upscaled.size, Image.LANCZOS))
    return upscaled


def _export_and_validate(image: Image.Image, profile: OutputProfile) -> tuple[bytes, ValidationReport]:
    data = _export(_conform(image, profile), profile)
    return data, validate_against_profile(data, profile)


def _charge(
    run: _Run, ledger: CostLedger | None, provider: str, model_id: str, cost_usd: float | None
) -> None:
    if cost_usd is None:
        return
    run.cost_usd += cost_usd
    if ledger is not None:
        ledger.record(provider=provider, model_id=model_id, cost_usd=cost_usd)


def _conform(image: Image.Image, profile: OutputProfile) -> Image.Image:
    if profile.transparency is Transparency.FORBIDDEN or profile.color_mode == "RGB":
        return flatten_on_white(image)
    return image.convert("RGBA")


def _export(image: Image.Image, profile: OutputProfile) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format=_PIL_FORMATS[profile.format.value], dpi=(profile.dpi, profile.dpi))
    return buf.getvalue()


def _encode_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _decode(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    return image
