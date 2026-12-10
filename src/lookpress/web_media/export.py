"""Export a finished web/social canvas to the profile's file format (opaque sRGB JPEG/WebP)."""

import io

from PIL import Image, ImageCms

from lookpress.core.domain import OutputProfile
from lookpress.printing.prepare_for_print import flatten_on_white

JPEG_QUALITY = 90
WEBP_QUALITY = 88
_PIL_FORMATS = {"jpeg": "JPEG", "webp": "WEBP", "png": "PNG"}
MEDIA_TYPES = {"jpeg": "image/jpeg", "webp": "image/webp", "png": "image/png"}
_SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))


def to_srgb(image: Image.Image) -> Image.Image:
    """Convert an image tagged with an ICC profile (e.g. Display P3 phone photos) to sRGB.

    Untagged images are assumed to be sRGB already. Unreadable profiles are ignored.
    """
    icc = image.info.get("icc_profile")
    if not icc:
        return image
    try:
        source = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        rgb = image.convert("RGBA" if "A" in image.getbands() else "RGB")
        converted = ImageCms.profileToProfile(rgb, source, _SRGB, outputMode=rgb.mode)
    except (ImageCms.PyCMSError, OSError, ValueError):
        converted = image.copy()
    converted.info.pop("icc_profile", None)
    return converted


def export_web(image: Image.Image, profile: OutputProfile) -> bytes:
    """Encode `image` (already at the profile size) as an opaque sRGB file with the profile's DPI."""
    expected = (profile.width_px, profile.height_px)
    if None not in expected and image.size != expected:
        raise ValueError(f"canvas is {image.width}x{image.height}, expected {expected[0]}x{expected[1]}")
    rgb = flatten_on_white(to_srgb(image))
    fmt = profile.format.value
    options: dict[str, object] = {"dpi": (profile.dpi, profile.dpi)}
    if fmt == "jpeg":
        options |= {"quality": JPEG_QUALITY, "optimize": True, "subsampling": 0}
    elif fmt == "webp":
        options |= {"quality": WEBP_QUALITY, "method": 4}
    buf = io.BytesIO()
    rgb.save(buf, format=_PIL_FORMATS[fmt], **options)
    return buf.getvalue()


DELIVERABLE_MAX_LONG_SIDE = 2400


def export_deliverable(
    image: Image.Image,
    aspect_ratio: str,
    *,
    max_long_side: int = DELIVERABLE_MAX_LONG_SIDE,
    focus: tuple[float, float] = (0.5, 0.5),
) -> bytes:
    """A web-ready WebP: cropped to `aspect_ratio` around `focus`, long side capped, never upscaled.

    `focus` is the point (fractions of width and height) the crop keeps as centered as it can.
    """
    try:
        ratio_w, ratio_h = (int(part) for part in aspect_ratio.split(":"))
        if ratio_w <= 0 or ratio_h <= 0:
            raise ValueError
    except ValueError:
        raise ValueError(f"invalid aspect ratio {aspect_ratio!r}, expected W:H") from None
    rgb = flatten_on_white(to_srgb(image))
    width = min(rgb.width, rgb.height * ratio_w // ratio_h)
    height = min(rgb.height, width * ratio_h // ratio_w)
    left = round(min(max(focus[0] * rgb.width - width / 2, 0), rgb.width - width))
    top = round(min(max(focus[1] * rgb.height - height / 2, 0), rgb.height - height))
    cropped = rgb.crop((left, top, left + width, top + height))
    scale = min(1.0, max_long_side / max(cropped.size))
    if scale < 1.0:
        size = (round(cropped.width * scale), round(cropped.height * scale))
        cropped = cropped.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    cropped.save(buf, format="WEBP", quality=WEBP_QUALITY, method=6)
    return buf.getvalue()
