"""Print placement presets, cm <-> px conversion at 300 DPI, and effective resolution checks."""

from dataclasses import dataclass
from typing import Literal

DEFAULT_DPI = 300
CM_PER_INCH = 2.54

READY_DPI_THRESHOLD = 250.0
UPSCALE_DPI_THRESHOLD = 150.0


@dataclass(frozen=True)
class PlacementPreset:
    id: str
    name: str
    width_cm: float
    max_height_cm: float


PLACEMENTS: tuple[PlacementPreset, ...] = (
    PlacementPreset("full_front", "Full front (28 cm wide)", 28.0, 35.0),
    PlacementPreset("full_back", "Full back (30 cm wide)", 30.0, 38.0),
    PlacementPreset("left_chest", "Left chest / pocket (9 cm wide)", 9.0, 9.0),
    PlacementPreset("sleeve", "Sleeve (8 cm wide)", 8.0, 8.0),
)

PLACEMENTS_BY_ID: dict[str, PlacementPreset] = {p.id: p for p in PLACEMENTS}


def cm_to_px(cm: float, dpi: int = DEFAULT_DPI) -> int:
    if cm <= 0:
        raise ValueError("size in cm must be positive")
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    return max(1, round(cm / CM_PER_INCH * dpi))


def px_to_cm(px: int, dpi: int = DEFAULT_DPI) -> float:
    if px <= 0:
        raise ValueError("size in pixels must be positive")
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    return px / dpi * CM_PER_INCH


@dataclass(frozen=True)
class ResolutionAssessment:
    target_width_cm: float
    target_height_cm: float
    target_width_px: int
    target_height_px: int
    effective_dpi: float
    status: Literal["ready", "upscale_recommended", "too_low"]
    message: str


def assess_resolution(
    image_width: int,
    image_height: int,
    target_width_cm: float,
    *,
    dpi: int = DEFAULT_DPI,
) -> ResolutionAssessment:
    """Measure effective print DPI when scaling an image to `target_width_cm` (preserving aspect ratio)."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    if target_width_cm <= 0:
        raise ValueError("target width in cm must be positive")

    aspect = image_height / image_width
    target_height_cm = round(target_width_cm * aspect, 2)
    target_width_px = cm_to_px(target_width_cm, dpi)
    target_height_px = cm_to_px(target_height_cm, dpi)
    effective_dpi = image_width / (target_width_cm / CM_PER_INCH)

    if effective_dpi >= READY_DPI_THRESHOLD:
        status: Literal["ready", "upscale_recommended", "too_low"] = "ready"
        message = (
            f"Ready to print at {target_width_cm:.1f} x {target_height_cm:.1f} cm "
            f"({effective_dpi:.0f} effective DPI)."
        )
    elif effective_dpi >= UPSCALE_DPI_THRESHOLD:
        status = "upscale_recommended"
        message = (
            f"Resolution is moderate ({effective_dpi:.0f} effective DPI at "
            f"{target_width_cm:.1f} x {target_height_cm:.1f} cm). "
            "AI upscaling will be applied automatically."
        )
    else:
        status = "too_low"
        message = (
            f"Low resolution ({effective_dpi:.0f} effective DPI at "
            f"{target_width_cm:.1f} x {target_height_cm:.1f} cm). "
            "Consider a smaller print size or a higher-resolution source file."
        )

    return ResolutionAssessment(
        target_width_cm=round(target_width_cm, 2),
        target_height_cm=target_height_cm,
        target_width_px=target_width_px,
        target_height_px=target_height_px,
        effective_dpi=round(effective_dpi, 1),
        status=status,
        message=message,
    )
