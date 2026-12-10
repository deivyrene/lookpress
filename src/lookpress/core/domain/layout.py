"""Layout geometry shared by web compositions: boxes in fractions of the canvas."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in canvas fractions (0..1): left, top, right, bottom."""

    left: float
    top: float
    right: float
    bottom: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.left < self.right <= 1.0 and 0.0 <= self.top < self.bottom <= 1.0):
            raise ValueError(f"invalid box {self}: needs 0 <= left < right <= 1 and 0 <= top < bottom <= 1")

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        """(left, top, right, bottom) in whole pixels of a `width x height` canvas."""
        return (
            round(self.left * width),
            round(self.top * height),
            round(self.right * width),
            round(self.bottom * height),
        )
