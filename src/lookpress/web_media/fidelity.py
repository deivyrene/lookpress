"""Print-fidelity check: does the printed design of the original photo survive in an AI edit?

AI edits move, scale and relight the garment, so a pixel-aligned diff is meaningless. Instead the
print region of the original is searched in the edited image by multi-scale normalized
cross-correlation (NCC) on small grayscale copies. The best match is the score: ~1 when the print
is reproduced, lower when it was redrawn or garbled. It is a cheap heuristic (no perspective, no
rotation), meant to trigger a warning, not to certify fidelity.
"""

import io

import numpy as np
from PIL import Image

from lookpress.core.domain.layout import Box

# Flat product photos of tees: the print sits on the chest, around the middle of the frame.
DEFAULT_PRINT_REGION = Box(0.3, 0.3, 0.7, 0.7)
WORK_LONG_SIDE = 160
# Print width as a share of the edited image width, searched geometrically.
_SCALE_MIN, _SCALE_MAX, _SCALE_STEPS = 0.08, 1.0, 14
_FINE_STEP, _FINE_STEPS = 0.015, 6
_MIN_TEMPLATE_PX = 8
_FLAT_EPS = 1e-6


def print_similarity(
    original: bytes,
    edited: bytes,
    *,
    region: Box = DEFAULT_PRINT_REGION,
    work_long_side: int = WORK_LONG_SIDE,
) -> float:
    """Best NCC (0..1) of the original's print region anywhere in the edited image, at any scale.

    A featureless region (nothing to compare) scores 0.
    """
    # Both sides are reduced with the same filter so an untouched print matches exactly.
    source = _resize_long_side(_gray(original), work_long_side)
    target = _resize_long_side(_gray(edited), work_long_side)
    template = source.crop(region.to_pixels(*source.size))
    aspect = template.height / template.width

    pixels = np.asarray(target, dtype=np.float64)

    def score_at(fraction: float) -> float:
        width = round(target.width * fraction)
        height = round(width * aspect)
        if min(width, height) < _MIN_TEMPLATE_PX or width > target.width or height > target.height:
            return 0.0
        resample = Image.BOX if width <= template.width else Image.BILINEAR
        scaled = np.asarray(template.resize((width, height), resample), dtype=np.float64)
        return _max_ncc(pixels, scaled)

    # Coarse geometric sweep, then a fine sweep around the best scale.
    coarse = {float(f): score_at(float(f)) for f in np.geomspace(_SCALE_MIN, _SCALE_MAX, _SCALE_STEPS)}
    center = max(coarse, key=coarse.__getitem__)
    fine = (score_at(center * (1 + step * _FINE_STEP)) for step in range(-_FINE_STEPS, _FINE_STEPS + 1))
    best = max(max(coarse.values()), *fine)
    return float(min(1.0, max(0.0, best)))


def _gray(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    if "A" in image.getbands():
        flat = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(flat, image.convert("RGBA"))
    return image.convert("L")


def _resize_long_side(image: Image.Image, long_side: int) -> Image.Image:
    scale = long_side / max(image.size)
    if scale >= 1:
        return image
    return image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.BOX)


def _max_ncc(image: np.ndarray, template: np.ndarray) -> float:
    """Maximum zero-mean normalized cross-correlation over all valid placements (FFT based)."""
    h, w = template.shape
    n = h * w
    t = template - template.mean()
    t_norm = np.sqrt(np.sum(t * t))
    if t_norm < _FLAT_EPS:
        return 0.0

    fh, fw = image.shape[0] + h - 1, image.shape[1] + w - 1
    spectrum = np.fft.rfft2(image, (fh, fw)) * np.fft.rfft2(t[::-1, ::-1], (fh, fw))
    numerator = np.fft.irfft2(spectrum, (fh, fw))[h - 1 : image.shape[0], w - 1 : image.shape[1]]

    sums = _window_sums(image, h, w)
    sums_sq = _window_sums(image * image, h, w)
    variance = np.maximum(sums_sq - sums * sums / n, 0.0)
    denominator = np.sqrt(variance) * t_norm
    valid = denominator > _FLAT_EPS * n
    if not valid.any():
        return 0.0
    return float(np.max(numerator[valid] / denominator[valid]))


def _window_sums(values: np.ndarray, h: int, w: int) -> np.ndarray:
    integral = np.pad(values, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]
