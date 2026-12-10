"""Subtle film grain for AI images: free, local and deterministic.

AI edits look unnaturally clean; a little luminance noise (the same offset on R, G and B, so no
color speckles) makes them read as photographs without touching the print's colors or shapes.
It is applied to the final, already sRGB canvas right before export, so the grain is per output
pixel (not upscaled away) and no color profile is lost on the way.
"""

import numpy as np
from PIL import Image

DEFAULT_GRAIN_SIGMA = 3.0  # standard deviation in 8-bit levels
DEFAULT_GRAIN_SEED = 7


def add_film_grain(
    image: Image.Image, *, sigma: float = DEFAULT_GRAIN_SIGMA, seed: int = DEFAULT_GRAIN_SEED
) -> Image.Image:
    """`image` (RGB) with zero-mean Gaussian luminance noise, same size."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
    # Whole levels, one per pixel, added to every channel: a pure luminance offset.
    noise = np.rint(np.random.default_rng(seed).normal(0.0, sigma, pixels.shape[:2])).astype(np.int16)
    grained = np.clip(pixels + noise[..., None], 0, 255).astype(np.uint8)
    return Image.fromarray(grained, "RGB")
