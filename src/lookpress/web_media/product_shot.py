"""Product-preserving shots: cut the real product out of its photo and composite it locally.

This is the fidelity guard for ecommerce images. The only paid step is background removal; the
product's own pixels (garment, print, collar logo) are only scaled, never regenerated, so the
printed text cannot be garbled the way an AI edit can garble it.
"""

import asyncio
import io

import numpy as np
from PIL import Image, ImageFilter

from lookpress.core.domain.generation import GeneratedImage
from lookpress.core.domain.layout import Box
from lookpress.core.ports import BackgroundRemover

RGB = tuple[int, int, int]

SHADOW_OPACITY = 0.28
SHADOW_BLUR_RATIO = 0.025  # of the product's height
SHADOW_OFFSET_RATIO = 0.018

# Background removal often keeps the photo's own drop shadow as a soft, semi-transparent smear.
ALPHA_CUTOFF = 0.35  # alpha below this share is treated as background
MIN_COMPONENT_SHARE = 0.1  # components smaller than this share of the largest are dropped
EDGE_FEATHER_PX = 1.0
_LABEL_LONG_SIDE = 256  # components are found on a reduced mask, then mapped back


async def cut_out_product(photo: bytes, remover: BackgroundRemover) -> tuple[Image.Image, GeneratedImage]:
    """Remove the photo's background and trim to the product. Raises `ValueError` if nothing is left."""
    call = await remover.remove_background(photo)
    image = Image.open(io.BytesIO(call.data))
    image.load()
    cutout = await asyncio.to_thread(clean_cutout_alpha, image.convert("RGBA"))
    if cutout.getchannel("A").getbbox() is None:
        raise ValueError("background removal left no product pixels")
    return trim_to_content(cutout), call


def clean_cutout_alpha(
    image: Image.Image,
    *,
    cutoff: float = ALPHA_CUTOFF,
    min_component_share: float = MIN_COMPONENT_SHARE,
    feather_px: float = EDGE_FEATHER_PX,
) -> Image.Image:
    """Remove soft shadow ghosts and stray islands from a background-removed RGBA image.

    Alpha below `cutoff` becomes fully transparent; of what remains, only the main connected
    component(s) are kept. The kept region gets a slight feather on its real edge only, so the
    product keeps a clean, anti-aliased silhouette. RGB values are untouched.
    """
    rgba = image.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"))
    solid = alpha >= round(cutoff * 255)
    if not solid.any():
        return rgba
    keep = solid & _main_components(solid, min_component_share)
    mask = Image.fromarray((keep * 255).astype(np.uint8), "L")
    if feather_px > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(feather_px))
    # The feather only softens the kept region inward; nothing outside it comes back.
    cleaned = np.where(keep, np.minimum(alpha, np.asarray(mask)), 0).astype(np.uint8)
    out = rgba.copy()
    out.putalpha(Image.fromarray(cleaned, "L"))
    return out


def _main_components(solid: np.ndarray, min_share: float) -> np.ndarray:
    """Full-size mask of the cells belonging to the largest connected component(s) of `solid`."""
    height, width = solid.shape
    scale = min(1.0, _LABEL_LONG_SIDE / max(height, width))
    small_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    # BOX + "> 0": a reduced cell is set when any of its pixels is, so thin parts stay connected.
    small = np.asarray(Image.fromarray(solid.astype(np.uint8) * 255, "L").resize(small_size, Image.BOX)) > 0
    labels, sizes = _label(small)
    if not sizes:
        return np.zeros_like(solid)
    largest = max(sizes)
    kept = [i + 1 for i, size in enumerate(sizes) if size >= largest * min_share]
    keep_small = np.isin(labels, kept).astype(np.uint8) * 255
    keep_full = Image.fromarray(keep_small, "L").resize((width, height), Image.NEAREST)
    keep_full = keep_full.filter(ImageFilter.MaxFilter(3))  # cover rounding at cell borders
    return np.asarray(keep_full) > 0


def _label(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """4-connected component labels (1..n) of a boolean mask, plus each component's size.

    Vectorized: every cell starts with its own flat index, takes the minimum of its 4-neighbors
    and then jumps to the label of the cell its label points to, until nothing changes. Labels
    are numbered in raster order of each component's first cell.
    """
    height, width = mask.shape
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32), []
    sentinel = height * width + 1
    labels = np.where(mask, np.arange(1, height * width + 1, dtype=np.int64).reshape(height, width), 0)
    while True:
        work = np.where(mask, labels, sentinel)
        low = work.copy()
        np.minimum(low[1:, :], work[:-1, :], out=low[1:, :])
        np.minimum(low[:-1, :], work[1:, :], out=low[:-1, :])
        np.minimum(low[:, 1:], work[:, :-1], out=low[:, 1:])
        np.minimum(low[:, :-1], work[:, 1:], out=low[:, :-1])
        flat = np.where(mask, low, 0).ravel()
        while True:  # pointer jumping: a label is the index of a cell of the same component
            jumped = np.where(flat > 0, flat[np.maximum(flat, 1) - 1], 0)
            if np.array_equal(jumped, flat):
                break
            flat = jumped
        updated = flat.reshape(height, width)
        if np.array_equal(updated, labels):
            break
        labels = updated
    _, inverse = np.unique(labels[mask], return_inverse=True)
    out = np.zeros(mask.shape, dtype=np.int32)
    out[mask] = inverse + 1
    return out, np.bincount(inverse).tolist()


def trim_to_content(image: Image.Image) -> Image.Image:
    """Crop an RGBA image to the bounding box of its non-transparent pixels."""
    bbox = image.getchannel("A").getbbox() if "A" in image.getbands() else None
    return image.crop(bbox) if bbox else image


def composite_product(
    product: Image.Image,
    size: tuple[int, int],
    box: Box,
    *,
    background: RGB | Image.Image,
    shadow: bool = True,
    vertical_bias: float = 0.5,
) -> Image.Image:
    """Fit `product` (whole, aspect preserved, centered) inside `box` of a `size` canvas.

    The product is never cropped. With `shadow`, a soft drop shadow derived from its alpha
    grounds it on the background. `vertical_bias` places it in the box's vertical slack (0.5 is
    centered, lower sits higher). Returns an opaque RGB image.
    """
    width, height = size
    if isinstance(background, Image.Image):
        if background.size != size:
            raise ValueError(f"background is {background.size}, expected {size}")
        canvas = background.convert("RGBA")
    else:
        canvas = Image.new("RGBA", size, (*background, 255))

    left, top, right, bottom = box.to_pixels(width, height)
    fitted = fit_inside(product.convert("RGBA"), right - left, bottom - top)
    x = left + (right - left - fitted.width) // 2
    y = top + round((bottom - top - fitted.height) * vertical_bias)

    if shadow:
        canvas = Image.alpha_composite(canvas, _drop_shadow(fitted, size, (x, y)))
    canvas.alpha_composite(fitted, (x, y))
    return canvas.convert("RGB")


def fit_inside(image: Image.Image, max_width: int, max_height: int) -> Image.Image:
    """Scale to the largest size that fits `max_width x max_height` (no resample at scale 1)."""
    scale = min(max_width / image.width, max_height / image.height)
    target = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    if target == image.size:
        return image
    return image.resize(target, Image.LANCZOS)


def _drop_shadow(product: Image.Image, size: tuple[int, int], origin: tuple[int, int]) -> Image.Image:
    mask = Image.new("L", size, 0)
    offset = round(product.height * SHADOW_OFFSET_RATIO)
    alpha = product.getchannel("A").point(lambda a: round(a * SHADOW_OPACITY))
    mask.paste(alpha, (origin[0], origin[1] + offset))
    mask = mask.filter(ImageFilter.GaussianBlur(max(1.0, product.height * SHADOW_BLUR_RATIO)))
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    layer.putalpha(mask)
    return layer
