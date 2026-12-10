"""Edit one region of a finished image with the model, and keep every other pixel.

An image model redraws the whole frame it gets. To fix one detail (a prop held the wrong way) the
marketing CLI sends it a square crop with some context around the region, and puts its answer
back only inside the region, with a feathered edge. The model's slight global color drift is
measured on the crop's context, where nothing should change, and removed before pasting.

Boxes are pixels: left, top, right (exclusive), bottom (exclusive).
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PixelBox = tuple[int, int, int, int]


def context_box(region: PixelBox, image_size: tuple[int, int], *, margin: int) -> PixelBox:
    """The square around `region` grown by `margin` on every side, moved to fit inside the image."""
    left, top, right, bottom = region
    width, height = image_size
    side = min(max(right - left, bottom - top) + 2 * margin, width, height)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    x0 = int(min(max(round(cx - side / 2), 0), width - side))
    y0 = int(min(max(round(cy - side / 2), 0), height - side))
    return (x0, y0, x0 + side, y0 + side)


def paste_region_edit(
    base: Image.Image, edited: Image.Image, *, crop: PixelBox, region: PixelBox, feather: int
) -> Image.Image:
    """`base` with `region` taken from `edited`, the model's answer for the `crop` of `base`.

    `edited` may come back at another size; it is resized to the crop. Its color drift, the mean
    difference from `base` over the crop outside the region, is removed first. The region's edge
    blends over `feather` pixels, just outside the region.
    """
    rgb = base.convert("RGB")
    left, top, right, bottom = crop
    size = (right - left, bottom - top)
    original = np.asarray(rgb.crop(crop)).astype(float)
    answer = np.asarray(edited.convert("RGB").resize(size, Image.Resampling.LANCZOS)).astype(float)

    local = (region[0] - left, region[1] - top, region[2] - left, region[3] - top)
    inside = Image.new("L", size, 0)
    ImageDraw.Draw(inside).rectangle((local[0], local[1], local[2] - 1, local[3] - 1), fill=255)
    context = np.asarray(inside) == 0
    if context.any():
        answer = answer + (original[context].mean(axis=0) - answer[context].mean(axis=0))

    grown = Image.new("L", size, 0)
    ImageDraw.Draw(grown).rectangle(
        (local[0] - feather, local[1] - feather, local[2] - 1 + feather, local[3] - 1 + feather), fill=255
    )
    mask = (
        np.asarray(grown.filter(ImageFilter.GaussianBlur(max(feather, 1) / 2))).astype(float)[..., None] / 255
    )
    mask = np.maximum(mask, np.asarray(inside).astype(float)[..., None] / 255)
    patch = np.clip(np.rint(original * (1 - mask) + answer * mask), 0, 255).astype(np.uint8)
    out = rgb.copy()
    out.paste(Image.fromarray(patch, "RGB"), (left, top))
    return out
