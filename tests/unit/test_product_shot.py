import io

import numpy as np
import pytest
from PIL import Image

from lookpress.core.domain.generation import GeneratedImage
from lookpress.core.domain.layout import Box
from lookpress.web_media.product_shot import (
    clean_cutout_alpha,
    composite_product,
    cut_out_product,
    trim_to_content,
)


def _cutout(width: int = 100, height: int = 200) -> Image.Image:
    """Opaque red product with a transparent margin around it."""
    image = Image.new("RGBA", (width + 40, height + 40), (0, 0, 0, 0))
    image.paste(Image.new("RGBA", (width, height), (200, 30, 30, 255)), (20, 20))
    return image


def test_trim_to_content_crops_to_the_alpha_bbox() -> None:
    assert trim_to_content(_cutout(100, 200)).size == (100, 200)


def test_composite_fits_the_whole_product_inside_the_box_on_the_background() -> None:
    box = Box(0.1, 0.1, 0.9, 0.9)

    out = composite_product(
        trim_to_content(_cutout(100, 200)), (1000, 1000), box, background=(255, 255, 255), shadow=False
    )

    assert out.mode == "RGB"
    assert out.size == (1000, 1000)
    red = np.all(np.asarray(out) == (200, 30, 30), axis=-1)
    ys, xs = np.nonzero(red)
    # tall product fills the box height, centered horizontally, never cropped
    assert (ys.min(), ys.max() + 1) == (100, 900)
    assert xs.min() >= 100 and xs.max() < 900
    assert abs((xs.min() + xs.max() + 1) / 2 - 500) <= 1
    assert tuple(out.getpixel((5, 5))) == (255, 255, 255)


def test_composite_keeps_product_pixels_identical_at_native_scale() -> None:
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, size=(100, 100, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    product = Image.fromarray(pixels, "RGBA")

    out = composite_product(product, (100, 100), Box(0, 0, 1, 1), background=(255, 255, 255), shadow=False)

    assert np.array_equal(np.asarray(out), pixels[..., :3])


def test_shadow_darkens_the_background_below_the_product() -> None:
    box = Box(0.2, 0.1, 0.8, 0.8)
    plain = composite_product(_cutout(), (500, 500), box, background=(255, 255, 255), shadow=False)
    shaded = composite_product(_cutout(), (500, 500), box, background=(255, 255, 255), shadow=True)

    below = (250, 376)  # just under the product's bottom edge (~371px)
    assert sum(shaded.getpixel(below)) < sum(plain.getpixel(below))


def test_composite_accepts_an_image_background() -> None:
    backdrop = Image.new("RGB", (300, 300), (10, 120, 10))

    out = composite_product(_cutout(), (300, 300), Box(0.3, 0.3, 0.7, 0.7), background=backdrop, shadow=False)

    assert tuple(out.getpixel((2, 2))) == (10, 120, 10)


def test_rejects_a_background_image_of_the_wrong_size() -> None:
    with pytest.raises(ValueError):
        composite_product(_cutout(), (300, 300), Box(0, 0, 1, 1), background=Image.new("RGB", (10, 10)))


async def test_cut_out_product_uses_the_background_remover(png: bytes) -> None:
    class Remover:
        provider = "stability"

        def __init__(self) -> None:
            self.received: bytes | None = None

        async def remove_background(self, image: bytes) -> GeneratedImage:
            self.received = image
            buf = io.BytesIO()
            _cutout().save(buf, format="PNG")
            return GeneratedImage(buf.getvalue(), "image/png", "stability", "remove-background", 0.05, 0.2)

    remover = Remover()

    cutout, call = await cut_out_product(png, remover)

    assert remover.received == png
    assert cutout.mode == "RGBA"
    assert cutout.size == (100, 200)  # trimmed
    assert call.cost_usd == 0.05


async def test_cut_out_product_rejects_a_result_without_any_opaque_pixel(png: bytes) -> None:
    class Remover:
        provider = "stability"

        async def remove_background(self, image: bytes) -> GeneratedImage:
            buf = io.BytesIO()
            Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(buf, format="PNG")
            return GeneratedImage(buf.getvalue(), "image/png", "stability", "remove-background", 0.05, 0.2)

    with pytest.raises(ValueError, match="no product"):
        await cut_out_product(png, Remover())


def _shadowed_cutout() -> Image.Image:
    """Opaque subject, a soft drop-shadow ghost touching its left side and a faint stray island."""
    alpha = np.zeros((300, 400), dtype=np.uint8)
    alpha[50:250, 150:350] = 255  # the real product
    alpha[70:240, 60:150] = 80  # semi-transparent shadow smear, touching the product (~0.31)
    alpha[10:20, 10:20] = 200  # small detached island (dust / leftover background)
    rgba = np.zeros((300, 400, 4), dtype=np.uint8)
    rgba[..., :3] = (200, 30, 30)
    rgba[..., 3] = alpha
    return Image.fromarray(rgba, "RGBA")


def test_clean_cutout_alpha_drops_soft_shadow_ghosts_and_stray_islands() -> None:
    cleaned = np.asarray(clean_cutout_alpha(_shadowed_cutout()).getchannel("A"))

    assert cleaned[100:200, 70:140].max() == 0  # shadow smear gone
    assert cleaned[10:20, 10:20].max() == 0  # detached island gone
    assert cleaned[55:245, 155:345].min() == 255  # subject interior untouched
    assert Image.fromarray(cleaned).getbbox() == (150, 50, 350, 250)  # exactly the real subject
    assert 0 < cleaned[150, 150] < 255  # the real edge is softly feathered (inward only)


async def test_cut_out_product_cleans_the_alpha_before_trimming() -> None:
    class ShadowRemover:
        provider = "stability"

        async def remove_background(self, image: bytes) -> GeneratedImage:
            buf = io.BytesIO()
            _shadowed_cutout().save(buf, format="PNG")
            return GeneratedImage(buf.getvalue(), "image/png", "stability", "remove-background", 0.05, 1.0)

    cutout, _ = await cut_out_product(b"photo", ShadowRemover())

    assert cutout.size == (200, 200)


def _reference_labels(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Plain BFS labeling (raster order of each component's first cell), for comparison."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    sizes: list[int] = []
    height, width = mask.shape
    for y, x in zip(*np.nonzero(mask), strict=True):
        if labels[y, x]:
            continue
        labels[y, x] = len(sizes) + 1
        stack, size = [(y, x)], 0
        while stack:
            cy, cx = stack.pop()
            size += 1
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = len(sizes) + 1
                    stack.append((ny, nx))
        sizes.append(size)
    return labels, sizes


def _spiral(n: int) -> np.ndarray:
    mask = np.zeros((n, n), dtype=bool)
    top, left, bottom, right = 0, 0, n - 1, n - 1
    while top <= bottom and left <= right:
        mask[top, left : right + 1] = True
        mask[top : bottom + 1, right] = True
        mask[bottom, left : right + 1] = True
        mask[top + 2 : bottom + 1, left] = True
        top, left, bottom, right = top + 2, left + 2, bottom - 2, right - 2
        if top <= bottom:
            mask[top - 1, left - 1] = True
    return mask


@pytest.mark.parametrize("seed", range(5))
def test_component_labeling_matches_a_plain_flood_fill(seed: int) -> None:
    from lookpress.web_media.product_shot import _label

    rng = np.random.default_rng(seed)
    masks = [rng.random((64, 80)) < 0.55, _spiral(41), np.zeros((5, 5), dtype=bool)]

    for mask in masks:
        labels, sizes = _label(mask)
        expected_labels, expected_sizes = _reference_labels(mask)
        assert sizes == expected_sizes
        assert np.array_equal(labels, expected_labels)
