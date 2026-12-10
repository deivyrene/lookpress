import numpy as np
from PIL import Image

from lookpress.web_media.film_grain import add_film_grain


def _pixels(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB")).astype(float)


def _photo() -> Image.Image:
    image = Image.new("RGB", (300, 400), (235, 230, 225))
    image.paste(Image.new("RGB", (120, 80), (200, 30, 30)), (90, 120))  # the "print"
    image.paste(Image.new("RGB", (60, 10), (20, 20, 20)), (120, 150))  # thin dark "text"
    return image


def test_grain_changes_pixels_slightly_and_keeps_the_print() -> None:
    original = _pixels(_photo())
    grained = _pixels(add_film_grain(_photo()))

    delta = grained - original
    assert np.mean(np.any(delta != 0, axis=-1)) > 0.5  # most pixels get some grain
    assert np.mean(np.abs(delta)) < 4  # but only subtly
    assert abs(grained.mean() - original.mean()) < 1
    print_region = (slice(120, 200), slice(90, 210))
    assert (
        np.abs(grained[print_region].mean(axis=(0, 1)) - original[print_region].mean(axis=(0, 1))).max() < 2
    )


def test_grain_is_luminance_only_and_deterministic() -> None:
    first, second = add_film_grain(_photo()), add_film_grain(_photo())

    assert np.array_equal(_pixels(first), _pixels(second))
    delta = _pixels(first) - _pixels(_photo())
    unclipped = delta[30:100, 10:80]  # the light background, far from 0/255
    assert np.allclose(unclipped[..., 0], unclipped[..., 1]) and np.allclose(
        unclipped[..., 1], unclipped[..., 2]
    )


def test_grain_keeps_size_and_returns_rgb() -> None:
    out = add_film_grain(_photo().convert("RGBA"))

    assert out.size == (300, 400) and out.mode == "RGB"
