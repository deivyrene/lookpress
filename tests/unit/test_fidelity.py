import io

import numpy as np
import pytest
from PIL import Image

from lookpress.core.domain.layout import Box
from lookpress.web_media.fidelity import print_similarity


def _png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _print_pattern(seed: int, size: int = 120) -> Image.Image:
    """A blocky high-contrast 'print' (stands in for a printed graphic with text)."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 2, size=(12, 12), dtype=np.uint8) * 255
    return Image.fromarray(blocks, "L").resize((size, size), Image.NEAREST).convert("RGB")


def _flat_photo(pattern: Image.Image) -> Image.Image:
    """White tee on light grey: the print sits in the middle of the frame."""
    photo = Image.new("RGB", (400, 400), (235, 235, 235))
    photo.paste(Image.new("RGB", (260, 300), "white"), (70, 50))
    photo.paste(pattern, (140, 140))
    return photo


def _scene_with(pattern: Image.Image) -> Image.Image:
    """Same product moved, scaled down and placed on a dark textured scene (an AI lifestyle edit)."""
    rng = np.random.default_rng(99)
    noise = rng.integers(40, 90, size=(450, 600, 3), dtype=np.uint8)
    scene = Image.fromarray(noise, "RGB")
    product = _flat_photo(pattern).crop((70, 50, 330, 350)).resize((195, 225))
    scene.paste(product, (330, 160))
    return scene


def test_same_print_moved_into_a_scene_scores_high() -> None:
    pattern = _print_pattern(1)

    score = print_similarity(_png(_flat_photo(pattern)), _png(_scene_with(pattern)))

    assert score > 0.8


def test_a_different_print_scores_low() -> None:
    original = _png(_flat_photo(_print_pattern(1)))
    garbled = _png(_scene_with(_print_pattern(2)))

    assert print_similarity(original, garbled) < 0.6


def test_identical_images_score_one() -> None:
    data = _png(_flat_photo(_print_pattern(3)))

    assert print_similarity(data, data) == pytest.approx(1.0, abs=1e-3)


def test_custom_print_region_is_used() -> None:
    pattern = _print_pattern(4)
    photo = Image.new("RGB", (400, 400), "white")
    photo.paste(pattern, (10, 10))  # print in the top-left corner, outside the default region
    region = Box(0.0, 0.0, 0.35, 0.35)

    assert print_similarity(_png(photo), _png(_scene_with(pattern)), region=region) > 0.8


def test_flat_region_scores_zero_instead_of_dividing_by_zero() -> None:
    blank = _png(Image.new("RGB", (100, 100), "white"))

    assert print_similarity(blank, blank) == 0.0
