import io

import pytest
from PIL import Image

from lookpress.web_media.export import export_deliverable


def _decode(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def test_landscape_hero_is_cropped_to_ratio_and_capped_at_2400px() -> None:
    data = export_deliverable(Image.new("RGB", (3000, 3000), "white"), "16:9", max_long_side=2400)

    image = _decode(data)
    assert image.format == "WEBP"
    assert image.size == (2400, 1350)


def test_cover_is_4_by_5_and_never_upscaled() -> None:
    image = _decode(export_deliverable(Image.new("RGB", (1000, 900), "white"), "4:5"))

    assert image.size == (720, 900)


def test_focus_keeps_the_chosen_part_of_the_frame() -> None:
    source = Image.new("RGB", (400, 100), "white")
    source.paste((255, 0, 0), (300, 0, 400, 100))  # red band on the right

    left = _decode(export_deliverable(source, "1:1", focus=(0.0, 0.5))).convert("RGB")
    right = _decode(export_deliverable(source, "1:1", focus=(1.0, 0.5))).convert("RGB")

    assert left.getpixel((80, 50))[1] > 200  # white
    assert right.getpixel((80, 50))[1] < 60  # red


def test_bad_ratio_is_rejected() -> None:
    with pytest.raises(ValueError, match="aspect ratio"):
        export_deliverable(Image.new("RGB", (10, 10)), "wide")
