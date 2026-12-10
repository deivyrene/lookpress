import numpy as np
import pytest
from PIL import Image

from lookpress.web_media.region_edit import context_box, paste_region_edit


def test_context_box_is_a_square_around_the_region_inside_the_image() -> None:
    assert context_box((100, 100, 200, 300), (1000, 800), margin=50) == (0, 50, 300, 350)


def test_context_box_shifts_to_stay_inside_the_image() -> None:
    assert context_box((900, 700, 990, 790), (1000, 800), margin=40) == (830, 630, 1000, 800)


def test_paste_region_edit_changes_only_the_masked_region() -> None:
    base = Image.new("RGB", (400, 400), (200, 180, 160))
    # The model's answer for the 200 px crop, at half size: the same context, a new region.
    edited = Image.new("RGB", (100, 100), (200, 180, 160))
    edited.paste((20, 40, 60), (25, 50, 75, 90))

    out = np.asarray(
        paste_region_edit(base, edited, crop=(100, 100, 300, 300), region=(150, 200, 250, 280), feather=4)
    )

    assert out[240, 200].tolist() == pytest.approx([20, 40, 60], abs=2)  # inside the region
    assert out[150, 200].tolist() == [200, 180, 160]  # in the crop, outside the region
    assert out[20, 20].tolist() == [200, 180, 160]  # outside the crop


def test_paste_region_edit_matches_the_model_s_color_drift_to_the_base() -> None:
    base = Image.new("RGB", (200, 200), (120, 120, 120))
    drifted = Image.new("RGB", (200, 200), (140, 130, 120))  # the model warmed the whole crop
    drifted.paste((160, 150, 140), (80, 80, 120, 120))  # and drew something lighter in the region

    out = np.asarray(
        paste_region_edit(base, drifted, crop=(0, 0, 200, 200), region=(70, 70, 130, 130), feather=2)
    )

    assert out[100, 100].tolist() == pytest.approx([140, 140, 140], abs=2)  # drift removed
    assert out[72, 72].tolist() == pytest.approx([120, 120, 120], abs=3)  # no seam at the edge
