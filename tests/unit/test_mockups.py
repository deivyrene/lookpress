import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lookpress.printing.mockups import (
    PrintArea,
    build_template,
    fit_in_area,
    load_mockup_catalog,
    render_mockup,
    write_templates,
)


def _png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _red_design(width: int, height: int) -> bytes:
    return _png(Image.new("RGBA", (width, height), (230, 20, 20, 255)))


def _red_mask(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB")).astype(int)
    return (rgb[..., 0] > 120) & (rgb[..., 0] - rgb[..., 1] > 80) & (rgb[..., 0] - rgb[..., 2] > 80)


def _changed_mask(out: Image.Image, template: Image.Image) -> np.ndarray:
    diff = np.abs(np.asarray(out, dtype=int) - np.asarray(template, dtype=int))
    return diff.sum(axis=2) > 60


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


@pytest.fixture(scope="module")
def catalog():
    return load_mockup_catalog()


def test_catalog_has_tees_in_three_colors_and_a_mug(catalog):
    assert set(catalog.ids()) >= {"tshirt_white", "tshirt_black", "tshirt_red", "mug_white"}
    assert {m.id for m in catalog.by_kind("tshirt")} == {"tshirt_white", "tshirt_black", "tshirt_red"}
    assert [m.id for m in catalog.by_kind("mug")] == ["mug_white"]


def test_every_print_area_sits_on_the_product(catalog):
    for spec in catalog.all():
        template = build_template(spec)
        area = spec.print_area
        assert template.size == (spec.width, spec.height)
        assert area.x >= 0 and area.x + area.width <= spec.width
        assert area.y >= 0 and area.y + area.height <= spec.height
        # The corners of the print area are on the product colour, not the backdrop.
        backdrop = template.getpixel((2, 2))
        for corner in [(area.x, area.y), (area.right - 1, area.bottom - 1)]:
            assert template.getpixel(corner) != backdrop, (spec.id, corner)


def test_unknown_mockup_raises(catalog):
    with pytest.raises(KeyError):
        catalog.get("hoodie")


@pytest.mark.parametrize(
    ("design", "expected"),
    [
        ((200, 100), (10, 95, 300, 150)),  # wide: full width, centered vertically
        ((100, 200), (85, 20, 150, 300)),  # tall: full height, centered horizontally
        ((50, 50), (10, 20, 300, 300)),  # small designs are scaled up to the area
    ],
)
def test_fit_in_area_preserves_aspect_ratio_and_centers(design, expected):
    area = PrintArea(x=10, y=20, width=300, height=300)

    assert fit_in_area(design, area) == expected


@pytest.mark.parametrize("mockup_id", ["tshirt_white", "tshirt_black", "tshirt_red", "mug_white"])
def test_design_lands_inside_the_print_area_with_its_aspect_ratio(catalog, mockup_id):
    spec = catalog.get(mockup_id)
    area = spec.print_area

    green = _png(Image.new("RGBA", (400, 200), (20, 200, 40, 255)))

    out = render_mockup(green, mockup_id, catalog=catalog)

    assert out.size == (spec.width, spec.height)
    left, top, right, bottom = _bbox(_changed_mask(out, build_template(spec)))
    assert area.x <= left and right <= area.right
    assert area.y <= top and bottom <= area.bottom
    assert right - left == pytest.approx(area.width, abs=2)
    assert (right - left) / (bottom - top) == pytest.approx(2.0, rel=0.03)


def test_transparent_parts_of_the_design_leave_the_garment_untouched(catalog):
    spec = catalog.get("tshirt_white")
    design = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
    design.paste((230, 20, 20, 255), (100, 100, 200, 200))

    out = render_mockup(_png(design), "tshirt_white", catalog=catalog)

    template = build_template(spec)
    corner = (spec.print_area.x + 2, spec.print_area.y + 2)
    assert out.getpixel(corner) == template.getpixel(corner)


def test_design_stays_visible_on_a_black_tee(catalog):
    out = render_mockup(_red_design(200, 200), "tshirt_black", catalog=catalog)

    assert _red_mask(out).sum() > 0.5 * catalog.get("tshirt_black").print_area.width ** 2 * 0.5


def test_print_follows_the_fabric_shading(catalog):
    spec = catalog.get("mug_white")
    area = spec.print_area

    out = render_mockup(_png(Image.new("RGBA", (400, 200), "white")), "mug_white", catalog=catalog)

    mid_y = area.y + area.height // 2
    edge = sum(out.getpixel((area.x + 3, mid_y)))
    center = sum(out.getpixel((area.x + area.width // 2, mid_y)))
    assert edge < center


def test_written_templates_are_used_when_present(catalog, tmp_path: Path):
    write_templates(tmp_path, catalog=catalog)

    assert {p.name for p in tmp_path.glob("*.png")} == {f"{i}.png" for i in catalog.ids()}
    marker = Image.new("RGB", (catalog.get("mug_white").width, catalog.get("mug_white").height), (0, 255, 0))
    marker.save(tmp_path / "mug_white.png")

    out = render_mockup(_red_design(10, 10), "mug_white", catalog=catalog, templates_dir=tmp_path)

    assert out.getpixel((1, 1)) == (0, 255, 0)


def test_mockup_assets_ship_inside_the_package():
    import lookpress
    from lookpress.printing.mockups import DEFAULT_MOCKUPS_DIR

    package_dir = Path(lookpress.__file__).resolve().parent
    assert DEFAULT_MOCKUPS_DIR.is_relative_to(package_dir)
    assert (DEFAULT_MOCKUPS_DIR / "mockups.yaml").is_file()
