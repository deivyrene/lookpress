import numpy as np
import pytest
from PIL import Image, ImageDraw

from lookpress.web_media.print_composite import (
    BackPlane,
    axis_print_quad,
    back_print_layer,
    box_quad,
    centered_quad,
    composite_back_print,
    composite_print,
    extract_print,
    perspective_coefficients,
    refine_print_box,
    spine_through,
    warp_to_quad,
)

CREAM = (237, 232, 220)
INK = (48, 38, 28)


def _artwork(size: tuple[int, int] = (60, 40)) -> Image.Image:
    """An RGBA print: an ink frame and a diagonal bar on transparency (asymmetric on purpose)."""
    art = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(art)
    draw.rectangle((0, 0, size[0] - 1, size[1] - 1), outline=(*INK, 255), width=3)
    draw.line((5, 5, size[0] - 10, size[1] - 5), fill=(200, 60, 40, 255), width=4)
    draw.rectangle((8, size[1] - 14, 20, size[1] - 6), fill=(*INK, 255))
    return art


def _apply(coeffs: tuple[float, ...], x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f, g, h = coeffs
    w = g * x + h * y + 1
    return (a * x + b * y + c) / w, (d * x + e * y + f) / w


def test_box_quad_orders_corners_clockwise_from_top_left() -> None:
    assert box_quad((10, 20, 110, 70)) == ((10, 20), (110, 20), (110, 70), (10, 70))


def test_centered_quad_keeps_the_artwork_ratio_around_the_center() -> None:
    quad = centered_quad((200, 300), center=(500, 400), width=120)

    assert [c for corner in quad for c in corner] == pytest.approx([440, 310, 560, 310, 560, 490, 440, 490])


def test_centered_quad_rotates_about_the_center() -> None:
    (tl, tr, br, bl) = centered_quad((100, 100), center=(0, 0), width=100, angle=90)

    # 90 degrees clockwise on screen (y grows downwards): the top-left corner moves to the top-right.
    assert tl == pytest.approx((50, -50))
    assert tr == pytest.approx((50, 50))
    assert br == pytest.approx((-50, 50))
    assert bl == pytest.approx((-50, -50))


def test_centered_quad_rejects_a_non_positive_width() -> None:
    with pytest.raises(ValueError, match="width"):
        centered_quad((100, 100), center=(0, 0), width=0)


def _flat(quad) -> list[float]:
    return [c for corner in quad for c in corner]


def test_axis_print_quad_sits_on_the_spine_in_real_scale() -> None:
    # A 52 cm wide tee drawn 520 px wide: 10 px per cm.
    quad = axis_print_quad((200, 300), collar=(500, 100), waist=(500, 900), garment_width=520)

    # 29 cm wide at the art's ratio, its top 8 cm below the collar, centered on x = 500.
    assert _flat(quad) == pytest.approx([355, 180, 645, 180, 645, 615, 355, 615])


def test_axis_print_quad_follows_a_leaning_spine() -> None:
    collar, waist = np.array([0.0, 0.0]), np.array([100.0, 100.0])
    tl, tr, br, bl = (np.array(p) for p in axis_print_quad((100, 100), collar, waist, garment_width=520))
    axis = (waist - collar) / np.linalg.norm(waist - collar)

    center = (tl + tr + br + bl) / 4
    rel = center - collar
    assert axis[0] * rel[1] - axis[1] * rel[0] == pytest.approx(0, abs=1e-9)  # the center is on the axis
    assert np.dot(tr - tl, axis) == pytest.approx(0, abs=1e-9)  # the top edge is square to it
    assert np.dot((tl + tr) / 2 - collar, axis) == pytest.approx(80)  # 8 cm down the axis


def test_axis_print_quad_offsets_a_chest_print_across_the_axis() -> None:
    quad = axis_print_quad(
        (200, 100),
        collar=(500, 100),
        waist=(500, 900),
        garment_width=520,
        width_cm=10,
        drop_cm=9,
        offset_cm=8,
    )

    assert _flat(quad) == pytest.approx([530, 190, 630, 190, 630, 240, 530, 240])


def test_axis_print_quad_needs_two_distinct_points() -> None:
    with pytest.raises(ValueError, match="collar"):
        axis_print_quad((100, 100), collar=(10, 10), waist=(10, 10), garment_width=520)


def _square_back(**spine) -> BackPlane:
    """A 520 px wide back (10 px per cm on a 52 cm tee) seen straight on, spine on x = 500."""
    return BackPlane(
        shoulder_left=(240, 200),
        shoulder_right=(760, 200),
        waist_left=(240, 700),
        waist_right=(760, 700),
        collar=spine.get("collar", (500, 100)),
        waist=spine.get("waist", (500, 700)),
    )


def _ink_box(layer: Image.Image) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(np.asarray(layer.getchannel("A")) > 128)
    return xs.min(), ys.min(), xs.max(), ys.max()


def test_back_print_on_a_square_back_matches_the_axis_placement() -> None:
    art = Image.new("RGBA", (200, 300), (*INK, 255))

    placed = back_print_layer(art, _square_back(), (1000, 900), bend_cm=None)

    assert placed.twist == pytest.approx(0, abs=1e-6)
    assert _flat(placed.outline) == pytest.approx(
        _flat(axis_print_quad(art.size, (500, 100), (500, 700), 520))
    )
    assert _ink_box(placed.layer) == pytest.approx((355, 180, 644, 614), abs=1)


def test_back_print_compresses_towards_the_side_a_twisted_back_turns_away() -> None:
    # The spine sits 6.5 cm right of the silhouette's center: the back turns about 14.5 degrees.
    art = Image.new("RGBA", (200, 300), (*INK, 255))
    back = _square_back(collar=(565, 100), waist=(565, 700))

    placed = back_print_layer(art, back, (1000, 900), bend_cm=None)

    assert placed.twist == pytest.approx(np.degrees(np.arcsin(6.5 / 26)))
    left, _, right, _ = _ink_box(placed.layer)
    assert (left + right) / 2 == pytest.approx(565, abs=1)  # still centered on the spine
    assert right - left == pytest.approx(290 * np.cos(np.radians(placed.twist)), abs=2)


def test_back_print_bend_narrows_the_far_half_more_than_the_near_half() -> None:
    art = Image.new("RGBA", (200, 300), (*INK, 255))
    back = _square_back(collar=(565, 100), waist=(565, 700))

    left, _, right, _ = _ink_box(back_print_layer(art, back, (1000, 900), bend_cm=40).layer)

    assert right - 565 < 565 - left


def test_back_print_follows_the_perspective_of_the_back() -> None:
    # The back recedes upwards: its shoulder line is narrower than its waist line.
    art = Image.new("RGBA", (200, 300), (*INK, 255))
    back = BackPlane((290, 200), (710, 200), (240, 700), (760, 700), collar=(500, 100), waist=(500, 700))

    tl, tr, br, bl = back_print_layer(art, back, (1000, 900), bend_cm=None, perspective=True).outline

    assert tr[0] - tl[0] < br[0] - bl[0]
    assert tl[1] == pytest.approx(tr[1])  # the top edge stays parallel to the shoulder line


def test_back_print_follows_the_spine_not_a_shoulder_line_tilted_by_a_raised_arm() -> None:
    # The right armpit rides up with a raised arm; the tee still hangs straight from the spine.
    art = Image.new("RGBA", (200, 300), (*INK, 255))
    back = BackPlane((240, 200), (760, 148), (240, 700), (760, 700), collar=(500, 100), waist=(500, 700))

    tl, tr, br, bl = back_print_layer(art, back, (1000, 900), bend_cm=None).outline

    assert tl[1] == pytest.approx(tr[1])  # square to the vertical spine
    assert tl[0] == pytest.approx(bl[0]) and tr[0] == pytest.approx(br[0])  # no shear
    assert (tl[0] + tr[0]) / 2 == pytest.approx(500)


def test_back_print_turns_with_a_leaning_spine_and_stays_on_it() -> None:
    art = Image.new("RGBA", (200, 300), (*INK, 255))
    back = _square_back(collar=(470, 100), waist=(530, 700))  # the spine leans right going down

    tl, tr, br, bl = (np.array(p) for p in back_print_layer(art, back, (1000, 900), bend_cm=None).outline)

    spine = np.array([60.0, 600.0]) / np.hypot(60, 600)
    assert np.dot(tr - tl, spine) == pytest.approx(0, abs=1e-6)  # top edge square to the spine
    assert np.dot(br - tr, tr - tl) == pytest.approx(0, abs=1e-6)  # a rectangle: no shear
    center = (tl + tr + br + bl) / 4
    rel = center - np.array([470.0, 100.0])
    assert spine[0] * rel[1] - spine[1] * rel[0] == pytest.approx(0, abs=1e-6)  # on the spine


def test_spine_through_fits_the_landmarks_and_reads_it_at_two_heights() -> None:
    collar, waist = spine_through([(481, 775), (484, 988), (489, 1805)], top=775, bottom=1805)

    assert collar[1] == 775 and waist[1] == 1805
    assert collar[0] == pytest.approx(481.2, abs=0.5)
    assert waist[0] == pytest.approx(489.0, abs=0.5)


def test_spine_through_needs_two_heights() -> None:
    with pytest.raises(ValueError, match="two landmarks"):
        spine_through([(10, 20)], top=0, bottom=100)


def test_back_print_needs_the_waist_below_the_collar() -> None:
    with pytest.raises(ValueError, match="below the collar"):
        back_print_layer(Image.new("RGBA", (10, 10)), _square_back(waist=(500, 50)), (1000, 900))


def test_back_print_filters_the_artwork_when_it_shrinks_it() -> None:
    art = Image.new("RGBA", (580, 580), (0, 0, 0, 0))
    for x in range(10, 580, 20):  # 2 px lines, 20 px apart: 1 px and 5 px apart at a quarter size
        ImageDraw.Draw(art).line((x, 0, x, 579), fill=(*INK, 255), width=2)
    back = _square_back()

    layer = back_print_layer(art, back, (1000, 900), width_cm=7.25, bend_cm=None).layer  # 72.5 px wide

    row = np.asarray(layer.getchannel("A"))[220, 470:530].astype(float)
    # Filtered, the lines blend into an even 10 % tint; point-sampled they alias into
    # full-strength stripes and gaps.
    assert row.max() < 100
    assert row.mean() == pytest.approx(25.5, abs=8)


def test_composite_back_print_inks_the_garment_on_the_spine() -> None:
    base = Image.new("RGB", (1000, 900), CREAM)

    out = np.asarray(composite_back_print(base, Image.new("RGBA", (200, 300), (*INK, 255)), _square_back()))

    assert out[400, 500].tolist() == list(INK)
    assert out[400, 300].tolist() == list(CREAM)


def test_displacement_moves_ink_along_the_fabric_folds_only_where_they_are() -> None:
    base = np.full((300, 300, 3), CREAM, dtype=float)
    base[:, 150:] *= 0.8  # a fold: the right half is in shadow
    art = Image.new("RGBA", (60, 60), (0, 0, 0, 0))
    ImageDraw.Draw(art).line((30, 0, 30, 59), fill=(*INK, 255), width=3)
    image = Image.fromarray(base.astype(np.uint8))
    quad = box_quad((120, 120, 180, 180))

    flat = np.asarray(composite_print(image, art, quad, underlay=False, shading=False))
    moved = np.asarray(composite_print(image, art, quad, underlay=False, shading=False, displace=3))

    assert not np.array_equal(flat[120:180, 120:180], moved[120:180, 120:180])
    assert np.array_equal(flat[:, :100], moved[:, :100])


def test_perspective_coefficients_map_output_corners_back_to_source_corners() -> None:
    src = box_quad((0, 0, 60, 40))
    dst = ((100, 50), (220, 70), (210, 160), (90, 140))

    coeffs = perspective_coefficients(src, dst)

    for (sx, sy), (dx, dy) in zip(src, dst, strict=True):
        assert _apply(coeffs, dx, dy) == pytest.approx((sx, sy), abs=1e-6)


def test_perspective_coefficients_reject_degenerate_quads() -> None:
    with pytest.raises(ValueError, match="degenerate"):
        perspective_coefficients(box_quad((0, 0, 60, 40)), ((0, 0), (0, 0), (0, 0), (0, 0)))


def test_warp_to_axis_aligned_quad_is_a_resize_into_place() -> None:
    art = _artwork()

    warped = warp_to_quad(art, box_quad((40, 30, 160, 110)), (200, 150))

    assert warped.size == (200, 150)
    assert warped.mode == "RGBA"
    alpha = np.asarray(warped.getchannel("A"))
    ys, xs = np.nonzero(alpha > 128)
    assert (xs.min(), ys.min(), xs.max(), ys.max()) == pytest.approx((40, 30, 159, 109), abs=1)
    assert alpha[5, 5] == 0  # outside the quad stays transparent


def test_extract_print_keys_out_the_fabric_and_trims_to_the_design() -> None:
    photo = Image.new("RGB", (200, 240), CREAM)
    photo.paste(_artwork().convert("RGB"), (70, 90), _artwork())

    art = extract_print(photo, (40, 60, 170, 180))

    assert art.size == pytest.approx((60, 40), abs=1)
    alpha = np.asarray(art.getchannel("A"))
    assert alpha[0, 0] == 255  # ink frame kept
    assert alpha[art.height // 2, art.width // 4] == 0  # fabric inside the frame keyed out


def test_extract_print_uses_an_explicit_fabric_color() -> None:
    photo = Image.new("RGB", (100, 100), (20, 20, 20))
    ImageDraw.Draw(photo).rectangle((30, 30, 69, 69), fill=(250, 250, 250))

    art = extract_print(photo, (0, 0, 100, 100), fabric="#141414")

    assert art.size == (40, 40)


def test_extract_print_fails_when_the_region_has_no_print() -> None:
    with pytest.raises(ValueError, match="no print"):
        extract_print(Image.new("RGB", (50, 50), CREAM), (0, 0, 50, 50))


def _lit_fabric(size: tuple[int, int], left: int = 255, right: int = 190) -> Image.Image:
    """Cream fabric under a strong left-to-right light falloff, like the shop's mockups."""
    w, h = size
    ramp = np.linspace(left, right, w)[None, :, None] / 250
    return Image.fromarray((np.ones((h, w, 3)) * np.asarray(CREAM) * ramp).clip(0, 255).astype(np.uint8))


def test_extract_print_follows_a_lighting_gradient_in_the_fabric() -> None:
    photo = _lit_fabric((300, 240))
    photo.paste(_artwork().convert("RGB"), (120, 100), _artwork())

    art = extract_print(photo, (20, 40, 290, 220))

    assert art.size == pytest.approx((60, 40), abs=1)  # the darker fabric on the right is not "print"


def test_extract_print_keeps_large_light_areas_enclosed_by_the_design() -> None:
    photo = Image.new("RGB", (200, 200), CREAM)
    draw = ImageDraw.Draw(photo)
    draw.ellipse((40, 40, 160, 160), fill=(247, 242, 232), outline=INK, width=4)  # a white body, near cream
    draw.ellipse((90, 172, 104, 186), outline=INK, width=3)  # a small "o" below it

    art = np.asarray(extract_print(photo, (20, 20, 180, 195)).getchannel("A"))

    assert art[80, 80] == 255  # the light body inside the outline is printed ink, keep it
    assert art[139, 57] == 0  # the counter of the small "o" stays fabric


def _garment_with_wrong_print(box: tuple[int, int, int, int]) -> Image.Image:
    """Cream fabric with a vertical fold shadow and a smudged dark blob where the model misdrew text."""
    base = Image.new("RGB", (240, 200), CREAM)
    shade = np.ones((200, 240, 1)) * np.linspace(1.0, 0.8, 240)[None, :, None]
    base = Image.fromarray((np.asarray(base) * shade).astype(np.uint8))
    ImageDraw.Draw(base).rectangle(box, fill=(90, 80, 70))
    return base


def test_composite_print_covers_the_models_print_and_keeps_the_fabric_shading() -> None:
    box = (60, 50, 180, 130)
    base = _garment_with_wrong_print(box)

    out = composite_print(base, _artwork(), box_quad(box))

    assert out.size == base.size
    assert out.mode == "RGB"
    pixels = np.asarray(out).astype(int)
    # The misdrawn blob inside the frame is replaced by fabric (cream-ish, not the blob's grey).
    inside = pixels[90, 150]
    assert inside[0] > 170
    # Shading carries over: the right side of the underlay is darker than the left.
    assert pixels[90, 170].sum() < pixels[90, 75].sum()
    # The real print's ink is there.
    assert tuple(pixels[51, 120]) == pytest.approx(INK, abs=25)
    # Pixels far from the print are untouched.
    assert (pixels[10, 10] == np.asarray(base)[10, 10]).all()


def test_composite_print_without_underlay_lets_the_base_show_through_the_gaps() -> None:
    box = (60, 50, 180, 130)
    base = _garment_with_wrong_print(box)

    out = composite_print(base, _artwork(), box_quad(box), underlay=False, shading=False)

    assert tuple(np.asarray(out)[90, 150]) == (90, 80, 70)


def test_refine_print_box_snaps_a_rough_box_onto_the_print() -> None:
    art = _artwork((80, 52))
    base = Image.new("RGB", (300, 260), CREAM)
    true_box = (113, 97, 193, 149)
    base.paste(art.convert("RGB"), true_box[:2], art)

    refined = refine_print_box(base, art, (105, 104, 191, 160), search=0.15)

    assert refined == pytest.approx(true_box, abs=3)


def test_composite_print_cover_hides_a_model_print_larger_than_the_artwork() -> None:
    box = (60, 50, 180, 130)
    base = _garment_with_wrong_print((40, 20, 200, 170))

    plain = np.asarray(composite_print(base, _artwork(), box_quad(box)))
    covered = np.asarray(composite_print(base, _artwork(), box_quad(box), cover=(36, 16, 204, 174)))

    assert plain[25, 120][0] < 120  # the model's taller print still shows above the artwork
    assert covered[25, 120][0] > 170  # cover paints fabric over it


def test_composite_print_keeps_an_arm_that_crosses_into_the_print_in_front_of_it() -> None:
    box = (60, 50, 180, 130)
    base = _garment_with_wrong_print((80, 70, 160, 110))
    skin = (120, 80, 60)
    ImageDraw.Draw(base).rectangle((40, 118, 230, 199), fill=skin)  # a forearm across the bottom

    out = np.asarray(composite_print(base, _artwork(), box_quad(box), keep_occluders=True))

    assert tuple(out[125, 120]) == skin  # the arm inside the print area stays, in front of the print
    assert tuple(out[127, 100]) == skin  # even where the artwork's frame would be
    assert out[90, 120][0] > 170  # the model's misdrawn print above the arm is still replaced
