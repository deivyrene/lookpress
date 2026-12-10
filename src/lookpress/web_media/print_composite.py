"""Paste the real print artwork over an AI-generated garment.

Image models redraw every pixel, and small text is where they fail: letters get retyped,
misspelled or melted (spikes/FINDINGS.md). For designs with small text the marketing presets
therefore let the model place the garment, the person and the light, and this module puts the
real print back on top, locally and deterministically:

1. `extract_print` cuts the design out of a real product photo by keying out the fabric.
2. `back_print_layer` places a back print on a back that turns or leans: it maps the print onto
   the back's plane (its four corners), turns it with the torso and wraps it lightly around the
   spine. `axis_print_quad` places the artwork on the body's axis in real scale: from the midpoints of
   the collar and the waistband it puts a back print on the spine (or a chest print beside it),
   at the size and drop a real print has. `centered_quad` places it by a center and a width;
   `refine_print_box` instead snaps a rough box onto where the model drew its version of the print.
3. `composite_print` warps the artwork into a quad on the generated image, repaints the model's
   ink around it with the surrounding fabric (so misdrawn letters do not show through the gaps
   of the design) and carries the fabric's folds and shadows over the print, so it reads as
   printed rather than stuck on.

When the model's version differs a lot from the real print (another layout, other icons), the
cleanest result comes from first asking the model to remove its prints
(`marketing_presets.BLANK_GARMENTS_INSTRUCTION`) and compositing onto the plain garment.

Coordinates are pixels of the image they refer to. A quad lists its corners clockwise from the
top-left: top-left, top-right, bottom-right, bottom-left.
"""

from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageColor, ImageDraw, ImageFilter

Point = tuple[float, float]
Quad = tuple[Point, Point, Point, Point]
PixelBox = tuple[int, int, int, int]  # left, top, right (exclusive), bottom (exclusive)

DEFAULT_KEY_TOLERANCE = 28.0  # RGB distance below which a pixel counts as bare fabric
DEFAULT_KEY_SOFTNESS = 24.0  # distance over which alpha ramps from 0 to 1 (anti-aliased edges)
DEFAULT_MIN_HOLE = 0.005  # enclosed light areas above this share of the region are print, not fabric
_HOLE_MIN_DISTANCE = 8.0  # enclosed pixels closer than this to the fabric are fabric, not light ink
_MIN_ALPHA = 32  # pixels fainter than this do not count as print when trimming
_SHADING_RANGE = (0.45, 1.15)  # clamp of the fold/shadow multiplier
_FABRIC_TOLERANCE = 30.0  # RGB distance that groups fabric pixels when finding the fabric color
_FABRIC_SATURATION_TOLERANCE = 0.1  # saturation gap within which a scene pixel can be the fabric
_FABRIC_LIGHT_RANGE = (0.8, 1.25)  # brightness of fabric relative to the local light around it
_LOCAL_LIGHT_RADIUS = 0.03  # of the print diagonal: wider than the model's thickest strokes
_DARK_FABRIC_LUM = 100.0  # fabric darker than this carries light ink
_PRINT_CHROMA_TOLERANCE = 0.02  # chromaticity gap from which a product-photo pixel starts to be ink
_PRINT_LIGHT_RANGE = (0.85, 1.12)  # brightness band of fabric in a flattened product photo
_OCCLUDER_TOLERANCE = 60.0  # pixels this far from the local fabric may be an arm or object in front
_REFINE_COARSE_WIDTH = 96  # template width (px) of the coarse search level
_REFINE_FINE_WIDTH = 320  # template width (px) of the fine search level
DEFAULT_GARMENT_WIDTH_CM = 52.0  # flat width of an adult M tee: the scale of a photo, in cm
DEFAULT_PRINT_WIDTH_CM = 29.0  # an adult back print is 28 to 30 cm wide
DEFAULT_PRINT_DROP_CM = 8.0  # its top sits 7 to 9 cm below the collar
DEFAULT_BEND_CM = 40.0  # radius the print wraps around: a back is flatter than the torso's half width
_MAX_TWIST = 0.95  # sine of the largest torso twist the cylinder model accepts
_FOLD_SLOPE = 0.2  # relative brightness change across a fold that gives the full displacement


def box_quad(box: PixelBox) -> Quad:
    left, top, right, bottom = box
    return ((left, top), (right, top), (right, bottom), (left, bottom))


def centered_quad(artwork_size: tuple[int, int], center: Point, width: float, *, angle: float = 0.0) -> Quad:
    """The quad of an artwork `width` pixels wide centered on `center`, at the artwork's ratio.

    `angle` turns it clockwise on screen, in degrees, about the center: to follow a spine that
    leans in the photo. Placing a print by its center keeps it on the body's axis; drawing a box
    by hand tends to drift off it and to stretch the artwork.
    """
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}")
    art_width, art_height = artwork_size
    half_w, half_h = width / 2, width * art_height / art_width / 2
    cos, sin = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    cx, cy = center
    corners = ((-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h))
    return tuple(  # type: ignore[return-value]
        (float(cx + x * cos - y * sin), float(cy + x * sin + y * cos)) for x, y in corners
    )


def axis_print_quad(
    artwork_size: tuple[int, int],
    collar: Point,
    waist: Point,
    garment_width: float,
    *,
    width_cm: float = DEFAULT_PRINT_WIDTH_CM,
    drop_cm: float = DEFAULT_PRINT_DROP_CM,
    offset_cm: float = 0.0,
    garment_width_cm: float = DEFAULT_GARMENT_WIDTH_CM,
) -> Quad:
    """The quad of a print placed on the body's axis, in real scale.

    The axis runs from `collar` (the midpoint of the collar, where the neckline meets the back or
    the chest) to `waist` (the midpoint of the waistband or hem): on a back, that is the spine.
    `garment_width` is the garment's width in pixels near the hem and sets the scale, taking the
    tee to be `garment_width_cm` wide. The print is `width_cm` wide at the artwork's ratio, its
    top `drop_cm` below the collar along the axis, its center `offset_cm` across the axis
    (positive towards the right of the image: a left-chest print on a person facing the camera),
    and it turns with the axis. Centering on the silhouette instead drifts off the spine as soon
    as the body turns or leans.
    """
    (cx, cy), (wx, wy) = collar, waist
    length = float(np.hypot(wx - cx, wy - cy))
    if length == 0:
        raise ValueError("collar and waist must be two different points")
    ux, uy = (wx - cx) / length, (wy - cy) / length  # down the axis
    px, py = uy, -ux  # across it, towards the image's right when the axis points down
    per_cm = garment_width / garment_width_cm
    width = width_cm * per_cm
    along = drop_cm * per_cm + width * artwork_size[1] / artwork_size[0] / 2
    across = offset_cm * per_cm
    center = (cx + ux * along + px * across, cy + uy * along + py * across)
    return centered_quad(artwork_size, center, width, angle=float(np.degrees(np.arctan2(-ux, uy))))


def spine_through(landmarks: list[Point], *, top: float, bottom: float) -> tuple[Point, Point]:
    """The spine fitted through visible landmarks, read at the heights `top` and `bottom`.

    Landmarks are points on the back's center line: the neck tag, the collar's midpoint, the
    center-back belt loop, the hem's midpoint. A least-squares line x = a + b y through them is
    steadier than any single one, and returns the collar and waist points `BackPlane` needs.
    """
    ys = np.array([y for _, y in landmarks], dtype=float)
    xs = np.array([x for x, _ in landmarks], dtype=float)
    if len(landmarks) < 2 or np.ptp(ys) == 0:
        raise ValueError("the spine needs two landmarks at different heights")
    slope, intercept = np.polyfit(ys, xs, 1)
    return (float(intercept + slope * top), float(top)), (float(intercept + slope * bottom), float(bottom))


class BackPlane(NamedTuple):
    """The back of a garment in a photo, in pixels.

    The four corners are the garment's side edges at shoulder-blade height and at waist height
    (left and right as seen in the image). `collar` and `waist` are the midpoints of the collar
    and the waistband: the spine runs between them.
    """

    shoulder_left: Point
    shoulder_right: Point
    waist_left: Point
    waist_right: Point
    collar: Point
    waist: Point


class BackPrint(NamedTuple):
    layer: Image.Image  # RGBA, the size of the canvas, transparent outside the print
    outline: Quad  # where the artwork's corners land
    twist: float  # estimated torso turn, degrees; positive when the spine sits right of center


def back_print_layer(
    artwork: Image.Image,
    back: BackPlane,
    canvas_size: tuple[int, int],
    *,
    width_cm: float = DEFAULT_PRINT_WIDTH_CM,
    drop_cm: float = DEFAULT_PRINT_DROP_CM,
    garment_width_cm: float = DEFAULT_GARMENT_WIDTH_CM,
    bend_cm: float | None = DEFAULT_BEND_CM,
    perspective: bool = False,
) -> BackPrint:
    """`artwork` printed on `back`, following the spine, the torso's turn and the back's curve.

    The print hangs from the spine like the tee does: its vertical runs along the spine (from
    `collar` to `waist`) and its top edge is square to it, so it neither shears nor tilts with a
    shoulder line that a raised arm lifts. It is centered on the spine at its middle height,
    `width_cm` wide at the artwork's ratio, its top `drop_cm` below the collar. The scale and the
    turn come from the waist line, which arms do not distort: the waist corners are the garment's
    sides, read as `garment_width_cm`. A torso's silhouette keeps its width when it turns, but the
    spine moves off its center; that offset gives the turn, which foreshortens the print towards
    the side that turns away. With `bend_cm` the print also wraps around a cylinder of that radius
    centered on the spine.

    With `perspective`, a homography maps the back's four corners instead: the print then takes
    the convergence of the sides and keeps its top edge parallel to the line through the upper
    corners. It amplifies small errors in the corners wherever the print lies outside them (above
    the armpits, as usual), so use it only when the corners bracket the print.
    """
    if back.waist[1] <= back.collar[1]:
        raise ValueError("the waist must be below the collar")
    premultiplied = artwork.convert("RGBA").convert("RGBa")
    art_w, art_h = premultiplied.size
    half = garment_width_cm / 2
    if perspective:
        top_width = _distance(back.shoulder_left, back.shoulder_right)
        bottom_width = _distance(back.waist_left, back.waist_right)
        per_cm = (top_width + bottom_width) / 2 / garment_width_cm
        upper = _midpoint(back.shoulder_left, back.shoulder_right)
        height_cm = _distance(upper, _midpoint(back.waist_left, back.waist_right)) / per_cm
        plane = ((-half, 0.0), (half, 0.0), (half, height_cm), (-half, height_cm))
        corners = (back.shoulder_left, back.shoulder_right, back.waist_right, back.waist_left)
        to_image = _homography(plane, corners)
    else:
        to_image = _spine_frame(back, garment_width_cm)
    to_plane = np.linalg.inv(to_image)

    collar = _project(to_plane, *back.collar)
    waist = _project(to_plane, *back.waist)
    if waist[1] <= collar[1]:
        raise ValueError("the waist must be below the collar")
    # The print keeps the back's horizontals (its top edge parallel to the shoulder-blade line)
    # and sits on the spine at its middle: a leaning spine moves it, it does not rotate it.
    height = width_cm * art_h / art_w
    top = collar[1] + drop_cm
    bottom = top + height
    middle_v = (top + bottom) / 2
    spine_u = collar[0] + (waist[0] - collar[0]) * (middle_v - collar[1]) / (waist[1] - collar[1])
    sin_twist = float(np.clip(spine_u / half, -_MAX_TWIST, _MAX_TWIST))
    twist = float(np.arcsin(sin_twist))

    def wrap(t: np.ndarray) -> np.ndarray:  # arc length from the spine -> offset in the plane
        if bend_cm is None:
            return t * np.cos(twist)
        return bend_cm * (np.sin(twist + t / bend_cm) - sin_twist)

    def unwrap(d: np.ndarray) -> np.ndarray:
        if bend_cm is None:
            return d / np.cos(twist)
        return bend_cm * (np.arcsin(np.clip(sin_twist + d / bend_cm, -1.0, 1.0)) - twist)

    def to_photo(t: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _project_many(to_image, spine_u + wrap(t), v)

    left, right = -width_cm / 2, width_cm / 2
    edge = np.linspace(0, 1, 33)
    xs, ys = to_photo(
        np.concatenate(
            [left + edge * width_cm, np.full(33, right), right - edge * width_cm, np.full(33, left)]
        ),
        np.concatenate([np.full(33, top), top + edge * height, np.full(33, bottom), bottom - edge * height]),
    )
    x0, y0 = max(0, int(np.floor(xs.min())) - 2), max(0, int(np.floor(ys.min())) - 2)
    x1, y1 = min(canvas_size[0], int(np.ceil(xs.max())) + 2), min(canvas_size[1], int(np.ceil(ys.max())) + 2)

    # Shrink the artwork to about the size it lands at before sampling it, so thin strokes blend
    # into the fabric instead of aliasing into broken letters.
    landed = max(_distance((xs[0], ys[0]), (xs[32], ys[32])), 1.0)
    if landed < art_w:
        premultiplied = premultiplied.resize(
            (max(1, round(landed)), max(1, round(landed * art_h / art_w))), Image.Resampling.LANCZOS
        )
    art = np.asarray(premultiplied).astype(np.float32)
    sample_h, sample_w = art.shape[:2]
    layer = np.zeros((canvas_size[1], canvas_size[0], 4), dtype=np.float32)
    if x1 > x0 and y1 > y0:
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(float) + 0.5  # pixel centers
        pu, pv = _project_many(to_plane, gx.ravel(), gy.ravel())
        t_cm = unwrap(pu - spine_u)
        ax = (t_cm - left) / width_cm * sample_w - 0.5
        ay = (pv - top) / height * sample_h - 0.5
        layer[y0:y1, x0:x1] = _bilinear(art, ax, ay).reshape(y1 - y0, x1 - x0, 4)
    image = Image.fromarray(np.clip(np.rint(layer), 0, 255).astype(np.uint8), "RGBa").convert("RGBA")
    ox, oy = to_photo(np.array([left, right, right, left]), np.array([top, top, bottom, bottom]))
    outline = tuple((float(x), float(y)) for x, y in zip(ox, oy, strict=True))
    return BackPrint(image, outline, float(np.degrees(twist)))  # type: ignore[arg-type]


def composite_back_print(
    base: Image.Image,
    artwork: Image.Image,
    back: BackPlane,
    *,
    width_cm: float = DEFAULT_PRINT_WIDTH_CM,
    drop_cm: float = DEFAULT_PRINT_DROP_CM,
    garment_width_cm: float = DEFAULT_GARMENT_WIDTH_CM,
    bend_cm: float | None = DEFAULT_BEND_CM,
    perspective: bool = False,
    **options,
) -> Image.Image:
    """`base` with `artwork` printed on `back` (see `back_print_layer`); `options` as in
    `composite_print`: underlay, shading, fabric folds and displacement."""
    placed = back_print_layer(
        artwork,
        back,
        base.size,
        width_cm=width_cm,
        drop_cm=drop_cm,
        garment_width_cm=garment_width_cm,
        bend_cm=bend_cm,
    )
    return composite_print(base, artwork, placed.outline, layer=placed.layer, **options)


def perspective_coefficients(src: Quad, dst: Quad) -> tuple[float, ...]:
    """The 8 coefficients PIL's `Image.transform(PERSPECTIVE)` needs to map `src` onto `dst`.

    PIL samples backwards: for every output pixel (x, y) it reads the input at
    ((a x + b y + c) / (g x + h y + 1), (d x + e y + f) / (g x + h y + 1)),
    so the system solved here maps `dst` corners to `src` corners.
    """
    rows, rhs = [], []
    for (sx, sy), (dx, dy) in zip(src, dst, strict=True):
        rows.append([dx, dy, 1, 0, 0, 0, -dx * sx, -dy * sx])
        rows.append([0, 0, 0, dx, dy, 1, -dx * sy, -dy * sy])
        rhs.extend([sx, sy])
    matrix = np.asarray(rows, dtype=float)
    if np.linalg.matrix_rank(matrix) < 8:
        raise ValueError(f"degenerate quad: {dst}")
    return tuple(float(v) for v in np.linalg.solve(matrix, np.asarray(rhs, dtype=float)))


def warp_to_quad(artwork: Image.Image, quad: Quad, canvas_size: tuple[int, int]) -> Image.Image:
    """`artwork` warped into `quad` on a transparent canvas of `canvas_size`."""
    coeffs = perspective_coefficients(box_quad((0, 0, artwork.width, artwork.height)), quad)
    # Premultiplied alpha, so bicubic sampling does not bleed the color of transparent pixels.
    premultiplied = artwork.convert("RGBA").convert("RGBa")
    warped = premultiplied.transform(
        canvas_size, Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BICUBIC
    )
    return warped.convert("RGBA")


def extract_print(
    photo: Image.Image,
    region: PixelBox,
    *,
    fabric: str | None = None,
    tolerance: float = DEFAULT_KEY_TOLERANCE,
    softness: float = DEFAULT_KEY_SOFTNESS,
    min_hole: float = DEFAULT_MIN_HOLE,
) -> Image.Image:
    """Cut the print out of `region` of a product photo as RGBA, trimmed to the design.

    `fabric` is the garment color to key out. By default the fabric is modelled from the region's
    border as a smooth surface, which follows the light falloff of studio mockups; the region must
    then have bare fabric all around the design. The photo's lighting is divided out, so the print
    comes out evenly lit and `composite_print` can apply the new photo's light.

    Light parts of the print close to the fabric color are keyed out like the fabric, except areas
    enclosed by the design larger than `min_hole` of its size (a white body inside an outline):
    those stay opaque. Small enclosed areas, such as the counters of letters, stay transparent.
    """
    crop = np.asarray(photo.convert("RGB").crop(region)).astype(float)
    if fabric:
        reference = _hex_rgb(fabric)
        flat = crop
    else:
        surface = _fabric_surface(crop)
        reference = _border_median(crop)
        flat = np.clip(crop * reference / np.maximum(surface, 1.0), 0, 255)
    distance = np.linalg.norm(flat - reference, axis=2)
    alpha = np.clip((distance - tolerance) / max(softness, 1e-6), 0.0, 1.0)
    # A fold's highlight or shadow is still fabric: ink must also differ in hue or relative brightness.
    alpha = np.minimum(alpha, _inkness(flat, reference)) * 255
    holes = _enclosed_holes(alpha < 250, min_hole)  # semi-transparent interior pixels belong to the hole
    holes[distance < _HOLE_MIN_DISTANCE] = 0.0  # enclosed bare fabric (inside a frame) stays fabric
    alpha = np.maximum(alpha, holes * 255.0)
    ys, xs = np.nonzero(alpha >= _MIN_ALPHA)
    if xs.size == 0:
        raise ValueError(f"no print found in region {region}")
    rgba = np.dstack([flat, alpha]).astype(np.uint8)
    trimmed = rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return Image.fromarray(trimmed, "RGBA")


def composite_print(
    base: Image.Image,
    artwork: Image.Image,
    quad: Quad,
    *,
    underlay: bool = True,
    shading: bool = True,
    underlay_pad: float = 0.04,
    cover: PixelBox | None = None,
    fabric: str | None = None,
    keep_occluders: bool = False,
    displace: float = 0.0,
    layer: Image.Image | None = None,
) -> Image.Image:
    """`base` with `artwork` printed into `quad`.

    `layer` is the artwork already placed on a transparent canvas the size of `base` (see
    `back_print_layer`); `quad` then outlines it. `displace` shifts the print by up to that many
    pixels along the fabric's folds, so its lines bend with the cloth instead of staying ruler-flat.

    With `keep_occluders`, things that reach into the print area from outside it (an arm, hair, a
    cup) are kept in front: neither the underlay nor the print is drawn over them. It is off by
    default: on fabric with deep folds the detection can mistake parts of the model's print for
    such objects and leave them visible, so turn it on only when something crosses the print.

    `underlay` repaints the model's ink inside the quad (grown by `underlay_pad` of its size)
    with the fabric reconstructed from around it; bare fabric is left untouched. `cover` adds a box
    to that area for when the model drew its version of the print larger than the real one.
    `shading` multiplies the print by the fabric's local brightness, so folds and shadows run
    across it. `fabric` is the garment color; by default the dominant color just outside the area.
    """
    rgb = np.asarray(base.convert("RGB")).astype(float)
    height, width = rgb.shape[:2]
    padded = _grow(quad, underlay_pad)
    area = [padded] if cover is None else [padded, box_quad(cover)]
    key = _hex_rgb(fabric) if fabric else _dominant_color(rgb[_ring_mask(rgb, area)])
    diagonal = _diagonal(quad)

    # Work in a window around the print: the fills below only need nearby fabric.
    window = _window(area, 0.35 * diagonal, (width, height))
    left, top, right, bottom = window
    sub = rgb[top:bottom, left:right]
    local_area = [_shift(q, -left, -top) for q in area]
    size = (right - left, bottom - top)
    region = np.max([_polygon_mask(size, q, 0) for q in local_area], axis=0) > 0.5
    feathered = np.max([_polygon_mask(size, q, max(1.0, 0.02 * diagonal)) for q in local_area], axis=0)

    # Only the model's ink inside the print area (slightly grown) is repainted, so bare fabric
    # keeps its own weave and folds and the repaired area does not read as a flat patch.
    # Not-fabric is found over the whole window, so arms crossing in from outside are known too.
    not_fabric = _grown(
        _despeckle(~_fabric_like(_soften(sub), key, diagonal)), max(1, round(0.006 * diagonal))
    )
    local_fabric = _inpaint(sub, not_fabric > 0.5)
    model_ink = not_fabric * feathered
    in_front = _occluders(sub, local_fabric, region) if keep_occluders else np.zeros(sub.shape[:2])
    shade = _gray(local_fabric) / max(float(_gray(key[None, None, :])[0, 0]), 1.0)
    shade = np.clip(shade, *_SHADING_RANGE) if shading else np.ones(sub.shape[:2])

    out = sub.copy()
    if underlay:
        mask = model_ink * (1 - in_front)
        out = out * (1 - mask[..., None]) + local_fabric * mask[..., None]

    if layer is None:
        warped_layer = warp_to_quad(artwork, _shift(quad, -left, -top), size)
    else:
        warped_layer = layer.convert("RGBA").crop(window)
    warped = np.asarray(warped_layer).astype(float)
    if displace:
        warped = _displaced(warped, local_fabric, displace, diagonal)
    alpha = warped[..., 3:] / 255 * (1 - in_front[..., None])
    ink = warped[..., :3] * shade[..., None]
    out = out * (1 - alpha) + ink * alpha

    result = rgb.copy()
    result[top:bottom, left:right] = out
    return Image.fromarray(np.clip(np.rint(result), 0, 255).astype(np.uint8), "RGB")


def refine_print_box(
    base: Image.Image,
    artwork: Image.Image,
    rough_box: PixelBox,
    *,
    search: float = 0.12,
) -> PixelBox:
    """Snap `rough_box` onto the print the model drew in `base`.

    Searches scale and position (within `search` of the rough box's width) for the best normalized
    cross-correlation between the artwork, flattened on the surrounding fabric color, and the base.
    The box keeps the artwork's aspect ratio. Rotation and perspective are not searched: use an
    explicit quad for those.
    """
    rgb = np.asarray(base.convert("RGB")).astype(float)
    key = _dominant_color(rgb[_ring_mask(rgb, [_grow(box_quad(rough_box), 0.15)])])
    flat = _flatten(artwork, key)
    aspect = artwork.height / artwork.width
    left, top, right, bottom = rough_box
    width = float(right - left)
    center = ((left + right) / 2, (top + bottom) / 2)

    center, width = _search(rgb, flat, aspect, center, width, search, search, _REFINE_COARSE_WIDTH, 9)
    fine_step = 1.5 / min(1.0, _REFINE_COARSE_WIDTH / width)  # one coarse pixel, in full-size pixels
    center, width = _search(rgb, flat, aspect, center, width, 0.03, fine_step / width, _REFINE_FINE_WIDTH, 7)
    height = width * aspect
    return (
        round(center[0] - width / 2),
        round(center[1] - height / 2),
        round(center[0] + width / 2),
        round(center[1] + height / 2),
    )


def _search(
    rgb: np.ndarray,
    flat: np.ndarray,
    aspect: float,
    center: Point,
    width: float,
    scale_range: float,
    shift_range: float,
    template_width: int,
    scale_steps: int,
) -> tuple[Point, float]:
    """Best (center, width) over a grid of scales and every shift within `shift_range * width`."""
    factor = min(1.0, template_width / width)
    gray = _gray(rgb)
    small = np.asarray(
        Image.fromarray(gray).resize(
            (max(1, round(gray.shape[1] * factor)), max(1, round(gray.shape[0] * factor))),
            Image.Resampling.BOX,
        )
    )
    flat_gray = Image.fromarray(_gray(flat))
    best = (-np.inf, center, width)
    for scale in np.linspace(1 - scale_range, 1 + scale_range, scale_steps):
        w = width * scale
        tw, th = max(4, round(w * factor)), max(4, round(w * aspect * factor))
        template = np.asarray(flat_gray.resize((tw, th), Image.Resampling.BOX))
        shift = shift_range * width * factor
        cx, cy = center[0] * factor, center[1] * factor
        x0, y0 = round(cx - tw / 2 - shift), round(cy - th / 2 - shift)
        x1, y1 = round(cx + tw / 2 + shift), round(cy + th / 2 + shift)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(small.shape[1], x1), min(small.shape[0], y1)
        region = small[y0:y1, x0:x1]
        if region.shape[0] < th or region.shape[1] < tw:
            continue
        scores = _ncc(region, template)
        iy, ix = np.unravel_index(int(np.argmax(scores)), scores.shape)
        if scores[iy, ix] > best[0]:
            found = ((x0 + ix + tw / 2) / factor, (y0 + iy + th / 2) / factor)
            best = (float(scores[iy, ix]), found, tw / factor)
    return best[1], best[2]


def _ncc(region: np.ndarray, template: np.ndarray) -> np.ndarray:
    windows = sliding_window_view(region, template.shape)
    t = template - template.mean()
    w = windows - windows.mean(axis=(2, 3), keepdims=True)
    numerator = np.einsum("ijkl,kl->ij", w, t)
    denominator = np.sqrt((w**2).sum(axis=(2, 3)) * (t**2).sum()) + 1e-9
    return numerator / denominator


def _inkness(rgb: np.ndarray, key: np.ndarray) -> np.ndarray:
    """0 for fabric under the mild light left in a flattened photo, rising to 1 as hue or relative
    brightness departs from it (thin grey letters must survive, hence the narrow brightness band)."""
    chroma, ratio = _chroma_and_ratio(rgb, key)
    low, high = _PRINT_LIGHT_RANGE
    ramp = _PRINT_CHROMA_TOLERANCE
    return np.clip(
        np.maximum.reduce([(chroma - ramp) / ramp, (low - ratio) / 0.1, (ratio - high) / 0.1]), 0.0, 1.0
    )


def _saturation(rgb: np.ndarray) -> np.ndarray:
    high, low = rgb.max(axis=2), rgb.min(axis=2)
    return (high - low) / np.maximum(high, 1.0)


def _chroma_and_ratio(rgb: np.ndarray, key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chromaticity distance to `key` and brightness relative to it, per pixel."""
    total = rgb.sum(axis=2, keepdims=True) + 1e-6
    chroma = np.linalg.norm(rgb / total - key / (key.sum() + 1e-6), axis=2)
    ratio = _gray(rgb) / max(float(_gray(key[None, None, :])[0, 0]), 1.0)
    return chroma, ratio


def _fabric_like(rgb: np.ndarray, key: np.ndarray, diagonal: float) -> np.ndarray:
    """Pixels that are the fabric under whatever light falls on them.

    Brightness is judged against the local light, not against `key`: a fold or a shaded side of
    the garment is as bright as its surroundings, while ink is darker (or, on a dark garment,
    lighter) than the fabric right next to it. The local light is the smoothed upper envelope of
    the brightness (lower envelope on dark fabric). Colored ink is also more saturated than the
    fabric; saturation, unlike hue, barely moves in the bluish shade of a near-white garment.
    """
    saturation_gap = np.abs(_saturation(rgb) - float(_saturation(key[None, None, :])[0, 0]))
    lum = _gray(rgb)
    light_fabric = float(_gray(key[None, None, :])[0, 0]) >= _DARK_FABRIC_LUM
    radius = max(2, round(_LOCAL_LIGHT_RADIUS * diagonal))
    envelope_filter = ImageFilter.MaxFilter if light_fabric else ImageFilter.MinFilter
    envelope = np.asarray(
        Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8)).filter(envelope_filter(2 * radius + 1))
    ).astype(float)
    envelope = _box_blur(envelope, radius, passes=2)
    ratio = lum / np.maximum(envelope, 1.0)
    low, high = _FABRIC_LIGHT_RANGE
    return (saturation_gap < _FABRIC_SATURATION_TOLERANCE) & (ratio > low) & (ratio < high)


def _inpaint(rgb: np.ndarray, unknown: np.ndarray) -> np.ndarray:
    """`rgb` with the `unknown` pixels filled from the nearest known ones.

    Normalized convolution over a pyramid of radii: each unknown pixel takes the smallest radius
    that reaches enough known pixels, so gaps between letters come from the fabric right next to
    them and only solid areas fall back to wider averages (close to a harmonic fill, much faster).
    """
    known = (~unknown).astype(float)
    if known.all() or not known.any():
        return rgb
    fill = np.broadcast_to(np.median(rgb[known > 0], axis=0), rgb.shape).astype(float)
    radius = 2
    radii = []
    while radius < max(rgb.shape[:2]):
        radii.append(radius)
        radius *= 2
    for radius in reversed(radii):  # wide to narrow: narrower scales override where they can
        weight = _box_blur(known, radius, passes=2)
        summed = np.stack([_box_blur(rgb[..., c] * known, radius, passes=2) for c in range(3)], axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            level = np.where(weight[..., None] > 1e-6, summed / weight[..., None], fill)
        trust = np.clip(weight / 0.3, 0.0, 1.0)[..., None]
        fill = trust * level + (1 - trust) * fill
    return np.where(unknown[..., None], fill, rgb)


def _box_blur(values: np.ndarray, radius: int, *, passes: int) -> np.ndarray:
    """Repeated separable box blur (close to a Gaussian), edges padded by replication."""
    out = values
    size = 2 * radius + 1
    for _ in range(passes):
        for axis in (0, 1):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (radius + 1, radius)
            padded = np.pad(out, pad, mode="edge")
            summed = np.cumsum(padded, axis=axis)
            out = (
                np.take(summed, range(size, summed.shape[axis]), axis=axis)
                - np.take(summed, range(0, summed.shape[axis] - size), axis=axis)
            ) / size
    return out


def _gray(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def _flatten(artwork: Image.Image, key: np.ndarray) -> np.ndarray:
    art = np.asarray(artwork.convert("RGBA")).astype(float)
    alpha = art[..., 3:] / 255
    return art[..., :3] * alpha + key[None, None, :] * (1 - alpha)


def _hex_rgb(color: str) -> np.ndarray:
    return np.asarray(ImageColor.getrgb(color)[:3], dtype=float)


def _border_median(crop: np.ndarray, width: int = 2) -> np.ndarray:
    border = np.concatenate(
        [
            crop[:width].reshape(-1, 3),
            crop[-width:].reshape(-1, 3),
            crop[:, :width].reshape(-1, 3),
            crop[:, -width:].reshape(-1, 3),
        ]
    )
    return np.median(border, axis=0)


def _fabric_surface(crop: np.ndarray, width: int = 3) -> np.ndarray:
    """Per-pixel fabric color: a quadratic surface fitted, per channel, to the crop's border."""
    h, w = crop.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    border = np.zeros((h, w), dtype=bool)
    border[:width], border[-width:], border[:, :width], border[:, -width:] = True, True, True, True
    x, y = xs / max(w - 1, 1), ys / max(h - 1, 1)
    basis = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=-1)
    coeffs, *_ = np.linalg.lstsq(basis[border], crop[border], rcond=None)
    return basis @ coeffs


def _enclosed_holes(fabric_like: np.ndarray, min_share: float) -> np.ndarray:
    """1.0 where `fabric_like` pixels form an area not connected to the border and larger than
    `min_share` of the image; 0.0 elsewhere."""
    h, w = fabric_like.shape
    # Pad with a fabric frame so every border-connected area is reached by one flood fill.
    canvas = Image.new("L", (w + 2, h + 2), 255)
    canvas.paste(Image.fromarray(np.where(fabric_like, 255, 0).astype(np.uint8)), (1, 1))
    ImageDraw.floodfill(canvas, (0, 0), 0)
    holes = np.zeros((h, w))
    min_area = min_share * h * w
    while True:
        remaining = np.argwhere(np.asarray(canvas) == 255)
        if remaining.size == 0:
            return holes
        y, x = remaining[0]
        ImageDraw.floodfill(canvas, (int(x), int(y)), 128)
        area = np.asarray(canvas) == 128
        if area.sum() >= min_area:
            holes[area[1:-1, 1:-1]] = 1.0
        ImageDraw.floodfill(canvas, (int(x), int(y)), 64)


def _occluders(rgb: np.ndarray, fabric: np.ndarray, region: np.ndarray) -> np.ndarray:
    """1.0 on shapes that reach into `region` from outside it, softened at the edges.

    The model's own print lies inside the region; an arm or a cup crosses its border. A pixel is
    a candidate when it differs clearly from the local fabric (`fabric`, which already follows folds
    and shadows, so these do not link the print to the outside); flood-fill the candidates starting
    from those just outside the region and keep what is reached.
    """
    candidate = np.linalg.norm(rgb - fabric, axis=2) >= _OCCLUDER_TOLERANCE
    # copy(): an image made by fromarray is read-only and floodfill would silently do nothing.
    canvas = Image.fromarray(np.where(candidate, 255, 0).astype(np.uint8)).copy()
    grown = np.asarray(Image.fromarray(region.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5))) > 0
    seeds = np.argwhere(grown & ~region & candidate)
    pixels = canvas.load()
    for y, x in seeds:
        if pixels[int(x), int(y)] == 255:
            ImageDraw.floodfill(canvas, (int(x), int(y)), 128)
    reached = Image.fromarray(np.where(np.asarray(canvas) == 128, 255, 0).astype(np.uint8))
    soft = reached.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(1))
    return np.asarray(soft).astype(float) / 255


def _soften(rgb: np.ndarray) -> np.ndarray:
    """A light blur so film grain and JPEG noise do not read as ink."""
    image = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5))
    return np.asarray(image).astype(float)


def _despeckle(mask: np.ndarray) -> np.ndarray:
    """`mask` without isolated specks (a 3x3 morphological opening)."""
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    return np.asarray(image.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))) > 0


def _grown(mask: np.ndarray, radius: int) -> np.ndarray:
    """`mask` dilated by `radius` pixels with a soft 1 px edge, as floats in 0..1."""
    image = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * radius + 1))
    return np.asarray(image.filter(ImageFilter.GaussianBlur(1))).astype(float) / 255


def _ring_mask(rgb: np.ndarray, area: list[Quad]) -> np.ndarray:
    """A thin ring just outside the union of `area` (the fabric around the print)."""
    size = (rgb.shape[1], rgb.shape[0])
    inner = np.max([_polygon_mask(size, q, 0) for q in area], axis=0) > 0.5
    outer = np.max([_polygon_mask(size, _grow(q, 0.08), 0) for q in area], axis=0) > 0.5
    ring = outer & ~inner
    return ring if ring.any() else ~inner


def _dominant_color(pixels: np.ndarray) -> np.ndarray:
    """Median of the largest cluster of similar colors (the fabric, not the arms crossing it)."""
    key = np.median(pixels, axis=0)
    for _ in range(4):
        near = pixels[np.linalg.norm(pixels - key, axis=1) < _FABRIC_TOLERANCE * 1.5]
        if near.size == 0:
            break
        key = np.median(near, axis=0)
    return key


def _window(area: list[Quad], margin: float, size: tuple[int, int]) -> PixelBox:
    xs = [x for q in area for x, _ in q]
    ys = [y for q in area for _, y in q]
    return (
        max(0, int(min(xs) - margin)),
        max(0, int(min(ys) - margin)),
        min(size[0], int(np.ceil(max(xs) + margin))),
        min(size[1], int(np.ceil(max(ys) + margin))),
    )


def _shift(quad: Quad, dx: float, dy: float) -> Quad:
    return tuple((x + dx, y + dy) for x, y in quad)  # type: ignore[return-value]


def _grow(quad: Quad, amount: float) -> Quad:
    """`quad` scaled about its centroid by `1 + 2 * amount` (grows each side by `amount`)."""
    cx = sum(p[0] for p in quad) / 4
    cy = sum(p[1] for p in quad) / 4
    k = 1 + 2 * amount
    return tuple((cx + (x - cx) * k, cy + (y - cy) * k) for x, y in quad)  # type: ignore[return-value]


def _diagonal(quad: Quad) -> float:
    (x0, y0), _, (x2, y2), _ = quad
    return float(np.hypot(x2 - x0, y2 - y0))


def _polygon_mask(size: tuple[int, int], quad: Quad, feather: float) -> np.ndarray:
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon([(float(x), float(y)) for x, y in quad], fill=255)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    return np.asarray(mask).astype(float) / 255


def _distance(a: Point, b: Point) -> float:
    return float(np.hypot(b[0] - a[0], b[1] - a[1]))


def _midpoint(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _homography(src: Quad, dst: Quad) -> np.ndarray:
    """The 3x3 matrix that maps the four `src` points onto the four `dst` points."""
    rows, rhs = [], []
    for (sx, sy), (dx, dy) in zip(src, dst, strict=True):
        rows.append([sx, sy, 1, 0, 0, 0, -sx * dx, -sy * dx])
        rows.append([0, 0, 0, sx, sy, 1, -sx * dy, -sy * dy])
        rhs.extend([dx, dy])
    matrix = np.asarray(rows, dtype=float)
    if np.linalg.matrix_rank(matrix) < 8:
        raise ValueError(f"degenerate back corners: {dst}")
    h = np.linalg.solve(matrix, np.asarray(rhs, dtype=float))
    return np.append(h, 1.0).reshape(3, 3)


def _spine_frame(back: BackPlane, garment_width_cm: float) -> np.ndarray:
    """The 3x3 matrix from back coordinates in cm to the photo, aligned with the spine.

    v runs down the spine (from the collar towards the waist), u square to it towards the image's
    right; u = 0 is the garment's center line at the waist, which is where the spine would be on a
    back that does not turn. The scale is the garment's width at the waist across the spine.
    """
    collar, waist = np.asarray(back.collar, dtype=float), np.asarray(back.waist, dtype=float)
    down = (waist - collar) / np.hypot(*(waist - collar))
    across = np.array([down[1], -down[0]])
    sides = np.asarray(back.waist_right, dtype=float) - np.asarray(back.waist_left, dtype=float)
    per_cm = abs(float(np.dot(sides, across))) / garment_width_cm
    middle = (np.asarray(back.waist_left, dtype=float) + np.asarray(back.waist_right, dtype=float)) / 2
    origin = middle - down * float(np.dot(middle - waist, down))  # on the waist's level along the spine
    return np.array(
        [
            [across[0] * per_cm, down[0] * per_cm, origin[0]],
            [across[1] * per_cm, down[1] * per_cm, origin[1]],
            [0.0, 0.0, 1.0],
        ]
    )


def _project(matrix: np.ndarray, x: float, y: float) -> np.ndarray:
    px, py = _project_many(matrix, np.array([x]), np.array([y]))
    return np.array([px[0], py[0]])


def _project_many(matrix: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = matrix[2, 0] * xs + matrix[2, 1] * ys + matrix[2, 2]
    return (
        (matrix[0, 0] * xs + matrix[0, 1] * ys + matrix[0, 2]) / w,
        (matrix[1, 0] * xs + matrix[1, 1] * ys + matrix[1, 2]) / w,
    )


def _bilinear(values: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """`values` (h, w, c) sampled at pixel-index positions; zero outside, blended at the edges."""
    h, w = values.shape[:2]
    padded = np.zeros((h + 2, w + 2, values.shape[2]), dtype=values.dtype)
    padded[1:-1, 1:-1] = values
    xs = np.clip(xs + 1, 0, w + 1)
    ys = np.clip(ys + 1, 0, h + 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, w)
    y0 = np.clip(np.floor(ys).astype(int), 0, h)
    fx, fy = (xs - x0)[:, None], (ys - y0)[:, None]
    top = padded[y0, x0] * (1 - fx) + padded[y0, x0 + 1] * fx
    bottom = padded[y0 + 1, x0] * (1 - fx) + padded[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def _displaced(warped: np.ndarray, fabric: np.ndarray, amount: float, diagonal: float) -> np.ndarray:
    """`warped` (RGBA) resampled so it shifts by up to `amount` px along the folds of `fabric`."""
    radius = max(2, round(0.02 * diagonal))
    lum = _box_blur(_gray(fabric), radius, passes=2)
    grad_y, grad_x = np.gradient(lum)
    scale = amount * radius / (_FOLD_SLOPE * np.maximum(lum, 1.0))
    dx, dy = np.clip(grad_x * scale, -amount, amount), np.clip(grad_y * scale, -amount, amount)
    h, w = lum.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    alpha = warped[..., 3:] / 255
    premultiplied = np.concatenate([warped[..., :3] * alpha, warped[..., 3:]], axis=-1)
    out = _bilinear(premultiplied, (xs + dx).ravel(), (ys + dy).ravel()).reshape(h, w, 4)
    a = out[..., 3:] / 255
    return np.concatenate([np.where(a > 0, out[..., :3] / np.maximum(a, 1e-6), 0), out[..., 3:]], axis=-1)
