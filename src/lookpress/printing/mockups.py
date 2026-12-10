"""Print mockups composited locally with Pillow (no AI), so the design is shown exactly as printed.

Each mockup is a template image plus a print area (lookpress/assets/mockups/mockups.yaml). Templates are
drawn procedurally (flat silhouette + soft shading); a `<id>.png` next to the catalog overrides
the procedural one. The design is fitted into the print area preserving its aspect ratio and
multiplied by the fabric shading so it reads as printed on the product, on light and dark
garments alike (DTF/sublimation inks are opaque, so a plain multiply would vanish on black).
"""

import io
from functools import cache
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageColor, ImageDraw, ImageFilter
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

# Shipped inside the package so installed wheels find them too.
DEFAULT_MOCKUPS_DIR = Path(__file__).resolve().parents[1] / "assets" / "mockups"
BACKDROP = (226, 230, 236)
INK_OPACITY = 0.97


class PrintArea(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: PositiveInt
    height: PositiveInt

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height


class MockupSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    kind: str
    width: PositiveInt
    height: PositiveInt
    color: str
    print_area: PrintArea

    @property
    def rgb(self) -> tuple[int, int, int]:
        return ImageColor.getrgb(self.color)[:3]


class MockupCatalog:
    def __init__(self, specs: list[MockupSpec]) -> None:
        self._specs = {s.id: s for s in specs}
        if len(self._specs) != len(specs):
            raise ValueError("duplicate mockup id")

    def ids(self) -> list[str]:
        return list(self._specs)

    def all(self) -> list[MockupSpec]:
        return list(self._specs.values())

    def get(self, mockup_id: str) -> MockupSpec:
        try:
            return self._specs[mockup_id]
        except KeyError:
            raise KeyError(f"unknown mockup: {mockup_id}") from None

    def by_kind(self, kind: str) -> list[MockupSpec]:
        """Mockups for a product kind, as named by `OutputProfile.mockup` (e.g. 'tshirt')."""
        return [s for s in self._specs.values() if s.kind == kind]


def load_mockup_catalog(path: Path = DEFAULT_MOCKUPS_DIR / "mockups.yaml") -> MockupCatalog:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    return MockupCatalog([MockupSpec.model_validate(item) for item in data])


# --- geometry ----------------------------------------------------------------------------


def fit_in_area(design_size: tuple[int, int], area: PrintArea) -> tuple[int, int, int, int]:
    """(x, y, width, height) of the largest centered box with the design's aspect ratio."""
    w, h = design_size
    scale = min(area.width / w, area.height / h)
    fw, fh = max(1, round(w * scale)), max(1, round(h * scale))
    return area.x + (area.width - fw) // 2, area.y + (area.height - fh) // 2, fw, fh


# --- procedural templates ------------------------------------------------------------------


def build_template(spec: MockupSpec) -> Image.Image:
    """Flat product silhouette in `spec.color` with subtle shading on a neutral backdrop."""
    return _build_template(spec).copy()


@cache
def _build_template(spec: MockupSpec) -> Image.Image:
    size = (spec.width, spec.height)
    mask, shading = (_tshirt if spec.kind == "tshirt" else _mug)(size)
    color = np.array(spec.rgb, dtype=np.float32)
    product = np.clip(color * shading[..., None], 0, 255)
    backdrop = np.broadcast_to(np.array(BACKDROP, dtype=np.float32), product.shape)
    alpha = (np.asarray(mask, dtype=np.float32) / 255)[..., None]
    pixels = product * alpha + backdrop * (1 - alpha)
    return Image.fromarray(np.round(pixels).astype(np.uint8), "RGB")


def _tshirt(size: tuple[int, int]) -> tuple[Image.Image, np.ndarray]:
    w, h = size
    sx, sy = w / 1000, h / 1150
    outline = [
        (390, 105), (300, 135), (105, 300), (190, 440), (290, 375), (290, 1085),
        (710, 1085), (710, 375), (810, 440), (895, 300), (700, 135), (610, 105),
    ]  # fmt: skip
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    draw.polygon([(x * sx, y * sy) for x, y in outline], fill=255)
    draw.ellipse([390 * sx, 45 * sy, 610 * sx, 175 * sy], fill=0)  # neck opening
    mask = mask.filter(ImageFilter.GaussianBlur(1.2))

    shading = _edge_falloff(mask, radius=40 * sx, depth=0.22)
    ys = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    shading *= 1.0 - 0.07 * ys  # light from above
    collar = Image.new("L", size, 0)
    ImageDraw.Draw(collar).ellipse([382 * sx, 38 * sy, 618 * sx, 184 * sy], outline=255, width=round(16 * sx))
    shading *= 1.0 - 0.12 * np.asarray(collar.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32) / 255
    return mask, shading


def _mug(size: tuple[int, int]) -> tuple[Image.Image, np.ndarray]:
    w, h = size
    sx, sy = w / 1200, h / 1000
    left, right, top, bottom = 250 * sx, 850 * sx, 220 * sy, 820 * sy
    rim = 40 * sy
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse([800 * sx, 360 * sy, 1010 * sx, 690 * sy], outline=255, width=round(52 * sx))  # handle
    draw.rectangle([left, top, right, bottom], fill=255)
    draw.ellipse([left, top - rim, right, top + rim], fill=255)
    draw.ellipse([left, bottom - rim, right, bottom + rim], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(1.2))

    xs = np.clip((np.arange(w, dtype=np.float32) - left) / (right - left), 0, 1)
    cylinder = 0.70 + 0.30 * np.clip(np.sin(np.pi * xs), 0, 1) ** 0.6
    highlight = 0.07 * np.exp(-(((xs - 0.32) / 0.05) ** 2))
    shading = np.broadcast_to((cylinder + highlight)[None, :], (h, w)).copy()
    shading *= _edge_falloff(mask, radius=12 * sx, depth=0.10)
    inside = Image.new("L", size, 0)
    ImageDraw.Draw(inside).ellipse(
        [left + 18 * sx, top - rim + 10 * sy, right - 18 * sx, top + rim - 8 * sy], fill=255
    )
    shading *= 1.0 - 0.35 * np.asarray(inside.filter(ImageFilter.GaussianBlur(3)), dtype=np.float32) / 255
    return mask, shading


def _edge_falloff(mask: Image.Image, *, radius: float, depth: float) -> np.ndarray:
    """1.0 inside the shape, darkening by `depth` towards its outline."""
    blurred = np.asarray(mask.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255
    return (1.0 - depth) + depth * np.clip(blurred * 2 - 1, 0, 1) ** 0.5


def write_templates(
    out_dir: Path = DEFAULT_MOCKUPS_DIR, *, catalog: MockupCatalog | None = None
) -> list[Path]:
    """Render every procedural template to `<out_dir>/<id>.png`."""
    catalog = catalog or load_mockup_catalog()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for spec in catalog.all():
        path = out_dir / f"{spec.id}.png"
        build_template(spec).save(path, optimize=True)
        paths.append(path)
    return paths


# --- rendering ---------------------------------------------------------------------------


def render_mockup(
    design_png: bytes | Image.Image,
    mockup_id: str,
    *,
    catalog: MockupCatalog | None = None,
    templates_dir: Path | None = DEFAULT_MOCKUPS_DIR,
) -> Image.Image:
    """Place the design in the mockup's print area and shade it like printed fabric (RGB)."""
    catalog = catalog or load_mockup_catalog()
    spec = catalog.get(mockup_id)
    template = _load_template(spec, templates_dir)
    design = design_png if isinstance(design_png, Image.Image) else Image.open(io.BytesIO(design_png))
    design = design.convert("RGBA")

    x, y, w, h = fit_in_area(design.size, spec.print_area)
    placed = np.asarray(design.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255
    base = np.asarray(template, dtype=np.float32)
    region = base[y : y + h, x : x + w]

    shade = np.clip(_luma(region) / max(_luma(np.array(spec.rgb, dtype=np.float32)), 1.0), 0.55, 1.08)
    printed = placed[..., :3] * 255 * shade[..., None]
    alpha = placed[..., 3:] * INK_OPACITY
    out = base.copy()
    out[y : y + h, x : x + w] = printed * alpha + region * (1 - alpha)
    return Image.fromarray(np.round(np.clip(out, 0, 255)).astype(np.uint8), "RGB")


def _load_template(spec: MockupSpec, templates_dir: Path | None) -> Image.Image:
    if templates_dir is not None:
        path = templates_dir / f"{spec.id}.png"
        if path.is_file():
            with Image.open(path) as image:
                return image.convert("RGB")
    return build_template(spec)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


if __name__ == "__main__":
    for written in write_templates():
        print(f"wrote {written}")
