"""Command line for marketing images: presets on fal, print composite and web export.

    uv run lookpress-marketing presets
    uv run lookpress-marketing shot --preset editorial_warm --image tee.png --param scene="..." \
        --aspect 16:9 --out out/hero.png
    uv run lookpress-marketing extract --photo tee.png --region 520,560,900,1100 --out art.png
    uv run lookpress-marketing composite --base out/hero.png --art art.png --box 900,400,1180,760 \
        --refine --out out/hero-print.png
    uv run lookpress-marketing export --image out/hero-print.png --aspect 16:9 --out hero.webp

`shot` needs FAL_KEY (in `.env` or the environment), spends from the daily budget and writes a JSON
sidecar next to the image with the preset, values, instruction and cost. Every other command is local.
"""

import argparse
import asyncio
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from lookpress.app_factory import build_brand_kit_store, build_marketing
from lookpress.config import Settings
from lookpress.core.application.generate_variants import BudgetExceededError
from lookpress.core.application.marketing_shot import MarketingShotRequest
from lookpress.core.domain.generation import GeneratedImage, ProviderError
from lookpress.web_media.export import DELIVERABLE_MAX_LONG_SIDE, export_deliverable
from lookpress.web_media.marketing_presets import (
    BLANK_GARMENTS_INSTRUCTION,
    MARKETING_PRESETS,
    REGION_EDIT_INSTRUCTION,
    get_preset,
)
from lookpress.web_media.print_composite import (
    DEFAULT_BEND_CM,
    DEFAULT_GARMENT_WIDTH_CM,
    DEFAULT_PRINT_DROP_CM,
    DEFAULT_PRINT_WIDTH_CM,
    BackPlane,
    Point,
    Quad,
    axis_print_quad,
    back_print_layer,
    box_quad,
    centered_quad,
    composite_print,
    extract_print,
    refine_print_box,
    spine_through,
)
from lookpress.web_media.region_edit import context_box, paste_region_edit


def parse_ints(text: str, count: int) -> tuple[int, ...]:
    try:
        values = tuple(round(float(part)) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected {count} comma-separated numbers, got {text!r}") from None
    if len(values) != count:
        raise argparse.ArgumentTypeError(f"expected {count} comma-separated numbers, got {text!r}")
    return values


def parse_box(text: str) -> tuple[int, int, int, int]:
    left, top, right, bottom = parse_ints(text, 4)
    if not (left < right and top < bottom):
        raise argparse.ArgumentTypeError(f"box needs left < right and top < bottom, got {text!r}")
    return left, top, right, bottom


def parse_quad(text: str) -> Quad:
    v = parse_ints(text, 8)
    return ((v[0], v[1]), (v[2], v[3]), (v[4], v[5]), (v[6], v[7]))


def parse_back(text: str) -> tuple[Point, Point, Point, Point]:
    v = parse_ints(text, 8)
    return (v[0], v[1]), (v[2], v[3]), (v[4], v[5]), (v[6], v[7])


def parse_point(text: str) -> tuple[float, float]:
    x, y = parse_ints(text, 2)
    return float(x), float(y)


def parse_param(text: str) -> tuple[str, str]:
    name, sep, value = text.partition("=")
    if not sep or not name.strip():
        raise argparse.ArgumentTypeError(f"expected name=value, got {text!r}")
    return name.strip(), value


def parse_focus(text: str) -> tuple[float, float]:
    try:
        x, y = (float(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected x,y fractions, got {text!r}") from None
    return x, y


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lookpress-marketing", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("presets", help="list the presets and their parameters")

    shot = sub.add_parser("shot", help="run a preset on fal (Nano Banana Pro edit)")
    shot.add_argument("--preset", required=True, choices=sorted(MARKETING_PRESETS))
    shot.add_argument("--image", action="append", required=True, type=Path, help="input photo; image 1 first")
    shot.add_argument("--param", action="append", default=[], type=parse_param, help="name=value")
    shot.add_argument("--aspect", help="output ratio (default: the preset's)")
    shot.add_argument("--resolution", default="2K", choices=["1K", "2K", "4K"])
    shot.add_argument("--extra", default="", help="free text appended to the instruction")
    shot.add_argument("--out", required=True, type=Path)
    shot.add_argument("--dry-run", action="store_true", help="print the instruction and stop")

    blank = sub.add_parser("blank", help="remove the model's prints from a generated image (fal)")
    blank.add_argument("--image", required=True, type=Path)
    blank.add_argument("--resolution", default="2K", choices=["1K", "2K", "4K"])
    blank.add_argument("--out", required=True, type=Path)

    edit = sub.add_parser("edit", help="redraw one region with the model, keep the rest of the image (fal)")
    edit.add_argument("--image", required=True, type=Path)
    edit.add_argument(
        "--region", required=True, type=parse_box, help="left,top,right,bottom of what may change"
    )
    edit.add_argument("--instruction", required=True, help="what the region should show")
    edit.add_argument("--margin", type=int, default=160, help="context sent around the region, in px")
    edit.add_argument("--feather", type=int, default=12, help="soft edge of the pasted region, in px")
    edit.add_argument("--resolution", default="1K", choices=["1K", "2K", "4K"])
    edit.add_argument("--out", required=True, type=Path)

    extract = sub.add_parser("extract", help="cut the print out of a product photo")
    extract.add_argument("--photo", required=True, type=Path)
    extract.add_argument("--region", required=True, type=parse_box, help="left,top,right,bottom in pixels")
    extract.add_argument("--fabric", help="fabric color to key out, e.g. #FFFFFF (default: region border)")
    extract.add_argument("--tolerance", type=float, default=28.0)
    extract.add_argument("--out", required=True, type=Path)

    comp = sub.add_parser("composite", help="paste a print artwork over a generated garment")
    comp.add_argument("--base", required=True, type=Path)
    comp.add_argument("--art", required=True, type=Path)
    where = comp.add_mutually_exclusive_group(required=True)
    where.add_argument("--box", type=parse_box, help="left,top,right,bottom in pixels")
    where.add_argument(
        "--quad", type=parse_quad, help="x,y of top-left, top-right, bottom-right, bottom-left"
    )
    where.add_argument(
        "--collar",
        type=parse_point,
        help="x,y of the collar's midpoint: print on the body axis; needs --waist, --garment-width",
    )
    where.add_argument(
        "--center", type=parse_point, help="x,y the print is centered on (e.g. the spine); needs --width"
    )
    comp.add_argument("--width", type=float, help="print width in px, with --center (keeps the art's ratio)")
    comp.add_argument("--angle", type=float, default=0.0, help="clockwise turn in degrees, with --center")
    comp.add_argument("--waist", type=parse_point, help="x,y of the waistband's midpoint, with --collar")
    comp.add_argument(
        "--back",
        type=parse_back,
        help="the back's side edges at shoulder-blade and waist height, as x,y of left-top, right-top, "
        "left-bottom, right-bottom; with --collar and --waist: follows a turned back",
    )
    comp.add_argument(
        "--bend-cm",
        type=float,
        default=DEFAULT_BEND_CM,
        help="radius the back print wraps around, 0 for flat",
    )
    comp.add_argument(
        "--landmark",
        action="append",
        type=parse_point,
        help="x,y of a point on the back's center line (neck tag, belt loop, hem midpoint); repeat: the "
        "spine is fitted through them and --collar/--waist keep only their heights",
    )
    comp.add_argument(
        "--garment-width-cm",
        type=float,
        default=DEFAULT_GARMENT_WIDTH_CM,
        help="garment width the scale reads",
    )
    comp.add_argument(
        "--perspective",
        action="store_true",
        help="with --back: full homography, only if the corners bracket the print",
    )
    comp.add_argument(
        "--displace", type=float, default=0.0, help="shift the print up to N px along the folds"
    )
    comp.add_argument("--garment-width", type=float, help="garment width in px near the hem, with --collar")
    comp.add_argument(
        "--width-cm", type=float, default=DEFAULT_PRINT_WIDTH_CM, help="print width, with --collar"
    )
    comp.add_argument(
        "--drop-cm", type=float, default=DEFAULT_PRINT_DROP_CM, help="collar to print top, with --collar"
    )
    comp.add_argument(
        "--offset-cm", type=float, default=0.0, help="across the axis, + to the image's right, with --collar"
    )
    comp.add_argument("--refine", action="store_true", help="snap --box onto the model's print first")
    comp.add_argument("--no-underlay", action="store_true")
    comp.add_argument("--no-shading", action="store_true")
    comp.add_argument("--cover", type=parse_box, help="extra box to paint with fabric (model's larger print)")
    comp.add_argument(
        "--keep-occluders",
        action="store_true",
        help="keep arms or objects that cross the print in front of it",
    )
    comp.add_argument("--fabric", help="fabric color under the print (default: sampled around it)")
    comp.add_argument("--out", required=True, type=Path)

    export = sub.add_parser("export", help="crop to ratio, cap the long side and save as WebP")
    export.add_argument("--image", required=True, type=Path)
    export.add_argument("--aspect", required=True)
    export.add_argument("--max-side", type=int, default=DELIVERABLE_MAX_LONG_SIDE)
    export.add_argument("--focus", type=parse_focus, default=(0.5, 0.5), help="x,y fractions kept centered")
    export.add_argument("--out", required=True, type=Path)
    return parser


def _cmd_presets() -> None:
    for preset in MARKETING_PRESETS.values():
        print(f"{preset.id} ({preset.name}, default {preset.aspect_ratio}): {preset.summary}")
        for param in preset.params:
            print(f"    {param.name}: {param.help} [default: {param.default}]")


async def _cmd_shot(args: argparse.Namespace) -> None:
    settings = Settings()
    brand_kit = build_brand_kit_store(settings)
    preset = get_preset(args.preset)
    values = dict(args.param)
    instruction = preset.instruction(values, image_count=len(args.image), brand_kit=brand_kit.current)
    if args.extra.strip():
        instruction = f"{instruction} {args.extra.strip()}"
    if args.dry_run:
        print(instruction)
        return

    images = [_read_image(path) for path in args.image]
    image = await _edit(
        settings,
        images,
        instruction,
        aspect_ratio=args.aspect or preset.aspect_ratio,
        resolution=args.resolution,
    )
    _write(args.out, image.data)
    sidecar = {
        "preset": preset.id,
        "values": values,
        "images": [str(path) for path in args.image],
        "aspect_ratio": args.aspect or preset.aspect_ratio,
        "resolution": args.resolution,
        "model_id": image.model_id,
        "cost_usd": image.cost_usd,
        "latency_s": image.latency_s,
        "instruction": instruction,
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"{args.out} ({image.latency_s:.0f}s, ${image.cost_usd or 0:.2f})")


async def _cmd_blank(args: argparse.Namespace) -> None:
    settings = Settings()
    image = await _edit(
        settings,
        [_read_image(args.image)],
        BLANK_GARMENTS_INSTRUCTION,
        aspect_ratio=None,
        resolution=args.resolution,
    )
    _write(args.out, image.data)
    print(f"{args.out} ({image.latency_s:.0f}s, ${image.cost_usd or 0:.2f})")


async def _cmd_edit(args: argparse.Namespace) -> None:
    with Image.open(args.image) as image_file:
        base = image_file.convert("RGB")
    crop = context_box(args.region, base.size, margin=args.margin)
    left, top = crop[0], crop[1]
    region = tuple(v - o for v, o in zip(args.region, (left, top, left, top), strict=True))
    image = await _edit(
        Settings(),
        [(_png(base.crop(crop)), "image/png")],
        REGION_EDIT_INSTRUCTION.format(instruction=args.instruction.strip().rstrip("."), region=region),
        aspect_ratio="1:1",
        resolution=args.resolution,
    )
    with Image.open(io.BytesIO(image.data)) as answer:
        fixed = paste_region_edit(base, answer, crop=crop, region=args.region, feather=args.feather)
    _write(args.out, _png(fixed))
    print(f"{args.out} crop {','.join(map(str, crop))} ({image.latency_s:.0f}s, ${image.cost_usd or 0:.2f})")


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _read_image(path: Path) -> tuple[bytes, str]:
    data = path.read_bytes()
    with Image.open(path) as image:
        media_type = Image.MIME.get(image.format or "", "image/png")
    return data, media_type


async def _edit(
    settings: Settings,
    images: list[tuple[bytes, str]],
    instruction: str,
    *,
    aspect_ratio: str | None,
    resolution: str,
) -> GeneratedImage:
    """One fal edit through the budget-guarded use case."""
    marketing = build_marketing(settings)
    try:
        return await marketing.shot.run(
            MarketingShotRequest(
                instruction=instruction, images=images, aspect_ratio=aspect_ratio, resolution=resolution
            )
        )
    finally:
        await marketing.aclose()


def _cmd_extract(args: argparse.Namespace) -> None:
    with Image.open(args.photo) as photo:
        art = extract_print(photo, args.region, fabric=args.fabric, tolerance=args.tolerance)
    _write(args.out, _png(art))
    print(f"{args.out} {art.width}x{art.height}")


def _cmd_composite(args: argparse.Namespace) -> None:
    with Image.open(args.base) as base_file, Image.open(args.art) as art_file:
        base, art = base_file.convert("RGB"), art_file.convert("RGBA")
    quad = args.quad
    layer = None
    if args.back is not None:
        if args.collar is None or args.waist is None:
            raise ValueError("--back needs --collar and --waist")
        collar, waist = args.collar, args.waist
        if args.landmark:
            collar, waist = spine_through(args.landmark, top=collar[1], bottom=waist[1])
        placed = back_print_layer(
            art,
            BackPlane(*args.back, collar=collar, waist=waist),
            base.size,
            width_cm=args.width_cm,
            drop_cm=args.drop_cm,
            bend_cm=args.bend_cm or None,
            perspective=args.perspective,
            garment_width_cm=args.garment_width_cm,
        )
        quad, layer = placed.outline, placed.layer
        print(f"twist {placed.twist:.1f} quad " + ",".join(f"{x:.0f},{y:.0f}" for x, y in quad))
    elif args.collar is not None:
        if args.waist is None or args.garment_width is None:
            raise ValueError("--collar needs --waist and --garment-width")
        quad = axis_print_quad(
            art.size,
            args.collar,
            args.waist,
            args.garment_width,
            width_cm=args.width_cm,
            drop_cm=args.drop_cm,
            offset_cm=args.offset_cm,
        )
        print("quad " + ",".join(f"{x:.0f},{y:.0f}" for x, y in quad))
    elif args.center is not None:
        if args.width is None:
            raise ValueError("--center needs --width")
        quad = centered_quad(art.size, args.center, args.width, angle=args.angle)
        print("quad " + ",".join(f"{x:.0f},{y:.0f}" for x, y in quad))
    elif quad is None:
        box = refine_print_box(base, art, args.box) if args.refine else args.box
        print(f"box {','.join(map(str, box))}")
        quad = box_quad(box)
    out = composite_print(
        base,
        art,
        quad,
        underlay=not args.no_underlay,
        shading=not args.no_shading,
        cover=args.cover,
        fabric=args.fabric,
        keep_occluders=args.keep_occluders,
        displace=args.displace,
        layer=layer,
    )
    _write(args.out, _png(out))
    print(args.out)


def _cmd_export(args: argparse.Namespace) -> None:
    with Image.open(args.image) as image:
        data = export_deliverable(image, args.aspect, max_long_side=args.max_side, focus=args.focus)
    _write(args.out, data)
    print(f"{args.out} {len(data) // 1024} KB")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "presets":
            _cmd_presets()
        elif args.command == "shot":
            asyncio.run(_cmd_shot(args))
        elif args.command == "blank":
            asyncio.run(_cmd_blank(args))
        elif args.command == "edit":
            asyncio.run(_cmd_edit(args))
        elif args.command == "extract":
            _cmd_extract(args)
        elif args.command == "composite":
            _cmd_composite(args)
        elif args.command == "export":
            _cmd_export(args)
    except (ValueError, KeyError, OSError, ProviderError, BudgetExceededError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
