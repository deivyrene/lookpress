import argparse
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from lookpress.infrastructure.providers import fal
from lookpress.ui.marketing_cli import main, parse_box, parse_param, parse_quad


def test_parsers() -> None:
    assert parse_box("1,2,30,40") == (1, 2, 30, 40)
    assert parse_quad("0,0,10,0,10,5,0,5") == ((0, 0), (10, 0), (10, 5), (0, 5))
    assert parse_param("scene=a bar, with=equals") == ("scene", "a bar, with=equals")
    with pytest.raises(argparse.ArgumentTypeError):
        parse_box("30,2,1,40")
    with pytest.raises(argparse.ArgumentTypeError):
        parse_param("novalue")


def test_presets_lists_all_four(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["presets"]) == 0

    out = capsys.readouterr().out
    for preset_id in ("editorial_warm", "catalog_studio", "ugc_phone", "flash_editorial"):
        assert preset_id in out


def test_shot_dry_run_prints_the_instruction_without_calling_fal(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FAL_KEY", raising=False)
    photo = tmp_path / "tee.png"
    Image.new("RGB", (8, 8), "white").save(photo)

    code = main(
        [
            "shot",
            "--preset",
            "ugc_phone",
            "--image",
            str(photo),
            "--param",
            "where=on a balcony",
            "--out",
            str(tmp_path / "x.png"),
            "--dry-run",
        ]
    )

    assert code == 0
    assert "on a balcony" in capsys.readouterr().out
    assert not (tmp_path / "x.png").exists()


def test_shot_without_a_key_fails_cleanly(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FAL_KEY", raising=False)
    photo = tmp_path / "tee.png"
    Image.new("RGB", (8, 8), "white").save(photo)

    assert (
        main(["shot", "--preset", "ugc_phone", "--image", str(photo), "--out", str(tmp_path / "x.png")]) == 1
    )


def test_extract_composite_export_pipeline(tmp_path) -> None:
    photo = Image.new("RGB", (200, 200), (240, 236, 228))
    ImageDraw.Draw(photo).rectangle((70, 80, 129, 119), outline=(40, 30, 20), width=3)
    photo.save(tmp_path / "tee.png")
    Image.new("RGB", (400, 300), (240, 236, 228)).save(tmp_path / "gen.png")

    assert (
        main(
            [
                "extract",
                "--photo",
                str(tmp_path / "tee.png"),
                "--region",
                "50,60,150,140",
                "--out",
                str(tmp_path / "art.png"),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "composite",
                "--base",
                str(tmp_path / "gen.png"),
                "--art",
                str(tmp_path / "art.png"),
                "--box",
                "150,100,270,180",
                "--out",
                str(tmp_path / "comp.png"),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "export",
                "--image",
                str(tmp_path / "comp.png"),
                "--aspect",
                "16:9",
                "--out",
                str(tmp_path / "hero.webp"),
            ]
        )
        == 0
    )

    with Image.open(tmp_path / "hero.webp") as hero:
        assert hero.size == (400, 225)
    with Image.open(tmp_path / "comp.png") as comp:
        assert comp.convert("RGB").getpixel((151, 101))[0] < 100  # the frame was printed


def test_composite_centers_the_print_on_a_point(tmp_path) -> None:
    art = Image.new("RGBA", (40, 60), (40, 30, 20, 255))
    art.save(tmp_path / "art.png")
    Image.new("RGB", (400, 300), (240, 236, 228)).save(tmp_path / "gen.png")
    args = ["composite", "--base", str(tmp_path / "gen.png"), "--art", str(tmp_path / "art.png")]

    assert main([*args, "--center", "200,150", "--width", "80", "--out", str(tmp_path / "c.png")]) == 0

    with Image.open(tmp_path / "c.png") as comp:
        ink = np.asarray(comp.convert("L")) < 100
    ys, xs = np.nonzero(ink)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == pytest.approx((160, 239, 90, 209), abs=1)


def test_composite_center_needs_a_width(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    Image.new("RGBA", (40, 60), (40, 30, 20, 255)).save(tmp_path / "art.png")
    Image.new("RGB", (100, 100), "white").save(tmp_path / "gen.png")
    args = ["composite", "--base", str(tmp_path / "gen.png"), "--art", str(tmp_path / "art.png")]

    assert main([*args, "--center", "50,50", "--out", str(tmp_path / "c.png")]) == 1
    assert "--width" in capsys.readouterr().err


def test_composite_places_the_print_on_the_body_axis(tmp_path) -> None:
    Image.new("RGBA", (40, 60), (40, 30, 20, 255)).save(tmp_path / "art.png")
    Image.new("RGB", (400, 300), (240, 236, 228)).save(tmp_path / "gen.png")
    args = ["composite", "--base", str(tmp_path / "gen.png"), "--art", str(tmp_path / "art.png")]
    where = ["--collar", "200,20", "--waist", "200,290", "--garment-width", "260"]  # 5 px per cm

    assert main([*args, *where, "--width-cm", "20", "--drop-cm", "8", "--out", str(tmp_path / "c.png")]) == 0

    with Image.open(tmp_path / "c.png") as comp:
        ink = np.asarray(comp.convert("L")) < 100
    ys, xs = np.nonzero(ink)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == pytest.approx((150, 249, 60, 209), abs=1)


def test_composite_collar_needs_the_waist_and_the_garment_width(tmp_path, capsys) -> None:
    Image.new("RGBA", (40, 60), (40, 30, 20, 255)).save(tmp_path / "art.png")
    Image.new("RGB", (100, 100), "white").save(tmp_path / "gen.png")
    args = ["composite", "--base", str(tmp_path / "gen.png"), "--art", str(tmp_path / "art.png")]

    assert main([*args, "--collar", "50,10", "--out", str(tmp_path / "c.png")]) == 1
    assert "--waist" in capsys.readouterr().err


def test_composite_places_the_print_on_the_back_plane(tmp_path, capsys) -> None:
    Image.new("RGBA", (40, 60), (40, 30, 20, 255)).save(tmp_path / "art.png")
    Image.new("RGB", (400, 300), (240, 236, 228)).save(tmp_path / "gen.png")
    args = ["composite", "--base", str(tmp_path / "gen.png"), "--art", str(tmp_path / "art.png")]
    back = ["--back", "70,40,330,40,70,290,330,290", "--collar", "200,20", "--waist", "200,290"]  # 5 px/cm

    assert main([*args, *back, "--bend-cm", "0", "--width-cm", "20", "--out", str(tmp_path / "c.png")]) == 0

    assert "twist 0.0" in capsys.readouterr().out
    with Image.open(tmp_path / "c.png") as comp:
        ink = np.asarray(comp.convert("L")) < 100
    ys, xs = np.nonzero(ink)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == pytest.approx((150, 249, 60, 209), abs=1)


def test_shot_writes_image_and_sidecar(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAL_KEY", "k")
    photo = tmp_path / "tee.png"
    Image.new("RGB", (8, 8), "white").save(photo)
    seen: dict = {}

    class FakeEditor:
        provider = "fal"
        default_model = "fal-ai/nano-banana-pro/edit"

        @classmethod
        def from_settings(cls, settings):
            return cls()

        async def edit_references(self, images, instruction, **kwargs):
            from lookpress.core.domain.generation import GeneratedImage

            seen.update(n=len(images), **kwargs)
            return GeneratedImage(photo.read_bytes(), "image/png", "fal", self.default_model, 0.15, 2.0)

        def estimate_cost(self, model_id, n=1):
            return 0.15

        async def aclose(self):
            pass

    monkeypatch.setattr(fal, "FalImageEditor", FakeEditor)
    out = tmp_path / "out" / "hero.png"

    assert (
        main(
            [
                "shot",
                "--preset",
                "editorial_warm",
                "--image",
                str(photo),
                "--image",
                str(photo),
                "--out",
                str(out),
            ]
        )
        == 0
    )

    assert out.read_bytes() == photo.read_bytes()
    sidecar = json.loads(out.with_suffix(".json").read_text())
    assert sidecar["preset"] == "editorial_warm"
    assert sidecar["aspect_ratio"] == "16:9"
    assert sidecar["cost_usd"] == pytest.approx(0.15)
    assert seen["n"] == 2
    assert seen["resolution"] == "2K"


def test_blank_sends_the_image_with_the_blank_instruction(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lookpress.web_media.marketing_presets import BLANK_GARMENTS_INSTRUCTION

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAL_KEY", "k")
    photo = tmp_path / "shot.png"
    Image.new("RGB", (8, 8), "white").save(photo)
    seen: dict = {}

    class FakeEditor:
        provider = "fal"
        default_model = "fal-ai/nano-banana-pro/edit"

        @classmethod
        def from_settings(cls, settings):
            return cls()

        async def edit_references(self, images, instruction, **kwargs):
            from lookpress.core.domain.generation import GeneratedImage

            seen.update(instruction=instruction, n=len(images), **kwargs)
            return GeneratedImage(b"plain", "image/png", "fal", self.default_model, 0.15, 1.0)

        def estimate_cost(self, model_id, n=1):
            return 0.15

        async def aclose(self):
            pass

    monkeypatch.setattr(fal, "FalImageEditor", FakeEditor)

    assert main(["blank", "--image", str(photo), "--out", str(tmp_path / "plain.png")]) == 0

    assert (tmp_path / "plain.png").read_bytes() == b"plain"
    assert seen["instruction"] == BLANK_GARMENTS_INSTRUCTION
    assert seen["n"] == 1
    assert seen["aspect_ratio"] is None  # keep the shot's own framing


def test_edit_sends_a_square_crop_and_pastes_back_only_the_region(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAL_KEY", "k")
    Image.new("RGB", (400, 300), (200, 180, 160)).save(tmp_path / "scene.png")
    seen: dict = {}

    class FakeEditor:
        provider = "fal"
        default_model = "fal-ai/nano-banana-pro/edit"

        @classmethod
        def from_settings(cls, settings):
            return cls()

        async def edit_references(self, images, instruction, **kwargs):
            from lookpress.core.domain.generation import GeneratedImage

            with Image.open(io.BytesIO(images[0][0])) as sent:
                seen.update(size=sent.size, instruction=instruction, **kwargs)
            answer = Image.new("RGB", (512, 512), (200, 180, 160))
            answer.paste((20, 40, 60), (128, 128, 384, 384))  # the model redrew the middle
            buf = io.BytesIO()
            answer.save(buf, format="PNG")
            return GeneratedImage(buf.getvalue(), "image/png", "fal", self.default_model, 0.15, 1.0)

        def estimate_cost(self, model_id, n=1):
            return 0.15

        async def aclose(self):
            pass

    monkeypatch.setattr(fal, "FalImageEditor", FakeEditor)
    args = ["edit", "--image", str(tmp_path / "scene.png"), "--region", "150,100,250,200", "--margin", "50"]

    assert (
        main([*args, "--instruction", "a kettle held by its handle", "--out", str(tmp_path / "fixed.png")])
        == 0
    )

    assert seen["size"] == (200, 200)  # the region plus 50 px of context on every side
    assert seen["aspect_ratio"] == "1:1"
    assert "a kettle held by its handle" in seen["instruction"]
    with Image.open(tmp_path / "fixed.png") as fixed:
        out = np.asarray(fixed.convert("RGB"))
    assert out[150, 200].tolist() == pytest.approx([20, 40, 60], abs=2)
    assert out[20, 20].tolist() == [200, 180, 160]


def test_composite_fits_the_spine_through_landmarks(tmp_path, capsys) -> None:
    Image.new("RGBA", (40, 60), (40, 30, 20, 255)).save(tmp_path / "art.png")
    Image.new("RGB", (400, 300), (240, 236, 228)).save(tmp_path / "gen.png")
    args = ["composite", "--base", str(tmp_path / "gen.png"), "--art", str(tmp_path / "art.png")]
    # --collar and --waist only give heights here: the spine comes from the landmarks at x = 200.
    back = ["--back", "70,40,330,40,70,290,330,290", "--collar", "150,20", "--waist", "260,290"]
    marks = ["--landmark", "200,30", "--landmark", "200,280"]

    assert (
        main([*args, *back, *marks, "--bend-cm", "0", "--width-cm", "20", "--out", str(tmp_path / "c.png")])
        == 0
    )

    with Image.open(tmp_path / "c.png") as comp:
        ink = np.asarray(comp.convert("L")) < 100
    ys, xs = np.nonzero(ink)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == pytest.approx((150, 249, 60, 209), abs=1)
