import io
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lookpress.core.application.edit_from_photo import AI_FIDELITY_WARNING, EditFromPhoto
from lookpress.core.application.generate_variants import BudgetExceededError
from lookpress.core.domain import Design
from lookpress.core.domain.generation import GeneratedImage
from lookpress.infrastructure.brand_kit_loader import load_brand_kit
from lookpress.infrastructure.profile_loader import load_profile_registry
from lookpress.infrastructure.storage.local_fs import LocalFsStorage
from lookpress.web_media.compose_overlay import OverlayContent
from lookpress.web_media.web_set import DEFAULT_WEB_FORMATS, BuildWebSet, WebSetRequest

RED = (200, 30, 30)
SCENE = (60, 110, 60)


def _png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _photo() -> bytes:
    photo = Image.new("RGB", (400, 500), (225, 225, 225))
    photo.paste(Image.new("RGB", (200, 300), RED), (100, 100))
    return _png(photo)


class Remover:
    provider = "stability"

    def __init__(self) -> None:
        self.calls = 0

    async def remove_background(self, image: bytes) -> GeneratedImage:
        self.calls += 1
        cut = Image.new("RGBA", (400, 500), (0, 0, 0, 0))
        cut.paste(Image.new("RGBA", (200, 300), (*RED, 255)), (100, 100))
        return GeneratedImage(_png(cut), "image/png", "stability", "remove-background", 0.05, 1.0)

    def estimate_cost(self, model_id: str, n: int = 1) -> float | None:
        return 0.05 * n


class Editor:
    provider = "openrouter"
    default_model = "nano"

    def __init__(self, size: tuple[int, int] = (1200, 896)) -> None:
        self.instructions: list[str] = []
        self.aspect_ratios: list[str | None] = []
        self.size = size

    async def edit(
        self, image, instruction, *, model_id=None, media_type="image/png", aspect_ratio=None
    ) -> GeneratedImage:
        self.instructions.append(instruction)
        self.aspect_ratios.append(aspect_ratio)
        return GeneratedImage(
            _png(Image.new("RGB", self.size, SCENE)), "image/png", "openrouter", "nano", 0.04, 9
        )

    def estimate_cost(self, model_id: str, n: int = 1) -> float | None:
        return 0.052 * n


class Ledger:
    def __init__(self, remaining: float = 5.0) -> None:
        self.entries: list[tuple[str, str, float]] = []
        self._remaining = remaining

    def record(self, *, provider: str, model_id: str, cost_usd: float) -> None:
        self.entries.append((provider, model_id, cost_usd))

    def spent_on(self, day: date) -> float:
        return 0.0

    def remaining_today(self) -> float:
        return self._remaining


class Repo:
    def __init__(self) -> None:
        self.saved: list[Design] = []

    def save(self, design: Design) -> None:
        self.saved.append(design)

    def get(self, design_id):
        return None

    def list_recent(self, limit=50):
        return self.saved

    def set_favorite(self, variant_id, favorite):
        pass


@pytest.fixture
def parts(tmp_path: Path):
    editor, ledger, repo = Editor(), Ledger(), Repo()
    remover = Remover()
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        brand_kit=load_brand_kit(),
        background_remover=remover,
        edit_from_photo=EditFromPhoto({"openrouter": editor}, ledger=ledger, repository=repo),
        editors={"openrouter": editor},
        ledger=ledger,
        repository=repo,
    )
    return use_case, remover, editor, ledger, repo


def _decode(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).astype(int)


def _has(data: bytes, color, tol: int = 10) -> bool:
    return bool(np.any(np.all(np.abs(_decode(data) - color) <= tol, axis=-1)))


async def test_builds_every_default_format_from_one_photo_without_ai(parts) -> None:
    use_case, remover, editor, ledger, _ = parts

    result = await use_case(WebSetRequest(photo=_photo(), name="no-drama"))

    assert [a.profile_id for a in result.assets] == list(DEFAULT_WEB_FORMATS)
    assert remover.calls == 1
    assert editor.instructions == []
    assert all(a.report.ok for a in result.assets)
    assert all(_has(a.data, RED) for a in result.assets)
    ecommerce = result.assets[0]
    assert _decode(ecommerce.data)[3, 3].tolist() == [255, 255, 255]
    assert ledger.entries == [("stability", "remove-background", 0.05)]
    assert result.cost_usd == pytest.approx(0.05)
    assert result.lifestyle is None


async def test_stores_files_and_records_one_history_entry_per_format(parts) -> None:
    use_case, _, _, _, repo = parts

    result = await use_case(WebSetRequest(photo=_photo(), name="no-drama"))

    assert [d.profile_id for d in repo.saved] == list(DEFAULT_WEB_FORMATS)
    for design, asset in zip(repo.saved, result.assets, strict=True):
        [variant] = design.variants
        assert variant.image_path is not None
        assert variant.image_path.read_bytes() == asset.data
        assert str(variant.image_path) == result.files[asset.profile_id]
        assert variant.provider == "local"
        assert design.template_id == "web_set"
    assert repo.saved[0].variants[0].cost_usd == pytest.approx(0.05)  # remove-bg charged to ecommerce
    assert all(d.variants[0].cost_usd == 0 for d in repo.saved[1:])


async def test_lifestyle_scene_is_an_ai_edit_flagged_for_fidelity(parts) -> None:
    use_case, _, editor, ledger, repo = parts

    result = await use_case(WebSetRequest(photo=_photo(), lifestyle_scene="on a cafe counter"))

    [instruction] = editor.instructions
    assert "on a cafe counter" in instruction
    lifestyle = next(a for a in result.assets if a.profile_id == "lifestyle")
    assert lifestyle.report.ok
    assert AI_FIDELITY_WARNING in lifestyle.warnings
    assert result.lifestyle is not None
    assert [d.profile_id for d in repo.saved].count("lifestyle") == 1
    assert ("openrouter", "nano", 0.04) in ledger.entries
    # social formats still come from the cut-out: no fidelity warning there
    social = next(a for a in result.assets if a.profile_id == "story")
    assert AI_FIDELITY_WARNING not in social.warnings and _has(social.data, RED)


async def test_lifestyle_warnings_are_surfaced_in_the_set_result(tmp_path: Path) -> None:
    editor = Editor()
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        brand_kit=load_brand_kit(),
        background_remover=Remover(),
        edit_from_photo=EditFromPhoto({"openrouter": editor}, fidelity=lambda a, b: 0.47),
        editors={"openrouter": editor},
    )

    result = await use_case(WebSetRequest(photo=_photo(), lifestyle_scene="cafe"))

    lifestyle = next(a for a in result.assets if a.profile_id == "lifestyle")
    low_score = [w for w in lifestyle.warnings if "0.47" in w]
    assert low_score and "heuristic" in low_score[0]
    assert AI_FIDELITY_WARNING in result.warnings
    assert low_score[0] in result.warnings
    assert len(result.warnings) == len(set(result.warnings))


async def test_social_formats_can_use_the_lifestyle_scene_as_base(parts) -> None:
    use_case, *_ = parts

    result = await use_case(
        WebSetRequest(photo=_photo(), lifestyle_scene="cafe", social_base="lifestyle", formats=("story",))
    )

    story = next(a for a in result.assets if a.profile_id == "story")
    assert _has(story.data, SCENE)
    assert AI_FIDELITY_WARNING in story.warnings


async def test_overlay_goes_on_social_formats_only(parts) -> None:
    use_case, *_ = parts
    overlay = OverlayContent(headline="No drama, just coffee", price="$14.990", cta="Shop")

    result = await use_case(WebSetRequest(photo=_photo(), overlay=overlay))

    applied = {a.profile_id: a.overlay_applied for a in result.assets}
    assert applied == {
        "ecommerce": False,
        "ig_post_4x5": True,
        "ig_post_1x1": True,
        "story": True,
        "banner_hero": True,
    }


async def test_outpaint_uses_the_editor_per_format(parts) -> None:
    use_case, _, editor, _, _ = parts

    result = await use_case(
        WebSetRequest(
            photo=_photo(),
            social_base="lifestyle",
            lifestyle_scene="cafe",
            fill="outpaint",
            formats=("story",),
        )
    )

    assert len(editor.instructions) == 2  # lifestyle edit + outpaint
    story = next(a for a in result.assets if a.profile_id == "story")
    assert story.strategy == "outpaint"


async def test_without_background_remover_the_photo_is_used_with_a_warning(tmp_path: Path) -> None:
    use_case = BuildWebSet(load_profile_registry(), LocalFsStorage(tmp_path), brand_kit=load_brand_kit())

    result = await use_case(WebSetRequest(photo=_photo(), formats=("ecommerce", "story")))

    assert all(a.report.ok for a in result.assets)
    assert any("background remover" in w for w in result.warnings)


async def test_refuses_before_any_paid_call_when_over_budget(tmp_path: Path) -> None:
    remover, editor = Remover(), Editor()
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        brand_kit=load_brand_kit(),
        background_remover=remover,
        edit_from_photo=EditFromPhoto({"openrouter": editor}),
        ledger=Ledger(remaining=0.06),
    )

    with pytest.raises(BudgetExceededError):
        await use_case(WebSetRequest(photo=_photo(), lifestyle_scene="cafe"))
    assert remover.calls == 0 and editor.instructions == []


async def test_lifestyle_needs_a_scene_and_an_editor(parts, tmp_path: Path) -> None:
    use_case, *_ = parts
    with pytest.raises(ValueError, match="scene"):
        await use_case(WebSetRequest(photo=_photo(), formats=("lifestyle",)))

    no_editor = BuildWebSet(load_profile_registry(), LocalFsStorage(tmp_path), brand_kit=load_brand_kit())
    with pytest.raises(ValueError, match="editor"):
        await no_editor(WebSetRequest(photo=_photo(), lifestyle_scene="cafe"))


async def test_unknown_format_raises(parts) -> None:
    use_case, *_ = parts

    with pytest.raises(KeyError):
        await use_case(WebSetRequest(photo=_photo(), formats=("nope",)))


def test_estimate_prices_every_paid_step_before_running(parts) -> None:
    use_case, _, _, _, _ = parts

    plain = use_case.estimate(WebSetRequest(photo=b"", formats=["ecommerce", "story"]))
    with_scene = use_case.estimate(WebSetRequest(photo=b"", lifestyle_scene="cafe"))
    outpaint = use_case.estimate(
        WebSetRequest(
            photo=b"",
            formats=["ecommerce", "story", "ig_post_1x1"],
            fill="outpaint",
            social_base="lifestyle",
            lifestyle_scene="cafe",
        )
    )

    assert plain == pytest.approx(0.05)  # remove-background only
    assert with_scene == pytest.approx(0.05 + 0.052)
    # remove-bg (ecommerce) + lifestyle edit + 2 outpaints: ecommerce/lifestyle are never outpainted
    assert outpaint == pytest.approx(0.05 + 0.052 + 2 * 0.052)


def test_estimate_does_not_charge_outpaint_on_cutouts(parts) -> None:
    use_case, *_ = parts

    estimate = use_case.estimate(
        WebSetRequest(photo=b"", formats=["ecommerce", "story", "ig_post_1x1"], fill="outpaint")
    )

    assert estimate == pytest.approx(0.05)  # cut-outs are always placed on a solid background


def test_estimate_charges_outpaint_on_the_raw_photo_without_a_remover(tmp_path: Path) -> None:
    editor = Editor()
    use_case = BuildWebSet(load_profile_registry(), LocalFsStorage(tmp_path), editors={"openrouter": editor})

    estimate = use_case.estimate(WebSetRequest(photo=b"", formats=["story", "ig_post_1x1"], fill="outpaint"))

    assert estimate == pytest.approx(2 * 0.052)


async def test_background_removal_is_skipped_when_no_format_uses_the_cutout(parts) -> None:
    use_case, remover, _, ledger, repo = parts
    request = WebSetRequest(
        photo=_photo(), formats=("story",), lifestyle_scene="cafe", social_base="lifestyle"
    )

    assert use_case.estimate(request) == pytest.approx(0.052)
    result = await use_case(request)

    assert remover.calls == 0
    assert all(provider != "stability" for provider, _, _ in ledger.entries)
    assert result.cost_usd == pytest.approx(0.04)
    assert sum(d.total_cost_usd for d in repo.saved) == pytest.approx(result.cost_usd)


async def test_lifestyle_is_saved_once_to_history_with_its_cost(parts) -> None:
    use_case, _, _, _, repo = parts

    result = await use_case(WebSetRequest(photo=_photo(), formats=("ecommerce",), lifestyle_scene="cafe"))

    lifestyle = [d for d in repo.saved if d.profile_id == "lifestyle"]
    assert len(lifestyle) == 1
    assert lifestyle[0].total_cost_usd == pytest.approx(0.04)
    assert str(lifestyle[0].variants[0].image_path) == result.files["lifestyle"]
    assert sum(d.total_cost_usd for d in repo.saved) == pytest.approx(result.cost_usd)


async def test_a_failing_format_after_paid_steps_keeps_the_rest(parts, monkeypatch) -> None:
    from lookpress.web_media import web_set as module

    real = module.adapt_formats

    async def flaky(base, profiles, **kwargs):
        if profiles[0].id == "story":
            raise OSError("disk full")
        return await real(base, profiles, **kwargs)

    monkeypatch.setattr(module, "adapt_formats", flaky)
    use_case, *_ = parts

    result = await use_case(
        WebSetRequest(photo=_photo(), formats=("ecommerce", "story"), lifestyle_scene="cafe")
    )

    assert [a.profile_id for a in result.assets] == ["ecommerce", "lifestyle"]
    assert result.lifestyle is not None
    assert any("story" in w and "disk full" in w for w in result.warnings)


async def test_a_failing_lifestyle_render_still_records_the_paid_edit(parts, monkeypatch) -> None:
    from lookpress.web_media import web_set as module

    real = module.adapt_formats

    async def flaky(base, profiles, **kwargs):
        if profiles[0].id == "lifestyle":
            raise ValueError("bad image")
        return await real(base, profiles, **kwargs)

    monkeypatch.setattr(module, "adapt_formats", flaky)
    use_case, _, _, _, repo = parts

    result = await use_case(WebSetRequest(photo=_photo(), formats=("ecommerce",), lifestyle_scene="cafe"))

    assert [a.profile_id for a in result.assets] == ["ecommerce"]
    assert result.lifestyle is not None and result.lifestyle.design in repo.saved
    assert sum(d.total_cost_usd for d in repo.saved) == pytest.approx(result.cost_usd)


async def test_request_brand_kit_overrides_the_default_one(parts) -> None:
    use_case, _, _, _, _ = parts
    brand = load_brand_kit().model_copy(update={"colors": ["#0000FF", "#00FF00", "#FFFF00"]})

    result = await use_case(
        WebSetRequest(
            photo=_photo(), formats=["story"], overlay=OverlayContent(headline="Hola"), brand_kit=brand
        )
    )

    assert _has(result.assets[0].data, (255, 255, 0))  # the overridden light panel color


async def test_lifestyle_edit_asks_for_the_profile_aspect_ratio(parts) -> None:
    use_case, _, editor, _, _ = parts

    await use_case(WebSetRequest(photo=_photo(), formats=("lifestyle",), lifestyle_scene="cafe"))

    assert editor.aspect_ratios == ["4:3"]


async def test_a_slightly_off_lifestyle_image_is_cropped_not_banded(tmp_path: Path) -> None:
    editor = Editor(size=(1200, 1000))  # 6:5, a bit taller than the 4:3 profile
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        brand_kit=load_brand_kit(),
        background_remover=Remover(),
        edit_from_photo=EditFromPhoto({"openrouter": editor}),
        editors={"openrouter": editor},
    )

    result = await use_case(WebSetRequest(photo=_photo(), formats=("lifestyle",), lifestyle_scene="cafe"))

    [lifestyle] = result.assets
    pixels = _decode(lifestyle.data)
    # the scene covers the whole frame: no blurred side or top bands
    assert np.all(np.abs(pixels - SCENE) <= 10)
    assert lifestyle.strategy == "crop"


# --- on-model ------------------------------------------------------------------------------


async def test_on_model_is_an_ai_edit_at_4x5_flagged_and_saved_once(parts) -> None:
    use_case, remover, editor, ledger, repo = parts
    editor.size = (1080, 1350)

    result = await use_case(
        WebSetRequest(photo=_photo(), formats=(), on_model=True, model_description="a tall man")
    )

    [instruction] = editor.instructions
    assert "a tall man" in instruction and "white seamless" in instruction
    assert editor.aspect_ratios == ["4:5"]
    assert remover.calls == 0  # the edit starts from the real photo, not the cut-out
    [asset] = result.assets
    assert asset.profile_id == "on_model" and asset.report.ok
    assert AI_FIDELITY_WARNING in asset.warnings and AI_FIDELITY_WARNING in result.warnings
    assert result.on_model is not None and result.lifestyle is None
    assert ledger.entries == [("openrouter", "nano", 0.04)]
    [design] = repo.saved
    assert design.profile_id == "on_model"
    assert design.total_cost_usd == pytest.approx(0.04) == result.cost_usd
    assert design.variants[0].provider == "openrouter"
    assert str(design.variants[0].image_path) == result.files["on_model_front"]


async def test_on_model_uses_the_default_neutral_model(parts) -> None:
    use_case, _, editor, _, _ = parts

    await use_case(WebSetRequest(photo=_photo(), formats=("on_model",)))

    assert "an adult model" in editor.instructions[0]


async def test_on_model_never_gets_the_low_similarity_warning(tmp_path: Path) -> None:
    editor = Editor(size=(1080, 1350))
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        edit_from_photo=EditFromPhoto({"openrouter": editor}, fidelity=lambda a, b: 0.1),
        editors={"openrouter": editor},
    )

    result = await use_case(WebSetRequest(photo=_photo(), formats=(), on_model=True))

    assert AI_FIDELITY_WARNING in result.warnings
    assert not any("similarity" in w for w in result.warnings)
    assert any("not checked automatically" in w for w in result.warnings)


async def test_on_model_and_lifestyle_are_two_separate_edits(parts) -> None:
    use_case, _, editor, ledger, repo = parts

    result = await use_case(
        WebSetRequest(photo=_photo(), formats=("ecommerce",), lifestyle_scene="cafe", on_model=True)
    )

    assert [a.profile_id for a in result.assets] == ["ecommerce", "lifestyle", "on_model"]
    assert editor.aspect_ratios == ["4:3", "4:5"]
    assert [d.profile_id for d in repo.saved] == ["ecommerce", "lifestyle", "on_model"]
    assert sum(d.total_cost_usd for d in repo.saved) == pytest.approx(result.cost_usd)
    assert result.cost_usd == pytest.approx(0.05 + 2 * 0.04)
    assert len(ledger.entries) == 3


def test_estimate_prices_the_on_model_edit(parts) -> None:
    use_case, *_ = parts

    only = use_case.estimate(WebSetRequest(photo=b"", formats=(), on_model=True))
    both = use_case.estimate(WebSetRequest(photo=b"", formats=("ecommerce",), on_model=True))

    assert only == pytest.approx(0.052)
    assert both == pytest.approx(0.05 + 0.052)


async def test_on_model_needs_an_editor(tmp_path: Path) -> None:
    no_editor = BuildWebSet(load_profile_registry(), LocalFsStorage(tmp_path))

    with pytest.raises(ValueError, match="editor"):
        await no_editor(WebSetRequest(photo=_photo(), formats=(), on_model=True))


async def test_a_failing_on_model_render_still_records_the_paid_edit(parts, monkeypatch) -> None:
    from lookpress.web_media import web_set as module

    real = module.adapt_formats

    async def flaky(base, profiles, **kwargs):
        if profiles[0].id == "on_model":
            raise ValueError("bad image")
        return await real(base, profiles, **kwargs)

    monkeypatch.setattr(module, "adapt_formats", flaky)
    use_case, _, _, _, repo = parts

    result = await use_case(WebSetRequest(photo=_photo(), formats=("ecommerce",), on_model=True))

    assert [a.profile_id for a in result.assets] == ["ecommerce"]
    assert result.on_model is not None and result.on_model.design in repo.saved
    assert sum(d.total_cost_usd for d in repo.saved) == pytest.approx(result.cost_usd)


async def test_a_failing_on_model_edit_keeps_the_rest_of_the_set(tmp_path: Path) -> None:
    from lookpress.core.domain.generation import ProviderError

    class FailsOnModel(Editor):
        async def edit(self, image, instruction, **kwargs) -> GeneratedImage:
            if kwargs.get("aspect_ratio") == "4:5":
                raise ProviderError("openrouter", "nano", "HTTP 400", retryable=False)
            return await super().edit(image, instruction, **kwargs)

    editor, repo, remover = FailsOnModel(), Repo(), Remover()
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        background_remover=remover,
        edit_from_photo=EditFromPhoto({"openrouter": editor}),
        editors={"openrouter": editor},
        repository=repo,
    )

    result = await use_case(
        WebSetRequest(photo=_photo(), formats=("ecommerce",), lifestyle_scene="cafe", on_model=True)
    )

    assert [a.profile_id for a in result.assets] == ["ecommerce", "lifestyle"]
    assert result.on_model is None and result.lifestyle is not None
    [failure] = [w for w in result.warnings if w.startswith("on_model")]
    assert "ProviderError" in failure and "HTTP 400" in failure  # the original error is kept
    assert [d.profile_id for d in repo.saved] == ["ecommerce", "lifestyle"]
    assert result.cost_usd == pytest.approx(0.05 + 0.04)


async def test_an_over_budget_edit_becomes_a_warning(tmp_path: Path) -> None:
    class RefusingEdit:
        def estimate(self, provider, model_id):
            return 0.0

        async def __call__(self, request):
            raise BudgetExceededError(0.05, 0.01)

    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        background_remover=Remover(),
        edit_from_photo=RefusingEdit(),
    )

    result = await use_case(WebSetRequest(photo=_photo(), formats=("ecommerce",), on_model=True))

    assert [a.profile_id for a in result.assets] == ["ecommerce"]
    assert any(w.startswith("on_model") and "BudgetExceededError" in w for w in result.warnings)


async def test_a_failing_lifestyle_skips_the_social_formats_built_on_it(tmp_path: Path) -> None:
    from lookpress.core.domain.generation import ProviderError

    class Fails(Editor):
        async def edit(self, image, instruction, **kwargs) -> GeneratedImage:
            raise ProviderError("openrouter", "nano", "boom", retryable=False)

    editor = Fails()
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        background_remover=Remover(),
        edit_from_photo=EditFromPhoto({"openrouter": editor}),
        editors={"openrouter": editor},
    )

    result = await use_case(
        WebSetRequest(
            photo=_photo(), formats=("ecommerce", "story"), lifestyle_scene="cafe", social_base="lifestyle"
        )
    )

    assert [a.profile_id for a in result.assets] == ["ecommerce"]
    assert any(w.startswith("lifestyle") and "boom" in w for w in result.warnings)
    assert any(w.startswith("story") and "lifestyle" in w for w in result.warnings)
    assert not any("AssertionError" in w for w in result.warnings)


async def test_history_failures_are_warnings_and_keep_the_set(tmp_path: Path) -> None:
    class BrokenRepo(Repo):
        def save(self, design: Design) -> None:
            raise OSError("disk full")

    editor = Editor(size=(1080, 1350))
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        background_remover=Remover(),
        edit_from_photo=EditFromPhoto({"openrouter": editor}),
        editors={"openrouter": editor},
        repository=BrokenRepo(),
    )

    result = await use_case(WebSetRequest(photo=_photo(), formats=("ecommerce",), on_model=True))

    assert [a.profile_id for a in result.assets] == ["ecommerce", "on_model"]
    assert set(result.files) == {"ecommerce", "on_model_front"}
    history = [w for w in result.warnings if "history" in w]
    assert len(history) == 2 and all("disk full" in w for w in history)


async def test_an_unexported_edit_that_cannot_be_kept_in_history_is_a_warning(
    tmp_path: Path, monkeypatch
) -> None:
    from lookpress.web_media import web_set as module

    class BrokenRepo(Repo):
        def save(self, design: Design) -> None:
            raise OSError("db locked")

    real = module.adapt_formats

    async def flaky(base, profiles, **kwargs):
        if profiles[0].id == "on_model":
            raise ValueError("bad image")
        return await real(base, profiles, **kwargs)

    monkeypatch.setattr(module, "adapt_formats", flaky)
    editor = Editor(size=(1080, 1350))
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        edit_from_photo=EditFromPhoto({"openrouter": editor}),
        editors={"openrouter": editor},
        repository=BrokenRepo(),
    )

    result = await use_case(WebSetRequest(photo=_photo(), formats=(), on_model=True))

    assert result.assets == [] and result.on_model is not None
    assert any("bad image" in w for w in result.warnings)
    assert any("history" in w and "db locked" in w for w in result.warnings)


async def test_background_removal_and_ai_edits_run_concurrently(tmp_path: Path) -> None:
    import asyncio

    started: list[str] = []
    gate = asyncio.Event()

    class SlowRemover(Remover):
        async def remove_background(self, image: bytes) -> GeneratedImage:
            started.append("remove-bg")
            await asyncio.wait_for(gate.wait(), 1)
            return await super().remove_background(image)

    class GatedEditor(Editor):
        async def edit(self, image, instruction, **kwargs) -> GeneratedImage:
            started.append(kwargs.get("aspect_ratio"))
            if len(started) == 3:
                gate.set()
            await asyncio.wait_for(gate.wait(), 1)
            return await super().edit(image, instruction, **kwargs)

    editor = GatedEditor()
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        background_remover=SlowRemover(),
        edit_from_photo=EditFromPhoto({"openrouter": editor}),
        editors={"openrouter": editor},
    )

    result = await use_case(
        WebSetRequest(photo=_photo(), formats=("ecommerce",), lifestyle_scene="cafe", on_model=True)
    )

    assert sorted(started, key=str) == sorted(["remove-bg", "4:3", "4:5"], key=str)
    assert [a.profile_id for a in result.assets] == ["ecommerce", "lifestyle", "on_model"]


async def test_a_failing_cut_out_after_paid_edits_keeps_the_edits(tmp_path: Path) -> None:
    class BrokenRemover(Remover):
        async def remove_background(self, image: bytes) -> GeneratedImage:
            raise OSError("stability down")

    editor = Editor(size=(1080, 1350))
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        background_remover=BrokenRemover(),
        edit_from_photo=EditFromPhoto({"openrouter": editor}),
        editors={"openrouter": editor},
    )

    result = await use_case(WebSetRequest(photo=_photo(), formats=("ecommerce", "story"), on_model=True))

    assert [a.profile_id for a in result.assets] == ["on_model"]
    assert any("stability down" in w for w in result.warnings)
    assert any(w.startswith("ecommerce") for w in result.warnings)


async def test_on_model_scene_reaches_the_edit(parts) -> None:
    use_case, _, editor, _, _ = parts

    await use_case(
        WebSetRequest(
            photo=_photo(), formats=(), on_model=True, background_preset="custom", on_model_scene="grey loft"
        )
    )

    assert "grey loft" in editor.instructions[0]


# --- on-model poses ---------------------------------------------------------------------------


async def test_each_pose_is_its_own_concurrent_edit_file_and_history_entry(parts) -> None:
    from lookpress.web_media.on_model_poses import get_pose

    use_case, _, editor, ledger, repo = parts
    editor.size = (1080, 1350)

    result = await use_case(
        WebSetRequest(photo=_photo(), formats=(), on_model=True, poses=("hands_in_pockets", "three_quarter"))
    )

    keys = ["on_model_hands_in_pockets", "on_model_three_quarter"]
    assert [a.key for a in result.assets] == keys
    assert all(a.profile_id == "on_model" for a in result.assets)
    assert list(result.files) == keys
    assert all(key in Path(result.files[key]).name for key in keys)
    assert get_pose("hands_in_pockets").instruction in editor.instructions[0]
    assert get_pose("three_quarter").instruction in editor.instructions[1]
    assert editor.aspect_ratios == ["4:5", "4:5"]
    assert [str(d.variants[0].image_path) for d in repo.saved] == [result.files[k] for k in keys]
    assert len(ledger.entries) == 2 and result.cost_usd == pytest.approx(0.08)
    assert set(result.on_model_poses) == {"hands_in_pockets", "three_quarter"}


async def test_every_pose_uses_the_same_output_key_and_carries_its_pose(parts) -> None:
    use_case, _, _, _, _ = parts

    result = await use_case(
        WebSetRequest(photo=_photo(), formats=(), on_model=True, poses=("front", "walking"))
    )

    assert [a.key for a in result.assets] == ["on_model_front", "on_model_walking"]
    assert [a.pose for a in result.assets] == ["front", "walking"]
    assert list(result.on_model_poses) == ["front", "walking"]


async def test_front_and_back_poses_mix_in_one_set_each_with_its_own_view(parts) -> None:
    from lookpress.core.application.edit_from_photo import ON_MODEL_BACK_FRAMING, ON_MODEL_FRAMING
    from lookpress.web_media.on_model_poses import get_pose

    use_case, _, editor, _, _ = parts

    result = await use_case(
        WebSetRequest(
            photo=_photo(), formats=(), on_model=True, poses=("front", "back", "back_over_shoulder")
        )
    )

    assert [a.key for a in result.assets] == [
        "on_model_front",
        "on_model_back",
        "on_model_back_over_shoulder",
    ]
    assert list(result.on_model_poses) == ["front", "back", "back_over_shoulder"]
    front, back, over_shoulder = editor.instructions
    assert ON_MODEL_FRAMING in front and ON_MODEL_BACK_FRAMING not in front
    assert ON_MODEL_BACK_FRAMING in back and ON_MODEL_FRAMING not in back
    assert get_pose("back").instruction in back
    assert ON_MODEL_BACK_FRAMING in over_shoulder
    assert get_pose("back_over_shoulder").instruction in over_shoulder


def test_output_keys_and_poses_round_trip() -> None:
    from lookpress.web_media.web_set import on_model_key, pose_of_key

    assert on_model_key("front") == "on_model_front"
    assert pose_of_key("on_model_front") == "front"
    assert pose_of_key("on_model_hands_in_pockets") == "hands_in_pockets"
    assert pose_of_key(on_model_key("back_over_shoulder")) == "back_over_shoulder"
    assert pose_of_key("ecommerce") is None and pose_of_key("on_model") is None


def test_estimate_charges_one_edit_per_pose(parts) -> None:
    use_case, *_ = parts

    three = use_case.estimate(
        WebSetRequest(
            photo=b"", formats=(), on_model=True, poses=("front", "walking", "walking", "three_quarter")
        )
    )

    assert three == pytest.approx(3 * 0.052)


async def test_unknown_pose_is_refused_before_any_call(parts) -> None:
    use_case, remover, editor, _, _ = parts

    with pytest.raises(KeyError, match="pose"):
        await use_case(WebSetRequest(photo=_photo(), on_model=True, poses=("arms_crossed",)))

    assert remover.calls == 0 and editor.instructions == []


async def test_a_failing_pose_is_a_warning_and_keeps_the_other_poses(tmp_path: Path) -> None:
    from lookpress.core.domain.generation import ProviderError

    class FailsWalking(Editor):
        async def edit(self, image, instruction, **kwargs) -> GeneratedImage:
            if "mid-stride" in instruction:
                raise ProviderError("openrouter", "nano", "HTTP 500", retryable=False)
            return await super().edit(image, instruction, **kwargs)

    editor = FailsWalking(size=(1080, 1350))
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        edit_from_photo=EditFromPhoto({"openrouter": editor}),
        editors={"openrouter": editor},
    )

    result = await use_case(
        WebSetRequest(photo=_photo(), formats=(), on_model=True, poses=("walking", "front"))
    )

    assert [a.key for a in result.assets] == ["on_model_front"]
    assert any(w.startswith("on_model_walking") and "HTTP 500" in w for w in result.warnings)


# --- on-model backgrounds and grain -----------------------------------------------------------


async def test_the_background_preset_goes_into_every_pose_edit(parts) -> None:
    from lookpress.web_media.on_model_backgrounds import get_background

    use_case, _, editor, _, _ = parts

    await use_case(
        WebSetRequest(
            photo=_photo(),
            formats=(),
            on_model=True,
            poses=("front", "walking"),
            background_preset="cafe",
            on_model_scene="ignored unless custom",
        )
    )

    assert len(editor.instructions) == 2
    for instruction in editor.instructions:
        assert get_background("cafe").instruction in instruction
        assert "ignored unless custom" not in instruction


async def test_the_custom_preset_uses_the_free_text_scene(parts) -> None:
    use_case, _, editor, _, _ = parts

    await use_case(
        WebSetRequest(
            photo=_photo(), formats=(), on_model=True, background_preset="custom", on_model_scene="rooftop"
        )
    )

    assert "Set: rooftop." in editor.instructions[0]


async def test_unknown_background_is_refused_before_any_call(parts) -> None:
    use_case, remover, editor, _, _ = parts

    with pytest.raises(KeyError, match="background"):
        await use_case(WebSetRequest(photo=_photo(), on_model=True, background_preset="beach"))

    assert remover.calls == 0 and editor.instructions == []


async def test_film_grain_is_on_by_default_for_on_model_only(tmp_path: Path) -> None:
    async def run(film_grain: bool):
        editor = Editor(size=(1080, 1350))
        use_case = BuildWebSet(
            load_profile_registry(),
            LocalFsStorage(tmp_path / str(film_grain)),
            background_remover=Remover(),
            edit_from_photo=EditFromPhoto({"openrouter": editor}),
            editors={"openrouter": editor},
        )
        request = WebSetRequest(photo=_photo(), formats=("ecommerce",), on_model=True, film_grain=film_grain)
        return {a.key: _decode(a.data) for a in (await use_case(request)).assets}

    default = WebSetRequest(photo=b"").film_grain
    grained, plain = await run(True), await run(False)

    assert default is True
    assert grained["on_model_front"][..., 0].std() > plain["on_model_front"][..., 0].std() + 0.5
    assert abs(grained["on_model_front"].mean() - plain["on_model_front"].mean()) < 1
    assert np.array_equal(grained["ecommerce"], plain["ecommerce"])


async def test_film_grain_is_applied_to_the_final_canvas_at_export_size(tmp_path: Path, monkeypatch) -> None:
    from lookpress.web_media import adapt_formats as module

    real = module.add_film_grain
    sizes: list[tuple[int, int]] = []

    def spy(image: Image.Image, **kwargs) -> Image.Image:
        sizes.append(image.size)
        return real(image, **kwargs)

    monkeypatch.setattr(module, "add_film_grain", spy)
    editor = Editor(size=(270, 338))  # a small AI image, upscaled to the 1080x1350 profile
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        edit_from_photo=EditFromPhoto({"openrouter": editor}),
        editors={"openrouter": editor},
    )

    result = await use_case(WebSetRequest(photo=_photo(), formats=(), on_model=True))

    assert sizes == [(1080, 1350)]
    pixels = _decode(result.assets[0].data)[200:1100, 100:900]
    assert np.abs(np.diff(pixels[..., 1], axis=1)).mean() > 1.5  # per-pixel grain survives the export


async def test_film_grain_keeps_the_ai_image_color_profile(tmp_path: Path, monkeypatch) -> None:
    from lookpress.web_media import adapt_formats as module

    real = module.to_srgb
    seen: list[bool] = []

    def spy(image: Image.Image) -> Image.Image:
        seen.append(bool(image.info.get("icc_profile")))
        return real(image)

    class TaggedEditor(Editor):
        async def edit(self, image, instruction, **kwargs) -> GeneratedImage:
            await super().edit(image, instruction, **kwargs)
            buf = io.BytesIO()
            Image.new("RGB", self.size, SCENE).save(buf, format="PNG", icc_profile=b"fake-p3-profile")
            return GeneratedImage(buf.getvalue(), "image/png", "openrouter", "nano", 0.04, 9)

    monkeypatch.setattr(module, "to_srgb", spy)
    editor = TaggedEditor(size=(1080, 1350))
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        edit_from_photo=EditFromPhoto({"openrouter": editor}),
        editors={"openrouter": editor},
    )

    await use_case(WebSetRequest(photo=_photo(), formats=(), on_model=True, film_grain=True))

    assert seen and seen[0]  # the AI image still carries its profile when it is converted


async def test_on_model_fields_are_not_validated_when_on_model_is_off(parts) -> None:
    use_case, remover, _, _, _ = parts

    result = await use_case(
        WebSetRequest(
            photo=_photo(), formats=("ecommerce",), poses=("arms_crossed",), background_preset="beach"
        )
    )

    assert [a.key for a in result.assets] == ["ecommerce"] and remover.calls == 1


async def test_ai_edits_are_capped_in_concurrency(tmp_path: Path) -> None:
    import asyncio

    in_flight, peak = 0, 0

    class Tracking(Editor):
        async def edit(self, image, instruction, **kwargs) -> GeneratedImage:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return await super().edit(image, instruction, **kwargs)

    editor = Tracking(size=(1080, 1350))
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        edit_from_photo=EditFromPhoto({"openrouter": editor}),
        editors={"openrouter": editor},
        max_concurrent_edits=2,
    )
    poses = ("front", "walking", "three_quarter", "hands_in_pockets", "one_hand_in_pocket")

    result = await use_case(WebSetRequest(photo=_photo(), formats=(), on_model=True, poses=poses))

    assert len(result.assets) == 5 and peak == 2


def test_the_default_edit_concurrency_is_three(tmp_path: Path) -> None:
    from lookpress.web_media.web_set import DEFAULT_MAX_CONCURRENT_EDITS

    assert DEFAULT_MAX_CONCURRENT_EDITS == 3


async def test_cancellation_keeps_the_paid_edits_and_leaves_no_task_running(tmp_path: Path) -> None:
    import asyncio

    class SlowRemover(Remover):
        cancelled = False

        async def remove_background(self, image: bytes) -> GeneratedImage:
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                SlowRemover.cancelled = True
                raise
            return await super().remove_background(image)

    class CancelsWalking(Editor):
        async def edit(self, image, instruction, **kwargs) -> GeneratedImage:
            if "mid-stride" in instruction:
                await asyncio.sleep(0.02)
                raise asyncio.CancelledError
            return await super().edit(image, instruction, **kwargs)

    editor, repo = CancelsWalking(size=(1080, 1350)), Repo()
    use_case = BuildWebSet(
        load_profile_registry(),
        LocalFsStorage(tmp_path),
        background_remover=SlowRemover(),
        edit_from_photo=EditFromPhoto({"openrouter": editor}),
        editors={"openrouter": editor},
        repository=repo,
    )
    request = WebSetRequest(photo=_photo(), formats=("ecommerce",), on_model=True, poses=("front", "walking"))

    with pytest.raises(asyncio.CancelledError):
        await use_case(request)

    assert SlowRemover.cancelled  # the cut-out was not left running
    assert [d.profile_id for d in repo.saved] == ["on_model"]  # the paid front edit is in history
