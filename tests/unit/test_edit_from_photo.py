from datetime import date

import pytest

from lookpress.core.application.edit_from_photo import (
    AI_FIDELITY_WARNING,
    DEFAULT_MODEL_DESCRIPTION,
    NO_INVENTED_BRANDING_CLAUSE,
    ON_MODEL_BACK_FRAMING,
    ON_MODEL_BACK_PRINT_CLAUSE,
    ON_MODEL_DEFAULT_BACK_POSE,
    ON_MODEL_DEFAULT_POSE,
    ON_MODEL_FRAMING,
    ON_MODEL_GARMENT_CLAUSE,
    ON_MODEL_PRINT_CLAUSE,
    PRESERVE_PRODUCT_CLAUSE,
    EditFromPhoto,
    EditMode,
    OnModelView,
    PhotoEditRequest,
    build_edit_instruction,
)
from lookpress.core.application.generate_variants import BudgetExceededError, RetryPolicy
from lookpress.core.domain import BrandKit, Design
from lookpress.core.domain.generation import GeneratedImage, ProviderError
from lookpress.infrastructure.brand_kit_loader import load_brand_kit


class FakeEditor:
    provider = "openrouter"

    def __init__(self, *, cost: float | None = 0.04, failures: list[ProviderError] | None = None) -> None:
        self.calls: list[tuple[bytes, str, str | None, str]] = []
        self._cost = cost
        self._failures = list(failures or [])

    async def edit(
        self, image, instruction, *, model_id=None, media_type="image/png", aspect_ratio=None
    ) -> GeneratedImage:
        self.calls.append((image, instruction, model_id, media_type))
        if self._failures:
            raise self._failures.pop(0)
        return GeneratedImage(b"edited", "image/jpeg", "openrouter", model_id or "nano", self._cost, 19.0)

    def estimate_cost(self, model_id: str, n: int = 1) -> float | None:
        return 0.052 * n


class Ledger:
    def __init__(self, remaining: float = 5.0) -> None:
        self.entries: list[tuple[str, str, float]] = []
        self._remaining = remaining

    def record(self, *, provider: str, model_id: str, cost_usd: float) -> None:
        self.entries.append((provider, model_id, cost_usd))

    def spent_on(self, day: date) -> float:
        return sum(e[2] for e in self.entries)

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


async def _no_sleep(_: float) -> None:
    return None


def _use_case(editor: FakeEditor, **kwargs) -> EditFromPhoto:
    return EditFromPhoto({"openrouter": editor}, sleep=_no_sleep, **kwargs)


@pytest.mark.parametrize("mode", [m for m in EditMode if m is not EditMode.ON_MODEL])
def test_every_instruction_demands_a_pixel_faithful_product(mode: EditMode) -> None:
    instruction = build_edit_instruction(mode, "on a wooden cafe table")

    assert PRESERVE_PRODUCT_CLAUSE in instruction
    assert "logo" in instruction and "print" in instruction


def test_lifestyle_instruction_includes_scene_and_brand_tone() -> None:
    brand = BrandKit(name="Acme Apparel", colors=["#3B2A20"], tone="playful, coffee & cats")

    instruction = build_edit_instruction(EditMode.LIFESTYLE, "folded on a cafe counter", brand_kit=brand)

    assert "folded on a cafe counter" in instruction
    assert "playful, coffee & cats" in instruction


@pytest.mark.parametrize("mode", list(EditMode))
def test_instruction_forbids_invented_text_labels_and_branded_props(mode: EditMode) -> None:
    instruction = build_edit_instruction(mode, "next to a coffee cup", brand_kit=load_brand_kit()).lower()

    for banned in ("text", "label", "tag", "logo", "graphic"):
        assert banned in instruction
    assert "not in the input photo" in instruction
    assert "neck label" in instruction or "collar" in instruction
    assert "props" in instruction and "unbranded" in instruction and "plain" in instruction


def test_on_model_instruction_lets_the_garment_drape_but_keeps_print_and_logo() -> None:
    instruction = build_edit_instruction(EditMode.ON_MODEL, "")

    # a worn tee cannot keep the flat photo's cut and folds: that clause would fight the pose
    assert PRESERVE_PRODUCT_CLAUSE not in instruction
    assert ON_MODEL_GARMENT_CLAUSE in instruction
    assert ON_MODEL_PRINT_CLAUSE in instruction
    assert NO_INVENTED_BRANDING_CLAUSE in instruction
    for detail in ("color", "neckline", "folds", "spelling", "proportions", "position", "collar"):
        assert detail in instruction
    assert DEFAULT_MODEL_DESCRIPTION in instruction


def test_on_model_defaults_to_a_faceless_white_studio_catalog_shot() -> None:
    instruction = build_edit_instruction(EditMode.ON_MODEL, "  ")

    assert "chin down to the mid-thigh" in instruction
    assert "no mouth, lips" in instruction
    assert "white seamless" in instruction and "contact shadow" in instruction
    assert "one single photograph" in instruction  # light and shadows match: never a composite


def test_on_model_never_relocates_a_logo_the_wearer_hides() -> None:
    instruction = build_edit_instruction(EditMode.ON_MODEL, "")

    assert "Never move the logo" in instruction and "inside back of the neck" in instruction


def test_on_model_uses_the_model_description_and_the_extra_scene() -> None:
    instruction = build_edit_instruction(
        EditMode.ON_MODEL,
        "light grey seamless backdrop",
        model_description="a young woman with medium build",
    )

    assert "a young woman with medium build" in instruction
    assert "light grey seamless backdrop" in instruction
    assert "white seamless" not in instruction
    assert "chin down to the mid-thigh" in instruction  # the crop stays faceless by default


async def test_on_model_edits_skip_the_print_similarity_heuristic() -> None:
    scored: list[bytes] = []

    def scorer(original: bytes, edited: bytes) -> float:
        scored.append(edited)
        return 0.1

    request = PhotoEditRequest(photo=b"p", mode=EditMode.ON_MODEL, model_description="a man")
    editor = FakeEditor()

    result = await _use_case(editor, fidelity=scorer)(request)

    assert scored == []
    assert result.fidelity_score is None
    assert result.warnings[0] == AI_FIDELITY_WARNING
    assert any("print fidelity not checked automatically for on-model photos" in w for w in result.warnings)
    assert "a man" in editor.calls[0][1]


def test_only_on_model_skips_the_print_similarity_check() -> None:
    assert [m for m in EditMode if not m.checks_print_similarity] == [EditMode.ON_MODEL]


def test_on_model_description_is_its_own_sentence_and_never_changes_the_framing() -> None:
    instruction = build_edit_instruction(
        EditMode.ON_MODEL, "", model_description="mujer adulta sonriente, pelo rojo."
    )

    assert "The model: mujer adulta sonriente, pelo rojo." in instruction
    assert "photography of mujer" not in instruction
    assert "chin down to the mid-thigh" in instruction and "no mouth, lips" in instruction
    assert "whatever the model description says" in instruction


def test_on_model_defaults_to_the_front_pose() -> None:
    instruction = build_edit_instruction(EditMode.ON_MODEL, "")

    assert f"Pose: {ON_MODEL_DEFAULT_POSE}." in instruction


def test_on_model_pose_replaces_the_default_but_keeps_the_crop_and_a_clear_print() -> None:
    instruction = build_edit_instruction(EditMode.ON_MODEL, "", pose="Walking towards the camera mid-stride.")

    assert "Pose: Walking towards the camera mid-stride." in instruction
    assert ON_MODEL_DEFAULT_POSE not in instruction
    assert "chin down to the mid-thigh" in instruction
    assert "arms, hands and hair never cover the print or the logo" in instruction


def test_on_model_is_a_front_view_by_default() -> None:
    instruction = build_edit_instruction(EditMode.ON_MODEL, "")

    assert instruction == build_edit_instruction(EditMode.ON_MODEL, "", view=OnModelView.FRONT)
    assert ON_MODEL_FRAMING in instruction and ON_MODEL_PRINT_CLAUSE in instruction
    assert ON_MODEL_BACK_FRAMING not in instruction and ON_MODEL_BACK_PRINT_CLAUSE not in instruction


def test_a_back_view_is_shot_from_behind_with_the_back_print_and_nothing_invented_on_the_front() -> None:
    instruction = build_edit_instruction(EditMode.ON_MODEL, "", view=OnModelView.BACK)

    assert ON_MODEL_BACK_FRAMING in instruction
    assert "camera behind the model" in instruction
    assert "nape" in instruction and "mid-thigh" in instruction
    assert "face is never visible" in instruction
    assert f"Pose: {ON_MODEL_DEFAULT_BACK_POSE}." in instruction
    assert ON_MODEL_BACK_PRINT_CLAUSE in instruction
    assert "on the back of the garment" in instruction
    assert "do not invent any print, text or logo on the front" in instruction
    assert ON_MODEL_GARMENT_CLAUSE in instruction and NO_INVENTED_BRANDING_CLAUSE in instruction
    # Nothing of the front-view framing or chest print leaks into a back view.
    for front_only in (
        ON_MODEL_FRAMING,
        ON_MODEL_PRINT_CLAUSE,
        "chin",
        "on the chest",
        ON_MODEL_DEFAULT_POSE,
    ):
        assert front_only not in instruction, front_only


def test_a_back_view_keeps_its_framing_whatever_the_pose_or_model() -> None:
    instruction = build_edit_instruction(
        EditMode.ON_MODEL,
        "rooftop",
        model_description="mujer adulta, pelo largo",
        pose="Back to the camera, head turned over one shoulder.",
        view=OnModelView.BACK,
    )

    assert "Pose: Back to the camera, head turned over one shoulder." in instruction
    assert ON_MODEL_DEFAULT_BACK_POSE not in instruction
    assert ON_MODEL_BACK_FRAMING in instruction and "Set: rooftop." in instruction
    assert "hair never cover" in instruction


async def test_the_requested_view_reaches_the_editor() -> None:
    editor = FakeEditor()
    request = PhotoEditRequest(photo=b"p", mode=EditMode.ON_MODEL, view=OnModelView.BACK)

    result = await _use_case(editor)(request)

    assert ON_MODEL_BACK_FRAMING in editor.calls[0][1] == result.instruction


async def test_the_requested_pose_reaches_the_editor() -> None:
    editor = FakeEditor()
    request = PhotoEditRequest(photo=b"p", mode=EditMode.ON_MODEL, pose="Hands in the pockets")

    await _use_case(editor)(request)

    assert "Pose: Hands in the pockets." in editor.calls[0][1]


def test_background_instruction_has_a_neutral_default_scene() -> None:
    assert "neutral" in build_edit_instruction(EditMode.BACKGROUND, "")


def test_lifestyle_requires_a_scene() -> None:
    with pytest.raises(ValueError):
        build_edit_instruction(EditMode.LIFESTYLE, "  ")


async def test_edits_with_the_preserving_instruction_and_flags_fidelity() -> None:
    editor = FakeEditor()
    request = PhotoEditRequest(photo=b"photo", mode=EditMode.LIFESTYLE, scene="on a cafe table")

    result = await _use_case(editor)(request)

    [(image, instruction, _model_id, _media_type)] = editor.calls
    assert image == b"photo"
    assert PRESERVE_PRODUCT_CLAUSE in instruction
    assert result.instruction == instruction
    assert result.image.data == b"edited"
    assert AI_FIDELITY_WARNING in result.warnings
    assert result.fidelity_score is None


async def test_low_print_similarity_adds_a_specific_warning() -> None:
    request = PhotoEditRequest(photo=b"photo", mode=EditMode.LIFESTYLE, scene="cafe")
    scores: list[tuple[bytes, bytes]] = []

    def scorer(original: bytes, edited: bytes) -> float:
        scores.append((original, edited))
        return 0.31

    result = await _use_case(FakeEditor(), fidelity=scorer, fidelity_threshold=0.55)(request)

    assert scores == [(b"photo", b"edited")]
    assert result.fidelity_score == pytest.approx(0.31)
    assert any("0.31" in w and "print" in w for w in result.warnings)
    # the score is a heuristic: it also drops when the AI rotates or rescales the garment
    assert any("heuristic" in w and "0.31" in w for w in result.warnings)


async def test_high_print_similarity_keeps_only_the_generic_warning() -> None:
    request = PhotoEditRequest(photo=b"photo", mode=EditMode.RELIGHT)

    result = await _use_case(FakeEditor(), fidelity=lambda a, b: 0.9)(request)

    assert result.warnings == [AI_FIDELITY_WARNING]


async def test_a_failing_scorer_never_sinks_the_edit() -> None:
    def broken(original: bytes, edited: bytes) -> float:
        raise OSError("cannot decode")

    result = await _use_case(FakeEditor(), fidelity=broken)(
        PhotoEditRequest(photo=b"p", mode=EditMode.RELIGHT)
    )

    assert result.fidelity_score is None
    assert any("could not" in w for w in result.warnings)


async def test_records_cost_and_saves_history() -> None:
    ledger, repo = Ledger(), Repo()
    request = PhotoEditRequest(
        photo=b"photo", mode=EditMode.BACKGROUND, model_id="google/x", profile_id="lifestyle"
    )

    result = await _use_case(FakeEditor(cost=0.04), ledger=ledger, repository=repo)(request)

    assert ledger.entries == [("openrouter", "google/x", 0.04)]
    [design] = repo.saved
    assert design is result.design
    assert design.profile_id == "lifestyle"
    assert design.prompt == result.instruction
    [variant] = design.variants
    assert variant.image_bytes == b"edited"
    assert variant.media_type == "image/jpeg"
    assert variant.cost_usd == 0.04


async def test_a_caller_that_records_the_result_itself_can_skip_history() -> None:
    ledger, repo = Ledger(), Repo()
    request = PhotoEditRequest(photo=b"p", mode=EditMode.RELIGHT, save_to_history=False)

    result = await _use_case(FakeEditor(cost=0.04), ledger=ledger, repository=repo)(request)

    assert repo.saved == []
    assert result.design.total_cost_usd == 0.04
    assert ledger.entries  # the paid call is still charged


async def test_unreported_cost_falls_back_to_the_estimate() -> None:
    ledger = Ledger()

    await _use_case(FakeEditor(cost=None), ledger=ledger)(PhotoEditRequest(photo=b"p", mode=EditMode.RELIGHT))

    assert ledger.entries[0][2] == pytest.approx(0.052)


async def test_refuses_when_the_budget_is_exhausted() -> None:
    editor = FakeEditor()

    with pytest.raises(BudgetExceededError):
        await _use_case(editor, ledger=Ledger(remaining=0.01))(
            PhotoEditRequest(photo=b"p", mode=EditMode.RELIGHT)
        )
    assert editor.calls == []


async def test_retries_transient_provider_errors() -> None:
    editor = FakeEditor(failures=[ProviderError("openrouter", "m", "HTTP 503", retryable=True)])

    result = await _use_case(editor, retry=RetryPolicy(max_attempts=2))(
        PhotoEditRequest(photo=b"p", mode=EditMode.RELIGHT)
    )

    assert len(editor.calls) == 2
    assert result.image.data == b"edited"


async def test_permanent_provider_errors_propagate() -> None:
    editor = FakeEditor(failures=[ProviderError("openrouter", "m", "HTTP 400", retryable=False)])

    with pytest.raises(ProviderError):
        await _use_case(editor)(PhotoEditRequest(photo=b"p", mode=EditMode.RELIGHT))
    assert len(editor.calls) == 1


async def test_unknown_provider_raises() -> None:
    with pytest.raises(KeyError):
        await _use_case(FakeEditor())(PhotoEditRequest(photo=b"p", mode=EditMode.RELIGHT, provider="nope"))


async def test_the_requested_aspect_ratio_reaches_the_editor() -> None:
    seen: list[str | None] = []

    class AspectEditor(FakeEditor):
        async def edit(self, image, instruction, *, model_id=None, media_type="image/png", aspect_ratio=None):
            seen.append(aspect_ratio)
            return await super().edit(image, instruction, model_id=model_id, media_type=media_type)

    await _use_case(AspectEditor())(
        PhotoEditRequest(photo=b"p", mode=EditMode.LIFESTYLE, scene="cafe", aspect_ratio="4:3")
    )

    assert seen == ["4:3"]
