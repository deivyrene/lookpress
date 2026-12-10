from pathlib import Path

import pytest
from pydantic import ValidationError

from lookpress.core.domain import Design, Variant


def _variant(cost: float | None = 0.05, **kw: object) -> Variant:
    return Variant(
        model_id="m", provider="openrouter", image_bytes=b"png", cost_usd=cost, latency_s=1.0, **kw
    )


def test_variant_requires_bytes_or_path() -> None:
    with pytest.raises(ValidationError):
        Variant(model_id="m", provider="p", latency_s=1.0)

    assert Variant(model_id="m", provider="p", image_path=Path("a.png"), latency_s=1.0).image_path


def test_variant_repr_does_not_dump_image_bytes() -> None:
    variant = Variant(model_id="m", provider="p", image_bytes=b"rawpixelpayload", latency_s=1.0)

    assert "rawpixelpayload" not in repr(variant)


def test_variants_have_unique_ids_and_toggle_favorite() -> None:
    a, b = _variant(), _variant()
    assert a.id != b.id

    assert a.toggle_favorite().favorite is True
    assert a.favorite is False


def test_design_aggregates_cost_and_favorites() -> None:
    fav = _variant(0.1, favorite=True)
    design = Design(prompt="p", variants=[fav, _variant(0.05), _variant(None)])

    assert design.total_cost_usd == pytest.approx(0.15)
    assert design.favorites == [fav]
