# Contributing to Lookpress

Thank you for helping make **Lookpress** better for apparel makers, DTF print shops, and developers.

## Development setup

Requires Python `3.12` or `3.13` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Tests marked with `@pytest.mark.live` call paid external APIs and are excluded by default (`addopts = "-m 'not live'"`). Never require real API keys in unit or integration tests — mock HTTP calls with `respx` or use fake port implementations.

## Architecture overview

Lookpress follows a hexagonal (ports & adapters) layout:

- `src/lookpress/core/domain/` — Pure entities and rules (no I/O).
- `src/lookpress/core/application/` — Use cases and application logic.
- `src/lookpress/core/ports.py` — Protocols for providers, storage, persistence, and cost ledger.
- `src/lookpress/printing/` — DTF/sublimation/screen-print pipeline, placement checks, mockups, and gang sheet packer.
- `src/lookpress/web_media/` — E-commerce cutouts, social overlays, on-model photography, print compositing, and marketing presets.
- `src/lookpress/infrastructure/` — Provider adapters (`fal`, `openrouter`, `stability`, `xai`), local filesystem storage, and SQLite persistence.
- `src/lookpress/ui/` — Driving adapters (Gradio web UI and marketing CLI).

## Common ways to contribute

1. **Add a print or web profile:** drop a validated YAML file in `src/lookpress/printing/profiles/` or `src/lookpress/web_media/profiles/`.
2. **Add a DTF roll/sheet profile:** add a `RollProfile` preset in `src/lookpress/printing/gang_sheet.py`.
3. **Add a new provider adapter:** implement the relevant protocol from `core/ports.py` under `infrastructure/providers/`, add prices to `prices.yaml`, and write `respx`-mocked unit tests.
4. **Improve print quality:** edge decontamination, halftone/knockout helpers, or silhouette gang sheet nesting.

## Pull requests

- Keep PRs focused and include unit tests for new behavior.
- Ensure `uv run pytest`, `uv run ruff check .`, and `uv run ruff format --check .` all pass.
- Write all code, UI labels, docs, and commit messages in clear English.
