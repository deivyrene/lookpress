# Lookpress

**Open-source, local-first image studio for apparel brands, DTF print shops, and indie makers.**

Prepare print-ready DTF transfers, pack 300 DPI gang sheets, and generate e-commerce, social, and on-model apparel photography — using your own API keys (BYOK), with **no monthly subscriptions** and built-in daily spend guardrails.

---

## Features

### 1. Print Prep (DTF, Sublimation & Screen Print)
- **Upload your own artwork** (PNG, JPG, WebP) or generate concepts from text with multi-model comparison.
- **Garment placement & effective DPI check:** pick Full Front (28 cm), Full Back (30 cm), Left Chest (9 cm), Sleeve (8 cm), or custom width in cm and see effective DPI at 300 DPI before printing.
- **Automated print pipeline:** serverless background removal (`fal-ai/birefnet/v2` or Stability fallback), 4× AI upscaling (`fal-ai/esrgan`), **edge color decontamination** to prevent halos on dark garments, alpha hardening, stray speck removal, and strict 300 DPI RGBA validation.
- **Local garment mockups:** deterministic Pillow previews on white, black, and red tees (and mugs for sublimation).

### 2. DTF Gang Sheet Builder *(100% local, $0 API cost)*
- Pack multiple transparent PNG artworks onto standard **58 cm / 60 cm DTF rolls** or **A3 / A4 desktop transfer sheets** at **300 DPI**.
- Automatic shelf packing with 90° rotation, multi-sheet overflow handling, **film utilization %**, and **estimated cost per print**.

### 3. Web, Social & On-Model Product Photography
- **True-to-photo e-commerce & social sets:** 2000×2000 white-background e-commerce shots, Instagram 4:5 & 1:1 posts, 9:16 Stories/Reels, and 1920×600 hero banners composed locally from your real garment photo.
- **On-model photography:** curated front & back poses, studio/editorial backgrounds, subtle film grain, and print-fidelity warnings.
- **Brand Kit:** customize your brand colors, fonts, tone, and logo directly in the UI with live overlay previews.
- **Marketing CLI & real-print compositing (`lookpress-marketing`):** generate editorial campaign shots and composite your **exact original print** back onto the garment's body axis so small text and logos never warp.

### 4. Cost Transparency & Local History
- Live cost estimates before every paid generation or edit.
- Hard daily spending cap (`DAILY_BUDGET_USD`, default `$5.00`) tracked in local SQLite (`data/studio.db`).
- Browsable gallery with favorites and full generation history.

---

## Quick Start

### Option A — One-click launcher (macOS / Windows)
1. Clone or download this repository.
2. **macOS:** double-click `start.command` (installs `uv` if needed, creates `.env`, and opens `http://127.0.0.1:7860`).
   **Windows:** double-click `start.bat`.

### Option B — Command line (`uv`)
Requires Python `3.12` or `3.13` and [`uv`](https://docs.astral.sh/uv/).

```bash
cp .env.example .env   # add FAL_KEY and/or OPENROUTER_API_KEY
uv sync
uv run lookpress       # opens http://127.0.0.1:7860
```

### Option C — Docker
```bash
cp .env.example .env
docker compose up --build
```

> **Tip:** You can launch Lookpress with **zero API keys** to use the local **Gang Sheet** builder, **Brand Kit**, and local e-commerce/social framing right away.

---

## API Keys & Estimated Costs

Configure only the providers you need in `.env` (see [`.env.example`](.env.example)):

| Key | Enables | Typical Cost |
|---|---|---|
| `FAL_KEY` *(recommended)* | DTF background removal (`BiRefNet v2`), 4× upscaling (`Real-ESRGAN`), marketing campaign edits (`Nano Banana Pro`), fast generation | ~$0.01 bg removal · ~$0.02 upscale · ~$0.15 campaign edit |
| `OPENROUTER_API_KEY` | Multi-model text-to-image (Gemini Nano Banana, Flux, GPT Image, Qwen, Recraft Vector) & on-model/lifestyle edits | ~$0.03–$0.10 / image |
| `STABILITY_API_KEY` | Optional fallback for background removal & upscaling | ~$0.05 bg removal · ~$0.02–$0.40 upscale |
| `XAI_API_KEY` | Optional direct xAI Grok image generation | ~$0.02 / image |

All prices are configurable in [`src/lookpress/prices.yaml`](src/lookpress/prices.yaml).

---

## Marketing CLI (`lookpress-marketing`)

Generate editorial campaign images from real product photos on `fal.ai` (`FAL_KEY`) and composite your exact print back onto the garment:

```bash
uv run lookpress-marketing presets
uv run lookpress-marketing shot --preset editorial_warm --image tee.png \
    --param subject="two friends at an outdoor cafe" --aspect 16:9 --out out/hero.png
uv run lookpress-marketing blank --image out/hero.png --out out/hero-plain.png
uv run lookpress-marketing extract --photo tee.png --region 560,610,880,1130 --out art.png
uv run lookpress-marketing composite --base out/hero-plain.png --art art.png \
    --collar 542,818 --waist 567,1650 --garment-width 555 --out out/hero-print.png
uv run lookpress-marketing export --image out/hero-print.png --aspect 16:9 --out hero.webp
```

---

## Development

```bash
uv run pytest                                  # unit + integration tests (paid `live` tests excluded)
uv run ruff check . && uv run ruff format --check .
```

### Architecture (Hexagonal)

| Path | Role |
|---|---|
| `src/lookpress/core/domain` | Pure entities and rules (no I/O) |
| `src/lookpress/core/application` | Use cases and ports |
| `src/lookpress/printing` | Print profiles, placement/DPI checks, DTF pipeline, mockups, gang sheet packer |
| `src/lookpress/web_media` | Web/social profiles, overlays, on-model poses/backgrounds, print compositing, marketing presets |
| `src/lookpress/infrastructure` | Adapters: providers (`fal`, `openrouter`, `stability`, `xai`), local storage, SQLite persistence |
| `src/lookpress/app_factory.py` | Composition root: builds adapters from settings and wires use cases |
| `src/lookpress/ui` | Gradio web UI and marketing CLI (replaceable driving adapters) |

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on adding profiles, providers, or pull requests.

---

## License

[MIT](LICENSE)
