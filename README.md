# AI Models Catalog (`en` + `uk`)

Static, zero-backend JSON + SVG catalog of **3,700 deduplicated AI models** (cloud APIs, open-weight local models, and hybrid cloud/on-device systems) with bilingual **English (`en`) & Ukrainian (`uk`)** descriptions, live API pricing, 23 task categories, approximate `±` PC hardware requirements, and verified **company + model-family SVG logos**.

Designed for instant hosting on **GitHub Pages** and global CDN delivery via **jsDelivr** — no database, no server, zero `pip install` dependencies.

---

## Можливості / Возможности / Highlights

- **Bilingual (`en` + `uk`)**: кожна модель, категорія, фільтр, провайдер та рівень заліза мають чисті англійські й українські назви та описи.
- **23 канонічні категорії**: LLM, Reasoning, Coding, Multimodal VLM, Image Generation & Editing, Video Generation, TTS, STT, Music/Audio, Realtime Voice, Audio Classification, Embeddings, Rerank, Translation, OCR/Documents, Text Classification, Object Detection, Segmentation, Depth, 3D Generation, Moderation/Safety, Search & Agents.
- **Cloud + Local + Hybrid**: об'єднано живі дані з **OpenRouter**, **LiteLLM**, **models.dev**, **Hugging Face** (із розумною дедуплікацією GGUF/MLX/ONNX/ComfyUI репаків) та кураторські моделі (Midjourney, Suno, Udio, Kling, Runway, Apple Intelligence, Gemini Nano тощо).
- **Приблизні вимоги до ПК (`±` Hardware Tiers)**: 8 рівнів від `cloud_only` і `cpu_friendly` до `gpu_24gb` та `server_80gb_plus`, включно з оцінкою VRAM для `FP16 / Q8 / Q4 / IQ4`, Apple Silicon RAM та MoE CPU offload.
- **Подвійні SVG-логотипи (компанія + модель)**: 480+ перевірених локальних `.svg` файлів із `@lobehub/icons-static-svg`, `models.dev` та `simple-icons`, з прапорцем `monochrome_dark` для коректної інверсії в темній темі.
- **Повністю статичний бандл**: оптимізований `data/catalog.index.json` (< 500 KB gzip) для миттєвої фільтрації прямо у браузері.

---

## Repository Structure

```text
ai-models-catalog/
├── data/
│   ├── manifest.json              # Totals, counts, timestamps, file map, icon CDN base
│   ├── filters.json               # Complete bilingual (en + uk) UI filter dictionaries
│   ├── providers.json             # All AI companies, labs & orgs with logos & descriptions
│   ├── catalog.index.json         # Compact index for instant frontend search/filter/sort
│   ├── catalog.full.json          # Complete master JSON with full nested metadata
│   ├── by-category/<cat>.json     # Split full records for all 23 canonical categories
│   └── by-provider/<prov>.json    # Split full records for major providers (>= 5 models)
├── icons/
│   ├── providers/*.svg            # Verified company / lab SVG icons (mono + color)
│   └── models/*.svg               # Distinct model-family SVG icons (DALL-E, Sora, Claude, Gemini, Qwen, Flux...)
├── schema/
│   └── model.schema.json          # JSON Schema (Draft 2020-12) for FullModel & IndexModel
├── overrides/
│   ├── org-aliases.json           # Provider/namespace normalization & repacker list
│   ├── providers-meta.json        # 200 canonical AI companies/labs with en+uk bios
│   ├── logo-map.json              # Provider & model-family icon mapping rules
│   └── curated-models.json        # Consumer/closed, edge-hybrid & flagship enrichments
├── scripts/
│   ├── collect_cloud.py           # Live fetcher: OpenRouter + LiteLLM + models.dev
│   ├── collect_hf.py              # Live fetcher: Hugging Face across 22+ pipeline tags
│   ├── fetch_icons.py             # SVG downloader & XML/monochrome verifier
│   ├── merge_and_build.py         # Cross-source deduplicator, i18n builder & JSON splitter
│   ├── validate_catalog.py        # Contract & schema validator
│   ├── qa_audit.py                # Deep read-only QA audit (flagships, repacks, sizes, XML)
│   └── build_all.py               # One-command full pipeline runner
└── .github/workflows/
    └── update-catalog.yml         # Weekly automated refresh via GitHub Actions
```

---

## CDN & GitHub Pages Usage

Live static endpoints for this repository (`Wasler/ai-models-catalog`):

- **jsDelivr CDN (recommended, auto-gzipped & globally cached):**
  ```text
  https://cdn.jsdelivr.net/gh/Wasler/ai-models-catalog@main/data/manifest.json
  https://cdn.jsdelivr.net/gh/Wasler/ai-models-catalog@main/data/filters.json
  https://cdn.jsdelivr.net/gh/Wasler/ai-models-catalog@main/data/catalog.index.json
  https://cdn.jsdelivr.net/gh/Wasler/ai-models-catalog@main/data/by-category/llm.json
  https://cdn.jsdelivr.net/gh/Wasler/ai-models-catalog@main/icons/models/claude-color.svg
  ```
- **GitHub Pages:**
  ```text
  https://wasler.github.io/ai-models-catalog/data/catalog.index.json
  ```

### Frontend Quickstart (Fetch + Filter + Dark-Mode SVG)

```js
const BASE = "https://cdn.jsdelivr.net/gh/Wasler/ai-models-catalog@main";

// 1. Load compact index & bilingual filter dictionaries in parallel
const [filters, indexDoc, providersDoc] = await Promise.all([
  fetch(`${BASE}/data/filters.json`).then((r) => r.json()),
  fetch(`${BASE}/data/catalog.index.json`).then((r) => r.json()),
  fetch(`${BASE}/data/providers.json`).then((r) => r.json()),
]);

const models = indexDoc.models; // 3,500+ compact records

// 2. Example filter: open-weight coding or LLM models that fit on an 8-12 GB GPU
const localMidGpu = models.filter(
  (m) =>
    m.is_open_weight &&
    ["llm", "coding"].includes(m.primary_category) &&
    ["cpu_friendly", "gpu_4_6gb", "gpu_8_12gb"].includes(m.hardware_tier)
);

// 3. Render model SVG logo with automatic dark-mode inversion
function getLogoProps(model) {
  const isObj = typeof model.logo === "object";
  const path = isObj ? model.logo.local_color : model.logo;
  const monoDark = isObj ? model.logo.monochrome_dark : Boolean(model.logo_mono_dark);
  const hasColor = isObj ? model.logo.has_color_variant : path.endsWith("-color.svg");

  return {
    src: `${BASE}/${path}`,
    // Invert dark monochrome SVGs in dark theme when no color variant exists
    className: monoDark && !hasColor ? "dark:invert" : "",
  };
}

// 4. Lazy-load full model details by category or provider when user opens a card
const fullCategory = await fetch(
  `${BASE}/data/by-category/${model.primary_category}.json`
).then((r) => r.json());
const fullModel = fullCategory.models.find((m) => m.id === model.id);
```

### Dark-Mode SVG Tip (`monochrome_dark`)

Every logo entry in `providers.json`, `catalog.full.json`, and `catalog.index.json` carries:
- `local_color` — colored SVG when available (e.g. `icons/models/gemini-color.svg`), else mono SVG
- `local_mono` — clean single-tone SVG (e.g. `icons/providers/openai.svg`)
- `has_color_variant` — `true` if `local_color` is a distinct multi-color icon
- `monochrome_dark` — `true` when the monochrome SVG uses dark/black fills (`#000` / `currentColor`) and should be inverted (`filter: invert(1)` / Tailwind `dark:invert`) on dark backgrounds!

---

## Local Build & Weekly Updates (Zero `pip install`)

All scripts use **Python 3.10+ standard library only** (`urllib.request`, `json`, `re`, `gzip`, `xml.etree.ElementTree`, `concurrent.futures`).

```bash
# Full live build (fetches OpenRouter, LiteLLM, models.dev, Hugging Face, LobeHub SVG icons)
python scripts/build_all.py --with-qa

# Fast offline rebuild of data/*.json from cached build/*.json + overrides/
python scripts/build_all.py --skip-fetch --with-qa

# Run standalone validation or deep QA audit at any time
python scripts/validate_catalog.py
python scripts/qa_audit.py
```

### Optional Environment Variables / GitHub Secrets

Works **100% free with zero API keys**. For higher rate limits during weekly CI refreshes, you may optionally set repository secrets in **Settings -> Secrets and variables -> Actions**:
- `HF_TOKEN` — optional Hugging Face read token (higher API rate limit)
- `OPENROUTER_API_KEY` — optional OpenRouter key

The workflow [.github/workflows/update-catalog.yml](.github/workflows/update-catalog.yml) runs automatically every Monday at `04:00 UTC` and can be triggered manually via **Actions -> Update AI Models Catalog -> Run workflow**.
