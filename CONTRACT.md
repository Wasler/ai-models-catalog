# AI Models Catalog — Shared Architecture & Data Contract

Project Root: `C:\Users\user\.gemini\antigravity\scratch\ai-models-catalog`
Target: Static JSON + SVG repository ready for GitHub / GitHub Pages / jsDelivr (zero backend).
Target Scale: **2,500–4,000 deduplicated AI models** (cloud, local, hybrid) with **bilingual `en` + `uk` (English + Ukrainian)** metadata, pricing, task taxonomy, `±` PC hardware requirements, and verified **company + model SVG logos** (CDN URLs + local `.svg` files).

---

## 1. Strict File Ownership (Zero Collisions)

| Worker | Owned Files / Directories |
| :--- | :--- |
| `taxonomy` | `schema/model.schema.json`, `data/filters.json`, `overrides/org-aliases.json`, `overrides/providers-meta.json` |
| `cloud-collector` | `scripts/collect_cloud.py`, `build/raw_cloud.json` |
| `hf-collector` | `scripts/collect_hf.py`, `build/raw_hf.json` |
| `icons` | `scripts/fetch_icons.py`, `overrides/logo-map.json`, `icons/providers/*.svg`, `icons/models/*.svg`, `build/icons_manifest.json` |
| `merger` | `overrides/curated-models.json`, `scripts/merge_and_build.py`, `scripts/validate_catalog.py`, `scripts/build_all.py`, `.github/workflows/update-catalog.yml`, `README.md`, `data/manifest.json`, `data/providers.json`, `data/catalog.index.json`, `data/catalog.full.json`, `data/by-category/*.json`, `data/by-provider/*.json` |
| `rescue` | Monitor + Reserve Helper. Loads `swarm_monitor` skill, monitors all 5 builders, helps any stalled/overloaded worker (only modifying files after explicit coordination on the board), and can write `scripts/qa_report.py` or assist with `overrides/curated-models.json` / slow API chunks if asked. |

**Rule:** Never edit another worker's owned files without explicit coordination on the board. All Python scripts must use Python 3 standard library only (`urllib.request`, `json`, `re`, `os`, `pathlib`, `concurrent.futures`, `datetime`, `hashlib`, etc.) so zero `pip install` is required — works out of the box locally and in GitHub Actions!

---

## 2. Canonical Enums (Use Exact String IDs Everywhere)

### `primary_category` (23 categories)
1. `llm` — General Text & Chat LLMs
2. `reasoning` — Reasoning & Thinking Models
3. `coding` — Code Generation & Software Engineering
4. `multimodal_vlm` — Multimodal & Vision-Language (VLM)
5. `image_generation` — Text-to-Image Generation
6. `image_editing` — Image-to-Image & Image Editing
7. `video_generation` — Text-to-Video & Image-to-Video
8. `audio_tts` — Text-to-Speech (TTS) & Voice Cloning
9. `audio_stt` — Speech-to-Text (ASR / Transcription)
10. `audio_music` — Music & Sound Effects Generation
11. `audio_realtime` — Realtime Voice & Audio-to-Audio
12. `audio_classification` — Audio Classification & Understanding
13. `embeddings` — Text & Multimodal Embeddings
14. `rerank` — Reranking & Retrieval Scoring
15. `translation` — Machine Translation
16. `ocr_document` — OCR & Document Understanding
17. `classification` — Text & Zero-Shot Classification
18. `vision_detection` — Object Detection & Vision Analysis
19. `vision_segmentation` — Image Segmentation & Matting
20. `vision_depth` — Depth Estimation & Spatial Vision
21. `model_3d` — 3D Asset Generation (Text/Image-to-3D)
22. `moderation_safety` — Content Moderation & Guardrails
23. `search_agent` — Web Search & Specialized Agent Models

### `deployment.mode`
- `cloud` — Cloud API or Web service only (closed weights)
- `local` — Local open-weights only (not served on major tracked cloud APIs)
- `hybrid` — Available BOTH locally (open-weights) AND via cloud API, OR Edge/On-device + Cloud hybrid (`availability.on_device_edge == true`)

### `hardware.tier`
- `cloud_only` — Cloud only (no local weights)
- `cpu_friendly` — Any PC / Laptop CPU (`<= 4 GB` RAM/VRAM, no GPU required)
- `gpu_4_6gb` — Entry GPU (4–6 GB VRAM, e.g. GTX 1650 / RTX 3050 / Mac 8GB)
- `gpu_8_12gb` — Mid GPU (8–12 GB VRAM, e.g. RTX 3060 / 4060 / Mac 16GB)
- `gpu_16gb` — High GPU (16 GB VRAM, e.g. RTX 4060 Ti 16G / 4080 / Mac 24GB)
- `gpu_24gb` — Enthusiast GPU (24 GB VRAM, e.g. RTX 3090 / 4090 / Mac 32GB)
- `gpu_32_48gb` — Workstation GPU (32–48 GB VRAM, e.g. RTX 5090 / A6000 / Mac 64GB)
- `server_80gb_plus` — Server / Multi-GPU (80+ GB VRAM / Mac 128GB+)

### `pricing.billing_type`
- `per_token` | `per_image` | `per_second` | `per_minute` | `per_char` | `per_page` | `per_query` | `subscription` | `free` | `local_free` | `unknown`

### `pricing.tier`
- `local_free` | `free` | `ultra_cheap` | `budget` | `mid` | `premium` | `subscription` | `unknown`

### `license.group`
- `permissive_oss` | `copyleft_oss` | `custom_open_weight` | `non_commercial` | `proprietary` | `unknown`

### `modalities` values
- `text`, `image`, `audio`, `video`, `file`, `3d`, `embedding`, `code`, `depth`, `mask`, `bbox`, `label`

---

## 3. Intermediate Raw Record Contract (`build/raw_cloud.json` & `build/raw_hf.json`)

Both `build/raw_cloud.json` and `build/raw_hf.json` MUST be JSON objects:
```json
{
  "source": "cloud | huggingface",
  "generated_at": "ISO-8601 UTC",
  "stats": { "total": 0 },
  "models": [ ... ]
}
```

Each item in `models` uses this unified normalized shape (omit or set `null` for unknown scalar fields; use `[]` for empty arrays):
```json
{
  "canonical_key": "provider/normalized-model-slug",
  "source_id": "original ID from OpenRouter / LiteLLM / HF",
  "sources": ["openrouter"],
  "name": "Human Readable Model Name",
  "family": "lowercase family key e.g. gpt | dalle | sora | claude | gemini | gemma | qwen | deepseek | llama | flux | whisper | wan | kokoro",
  "raw_provider": "raw org/provider string e.g. openai | meta-llama | Qwen | zai-org",
  "hugging_face_id": "org/repo-name or null",
  "openrouter_id": "provider/model or null",
  "primary_category": "one of the 23 canonical categories",
  "tasks": ["chat", "coding", "reasoning", "text_to_image", "..."],
  "modalities": {
    "input": ["text"],
    "output": ["text"]
  },
  "capabilities": {
    "reasoning": false,
    "tool_use": false,
    "structured_output": false,
    "vision": false,
    "audio_in": false,
    "audio_out": false,
    "video_in": false,
    "video_out": false,
    "web_search": false,
    "fine_tunable": false
  },
  "deployment": {
    "mode": "cloud | local | hybrid",
    "availability": {
      "cloud_api": true,
      "local_weights": false,
      "web_app": false,
      "on_device_edge": false
    },
    "is_open_weight": false,
    "local_formats": [],
    "local_variants": []
  },
  "license": {
    "name": "Apache-2.0 | MIT | Proprietary | Llama-3.1 | Unknown",
    "group": "permissive_oss | copyleft_oss | custom_open_weight | non_commercial | proprietary | unknown",
    "commercial_use": true
  },
  "specs": {
    "context_length": 128000,
    "max_output_tokens": 16384,
    "params_total_b": 32.5,
    "params_active_b": 3.0,
    "is_moe": false,
    "architecture": "transformer | moe | diffusion | diffusion_transformer | encoder | whisper | vits | other",
    "release_date": "YYYY-MM-DD or null",
    "knowledge_cutoff": "YYYY-MM or null"
  },
  "pricing": {
    "billing_type": "per_token",
    "tier": "budget",
    "is_free": false,
    "currency": "USD",
    "input_per_1m_tokens": 0.5,
    "output_per_1m_tokens": 1.5,
    "cached_input_per_1m_tokens": 0.125,
    "per_image": null,
    "per_video_second": null,
    "per_audio_minute": null,
    "per_1m_chars": null,
    "per_page": null,
    "per_1k_queries": null,
    "monthly_subscription_from": null,
    "sort_price_usd": 1.0,
    "hosted_providers": [
      { "provider": "openrouter", "input_per_1m": 0.5, "output_per_1m": 1.5 }
    ]
  },
  "hardware": {
    "runnable_locally": false,
    "tier": "cloud_only",
    "min_vram_gb": null,
    "recommended_vram_gb": null,
    "min_ram_gb": null,
    "disk_gb": null,
    "cpu_runnable": false,
    "apple_silicon_ram_gb": null,
    "moe_cpu_offload_friendly": false,
    "quantizations": {
      "fp16_vram_gb": null,
      "q8_vram_gb": null,
      "q4_vram_gb": null,
      "iq4_vram_gb": null
    }
  },
  "flags": {
    "is_deprecated": false,
    "is_uncensored": false,
    "requires_access_approval": false,
    "is_repack": false
  },
  "metrics": {
    "hf_downloads": 0,
    "hf_likes": 0,
    "benchmarks": {}
  },
  "description_en": "Original English description or null",
  "description_uk": "Ukrainian description if curated, else null (merger generates clean uk fallback)",
  "links": {
    "homepage": null,
    "hugging_face": null,
    "openrouter": null,
    "docs": null,
    "ollama": null
  },
  "tags": []
}
```

---

## 4. Icons Manifest Contract (`build/icons_manifest.json`)

Owned by `icons`. Must contain:
```json
{
  "lobe_icons_version": "1.107.0",
  "cdn_base": "https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@1.107.0/icons",
  "providers": {
    "openai": {
      "icon_id": "openai",
      "cdn_mono": "https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@1.107.0/icons/openai.svg",
      "cdn_color": "https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@1.107.0/icons/openai.svg",
      "local_mono": "icons/providers/openai.svg",
      "local_color": "icons/providers/openai.svg",
      "monochrome_dark": true,
      "has_color_variant": false,
      "accent_color": "#10A37F"
    }
  },
  "models": {
    "dalle": {
      "icon_id": "dalle",
      "cdn_mono": "https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@1.107.0/icons/dalle.svg",
      "cdn_color": "https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@1.107.0/icons/dalle-color.svg",
      "local_mono": "icons/models/dalle.svg",
      "local_color": "icons/models/dalle-color.svg",
      "monochrome_dark": true,
      "has_color_variant": true,
      "accent_color": "#000000"
    }
  },
  "fallbacks": {
    "community": { "...": "generic community / HF icon" },
    "generic_ai": { "...": "clean generic AI icon" }
  },
  "family_rules": [
    { "pattern": "^(dall-?e|gpt-image)", "provider": "openai", "model_icon": "dalle" },
    { "pattern": "^sora", "provider": "openai", "model_icon": "sora" },
    { "pattern": "codex", "provider": "openai", "model_icon": "codex" }
  ]
}
```
Note: `local_mono` and `local_color` MUST be clean repo-relative paths (`icons/providers/...svg`, `icons/models/...svg`) WITHOUT leading `./` so websites can cleanly join `${assets_base_url}/${local_color}`. Every local SVG file listed MUST physically exist on disk and be valid `<svg ...>...</svg>` XML.

---

## 5. Final Static Bundle Contract (`data/`)

Owned by `merger`:
1. `data/manifest.json` — metadata (`version`, `generated_at`, `total_models`, `total_providers`, `counts_by_category`, `counts_by_deployment`, `counts_by_hardware_tier`, `files`, `lobe_icons_version`, `languages: ["en", "uk"]`).
2. `data/filters.json` — complete bilingual (`en` + `uk`) filter dictionaries (from `taxonomy`).
3. `data/providers.json` — all providers/companies with `id`, `name`, `type` (`company | lab | open_source_org | cloud_host | community`), `country`, `website`, `description: { en, uk }`, `logo`, `model_count`, `categories`.
4. `data/catalog.index.json` — compact array of all 2,500–4,000 models optimized for instant frontend filtering & sorting (target `< 3.5 MB` uncompressed / `< 500 KB` gzipped!): includes `id`, `slug`, `name`, `provider_id`, `provider_name`, `provider_logo`, `logo`, `deployment_mode`, `is_open_weight`, `primary_category`, `tasks`, `modalities_in`, `modalities_out`, `capabilities`, `context_length`, `params_total_b`, `params_active_b`, `pricing_tier`, `billing_type`, `sort_price_usd`, `input_per_1m`, `output_per_1m`, `per_image`, `per_video_second`, `is_free`, `hardware_tier`, `min_vram_gb`, `min_ram_gb`, `cpu_runnable`, `commercial_use`, `flags`, `hf_downloads`, `release_date`, `summary: { en, uk }`.
5. `data/catalog.full.json` — complete master JSON with full nested objects (`company`, `logo`, `deployment`, `license`, `specs`, `pricing`, `hardware`, `capabilities`, `metrics`, `i18n`, `links`, `flags`, `sources`).
6. `data/by-category/<category>.json` — full models split by each of the 23 `primary_category` values.
7. `data/by-provider/<provider_id>.json` — full models split for top providers (with `>= 5` models) so sites can fetch a single company like `data/by-provider/openai.json`.

Deterministic ordering: sort all models by `id` (or `provider_id`, `id`) with `sort_keys=False` / consistent field order so git diffs stay clean!
