#!/usr/bin/env python3
"""
Merge & Static Bundle Builder for ai-models-catalog.
Python 3 standard library only (zero external dependencies).

Reads:
  - overrides/org-aliases.json
  - overrides/providers-meta.json
  - overrides/curated-models.json (optional if not yet generated)
  - data/filters.json
  - build/icons_manifest.json
  - build/raw_cloud.json
  - build/raw_hf.json

Outputs (strictly matching CONTRACT.md Section 5 & schema/model.schema.json):
  - data/manifest.json
  - data/providers.json
  - data/catalog.index.json
  - data/catalog.full.json
  - data/by-category/<category>.json  (all 23 canonical categories)
  - data/by-provider/<provider_id>.json (all providers with >= 5 models)
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0.0"
TARGET_MAX_MODELS = 3700
TARGET_MIN_MODELS = 2500
MAX_RAW_DESC_CHARS = 1000
MAX_LOCAL_VARIANTS = 8

CANONICAL_CATEGORIES = [
    "llm",
    "reasoning",
    "coding",
    "multimodal_vlm",
    "image_generation",
    "image_editing",
    "video_generation",
    "audio_tts",
    "audio_stt",
    "audio_music",
    "audio_realtime",
    "audio_classification",
    "embeddings",
    "rerank",
    "translation",
    "ocr_document",
    "classification",
    "vision_detection",
    "vision_segmentation",
    "vision_depth",
    "model_3d",
    "moderation_safety",
    "search_agent",
]
CANONICAL_CATEGORY_SET = set(CANONICAL_CATEGORIES)

DEPLOYMENT_MODES = {"cloud", "local", "hybrid"}
HARDWARE_TIERS = {
    "cloud_only",
    "cpu_friendly",
    "gpu_4_6gb",
    "gpu_8_12gb",
    "gpu_16gb",
    "gpu_24gb",
    "gpu_32_48gb",
    "server_80gb_plus",
}
BILLING_TYPES = {
    "per_token",
    "per_image",
    "per_second",
    "per_minute",
    "per_char",
    "per_page",
    "per_query",
    "subscription",
    "free",
    "local_free",
    "unknown",
}
PRICING_TIERS = {
    "local_free",
    "free",
    "ultra_cheap",
    "budget",
    "mid",
    "premium",
    "subscription",
    "unknown",
}
LICENSE_GROUPS = {
    "permissive_oss",
    "copyleft_oss",
    "custom_open_weight",
    "non_commercial",
    "proprietary",
    "unknown",
}
MODALITIES = {
    "text",
    "image",
    "audio",
    "video",
    "file",
    "3d",
    "embedding",
    "code",
    "depth",
    "mask",
    "bbox",
    "label",
}
CAPABILITY_KEYS = [
    "reasoning",
    "tool_use",
    "structured_output",
    "vision",
    "audio_in",
    "audio_out",
    "video_in",
    "video_out",
    "web_search",
    "fine_tunable",
]

# Extra alias cleanups for cloud/HF raw provider variants not yet listed in org-aliases.json
EXTRA_PROVIDER_ALIASES = {
    "fal_ai": "fal",
    "fal-ai": "fal",
    "cohere_chat": "cohere",
    "wan-video": "alibaba",
    "alibaba-cn": "alibaba",
    "alibaba-pai": "alibaba",
    "exa_ai": "exa",
    "vertex_ai-embedding-models": "google",
    "vertex_ai-anthropic_models": "anthropic",
    "aws_polly": "amazon",
    "transcribe": "amazon",
    "tencent-tokenhub": "tencent",
    "huawei_maas": "huawei",
    "ace-music": "acestep",
    "moonshine-ai": "usefulsensors",
    "black_forest_labs": "bfl",
    "jina_ai": "jina",
    "us-gov": "openai",
    "v0": "vercel",
    "google-deepmind": "google",
    "meta_llama": "meta",
    "mistral_ai": "mistral",
    "x_ai": "xai",
    "stability_ai": "stability",
    "deepseek_ai": "deepseek",
    "z_ai": "zhipu",
    "zhipu_ai": "zhipu",
    "bytedance_seed": "bytedance",
    "minimax_ai": "minimax",
    "eleven_labs": "elevenlabs",
    "fish_audio": "fishaudio",
    "open_ai": "openai",
    "hugging_face": "huggingface",
    "perplexity_ai": "perplexity",
    "together_ai": "together",
    "fireworks_ai": "fireworks",
    "deep_infra": "deepinfra",
    "nvidia_nim": "nvidia",
    "amazon_bedrock": "amazon",
    "bedrock": "amazon",
    "azure_openai": "openai",
}

# Category bilingual noun phrases for crisp, grammatical generated summaries
CATEGORY_PHRASES: dict[str, tuple[str, str]] = {
    "llm": ("LLM", "LLM"),
    "reasoning": ("Reasoning model", "Модель міркувань"),
    "coding": ("Coding model", "Модель для коду"),
    "multimodal_vlm": ("Vision-language model", "Мультимодальна VLM"),
    "image_generation": ("Image generator", "Генератор зображень"),
    "image_editing": ("Image editing model", "Редагування зображень"),
    "video_generation": ("Video generator", "Генератор відео"),
    "audio_tts": ("TTS voice model", "Синтез мовлення (TTS)"),
    "audio_stt": ("Speech-to-text model", "Розпізнавання мови (STT)"),
    "audio_music": ("Music & audio generator", "Генератор музики й аудіо"),
    "audio_realtime": ("Realtime voice model", "Голосова модель реального часу"),
    "audio_classification": ("Audio classifier", "Класифікатор аудіо"),
    "embeddings": ("Embeddings model", "Модель ембедингів"),
    "rerank": ("Reranker model", "Модель переранжування"),
    "translation": ("Translation model", "Модель перекладу"),
    "ocr_document": ("OCR & document model", "Модель OCR і документів"),
    "classification": ("Text classifier", "Класифікатор тексту"),
    "vision_detection": ("Object detection model", "Детекція об'єктів"),
    "vision_segmentation": ("Segmentation model", "Сегментація зображень"),
    "vision_depth": ("Depth estimation model", "Оцінка глибини"),
    "model_3d": ("3D generation model", "Генератор 3D-моделей"),
    "moderation_safety": ("Safety & moderation model", "Модерація та безпека"),
    "search_agent": ("Search & agent model", "Пошукова/агентна модель"),
}

HW_TIER_PHRASES: dict[str, tuple[str, str]] = {
    "cloud_only": ("cloud API", "лише хмара"),
    "cpu_friendly": ("CPU", "CPU"),
    "gpu_4_6gb": ("GPU 4–6 GB", "GPU 4–6 ГБ"),
    "gpu_8_12gb": ("GPU 8–12 GB", "GPU 8–12 ГБ"),
    "gpu_16gb": ("GPU 16 GB", "GPU 16 ГБ"),
    "gpu_24gb": ("GPU 24 GB", "GPU 24 ГБ"),
    "gpu_32_48gb": ("GPU 32–48 GB", "GPU 32–48 ГБ"),
    "server_80gb_plus": ("Server 80+ GB", "Сервер 80+ ГБ"),
}

DEFAULT_MODALITIES_BY_CAT: dict[str, tuple[list[str], list[str]]] = {
    "llm": (["text"], ["text"]),
    "reasoning": (["text"], ["text"]),
    "coding": (["text", "code"], ["text", "code"]),
    "multimodal_vlm": (["text", "image"], ["text"]),
    "image_generation": (["text"], ["image"]),
    "image_editing": (["text", "image"], ["image"]),
    "video_generation": (["text", "image"], ["video"]),
    "audio_tts": (["text"], ["audio"]),
    "audio_stt": (["audio"], ["text"]),
    "audio_music": (["text"], ["audio"]),
    "audio_realtime": (["text", "audio"], ["text", "audio"]),
    "audio_classification": (["audio"], ["label"]),
    "embeddings": (["text"], ["embedding"]),
    "rerank": (["text"], ["label"]),
    "translation": (["text"], ["text"]),
    "ocr_document": (["image", "file"], ["text"]),
    "classification": (["text"], ["label"]),
    "vision_detection": (["image"], ["bbox"]),
    "vision_segmentation": (["image"], ["mask"]),
    "vision_depth": (["image"], ["depth"]),
    "model_3d": (["text", "image"], ["3d"]),
    "moderation_safety": (["text"], ["label"]),
    "search_agent": (["text"], ["text"]),
}

DATE_RE = re.compile(r"^\d{4}-\d{2}(?:-\d{2})?$")
CUTOFF_RE = re.compile(r"^\d{4}(?:-\d{2}(?:-\d{2})?)?$")
PROVIDER_ID_CLEAN_RE = re.compile(r"[^a-z0-9._-]+")
SLUG_CLEAN_RE = re.compile(r"[^a-z0-9._-]+")
MULTI_SEP_RE = re.compile(r"[-_.]+")
WS_RE = re.compile(r"\s+")
CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
RUSSIAN_CHARS_RE = re.compile(r"[ыэъёЫЭЪЁ]")

# Flagship protection regexes: never trimmed when enforcing <= 3,900 cap
PROTECTED_PATTERNS = re.compile(
    r"(gpt-5|gpt-4|gpt-image|dall-?e|sora|whisper|o3|o4-mini|claude|gemini|gemma|veo|imagen|"
    r"llama[-_ ]?[34]|deepseek[-_ ]?(r1|v3)|qwen[-_ ]?[234]|wan[-_ ]?2|flux|midjourney|suno|udio|"
    r"kling|runway|luma|pika|ideogram|recraft|elevenlabs|apple|kokoro|bge[-_ ]?m3|opus[-_ ]?mt.*uk|"
    r"mistral|codestral|grok|phi[-_ ]?[34]|command|aya|smollm|olmo|trellis|tripo|meshy|sam2|yolo|"
    r"birefnet|depth-anything|deberta|nllb|modernbert|parakeet|canary|chatterbox|f5-tts)",
    re.IGNORECASE,
)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sanitize_provider_id(raw: str) -> str:
    s = raw.strip().lower().replace(" ", "-")
    s = PROVIDER_ID_CLEAN_RE.sub("-", s).strip("-._")
    if not s or not s[0].isalnum():
        return "community"
    return s


def sanitize_slug(raw: str) -> str:
    s = raw.strip().lower().replace(" ", "-").replace("/", "-")
    s = SLUG_CLEAN_RE.sub("-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-._")
    return s or "model"


def fuzzy_slug_key(slug: str) -> str:
    """Normalized comparison key for cross-source dedup (e.g. llama-3.3-70b == llama-3-3-70b)."""
    s = MULTI_SEP_RE.sub("-", slug.strip().lower()).strip("-")
    # Strip trailing date stamp like -20250120 only for fuzzy checks? Keep date stamps distinct!
    return s


def normalize_provider(
    raw_provider: str | None,
    canonical_key: str | None,
    source_id: str | None,
    org_aliases: dict[str, str],
    providers_meta: dict[str, Any],
) -> str:
    rp = (raw_provider or "").strip().lower()
    ck = (canonical_key or "").strip().lower()
    ck_prefix = ck.split("/", 1)[0] if "/" in ck else ""

    # Explicit upstream misattribution fixups
    if rp == "vertex_ai-embedding-models":
        return "google"
    if rp == "vertex_ai-anthropic_models":
        return "anthropic"
    if rp == "us-gov" or ck_prefix == "us-gov":
        return "openai"

    # Prefer canonical_key prefix if already a known canonical provider
    if ck_prefix:
        if ck_prefix in EXTRA_PROVIDER_ALIASES:
            return EXTRA_PROVIDER_ALIASES[ck_prefix]
        if ck_prefix in providers_meta:
            return ck_prefix
        if ck_prefix in org_aliases:
            return org_aliases[ck_prefix]
        ck_dash = ck_prefix.replace("_", "-")
        if ck_dash in providers_meta:
            return ck_dash
        if ck_dash in org_aliases:
            return org_aliases[ck_dash]

    # Otherwise check raw_provider
    for cand in (rp, rp.replace("_", "-")):
        if not cand:
            continue
        if cand in EXTRA_PROVIDER_ALIASES:
            return EXTRA_PROVIDER_ALIASES[cand]
        if cand in org_aliases:
            return org_aliases[cand]
        if cand in providers_meta:
            return cand

    # Fallback to canonical_key prefix or raw_provider sanitized
    if ck_prefix:
        return sanitize_provider_id(ck_prefix)
    if rp:
        return sanitize_provider_id(rp)
    if source_id and "/" in source_id:
        return sanitize_provider_id(source_id.split("/", 1)[0])
    return "community"


def infer_family(
    rec: dict[str, Any],
    provider_id: str,
    slug: str,
    family_patterns: list[tuple[str, str | None, re.Pattern[str]]],
) -> str | None:
    existing = rec.get("family")
    if isinstance(existing, str) and existing.strip():
        return existing.strip().lower()
    hay = f"{provider_id}/{slug} {rec.get('name', '')}"
    for fam, prov_hint, pat in family_patterns:
        if prov_hint and prov_hint != provider_id:
            continue
        if pat.search(hay):
            return fam
    for fam, prov_hint, pat in family_patterns:
        if pat.search(hay):
            return fam
    return None


def clean_date(val: Any) -> str | None:
    if not val or not isinstance(val, str):
        return None
    s = val.strip()[:10]
    if DATE_RE.match(s):
        return s
    if len(s) >= 7 and DATE_RE.match(s[:7]):
        return s[:7]
    return None


def clean_cutoff(val: Any) -> str | None:
    if not val or not isinstance(val, str):
        return None
    s = val.strip()[:10]
    if CUTOFF_RE.match(s):
        return s
    if len(s) >= 7 and CUTOFF_RE.match(s[:7]):
        return s[:7]
    if len(s) >= 4 and s[:4].isdigit():
        return s[:4]
    return None


def clean_url(val: Any) -> str | None:
    if not val or not isinstance(val, str):
        return None
    s = val.strip()
    if s.startswith("http://") or s.startswith("https://"):
        return s
    return None


def clean_num(val: Any, allow_zero: bool = True) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if v != v:  # NaN
        return None
    if v < 0:
        return None
    if not allow_zero and v == 0:
        return None
    return round(v, 6)


def clean_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        v = int(round(float(val)))
    except (TypeError, ValueError):
        return None
    return v if v >= 0 else None


def normalize_raw_record(
    rec: dict[str, Any],
    origin: str,
    org_aliases: dict[str, str],
    providers_meta: dict[str, Any],
    family_patterns: list[tuple[str, str | None, re.Pattern[str]]],
) -> dict[str, Any]:
    """Convert any raw cloud / HF / curated record into a uniform internal canonical record."""
    ck = rec.get("canonical_key") or rec.get("id") or ""
    raw_prov = rec.get("raw_provider") or rec.get("provider_id") or (rec.get("company") or {}).get("id")
    source_id = rec.get("source_id") or rec.get("hugging_face_id") or ck

    provider_id = normalize_provider(raw_prov, ck, source_id, org_aliases, providers_meta)

    raw_slug = rec.get("slug")
    if not raw_slug:
        if "/" in ck:
            raw_slug = ck.split("/", 1)[1]
        elif ck:
            raw_slug = ck
        elif source_id and "/" in source_id:
            raw_slug = source_id.split("/", 1)[1]
        else:
            raw_slug = rec.get("name") or "model"
    slug = sanitize_slug(raw_slug)
    model_id = f"{provider_id}/{slug}"

    cat = rec.get("primary_category") or "llm"
    if cat not in CANONICAL_CATEGORY_SET:
        cat = "llm"

    name = (rec.get("name") or slug).strip()
    family = infer_family(rec, provider_id, slug, family_patterns)

    # Modalities
    raw_mods = rec.get("modalities") or {}
    in_mods = [m for m in (raw_mods.get("input") or []) if m in MODALITIES]
    out_mods = [m for m in (raw_mods.get("output") or []) if m in MODALITIES]
    def_in, def_out = DEFAULT_MODALITIES_BY_CAT.get(cat, (["text"], ["text"]))
    if not in_mods:
        in_mods = list(def_in)
    if not out_mods:
        out_mods = list(def_out)
    in_mods = sorted(set(in_mods))
    out_mods = sorted(set(out_mods))

    # Capabilities
    raw_caps = rec.get("capabilities") or {}
    caps = {k: bool(raw_caps.get(k, False)) for k in CAPABILITY_KEYS}
    if "image" in in_mods and cat in ("multimodal_vlm", "llm", "reasoning", "coding", "ocr_document"):
        caps["vision"] = True
    if "audio" in in_mods:
        caps["audio_in"] = True
    if "audio" in out_mods:
        caps["audio_out"] = True
    if "video" in in_mods:
        caps["video_in"] = True
    if "video" in out_mods:
        caps["video_out"] = True
    if cat == "reasoning":
        caps["reasoning"] = True
    if cat == "search_agent":
        caps["web_search"] = True

    # Deployment
    raw_dep = rec.get("deployment") or {}
    raw_avail = raw_dep.get("availability") or {}
    mode = raw_dep.get("mode")
    if mode not in DEPLOYMENT_MODES:
        mode = "local" if origin == "huggingface" else "cloud"

    avail = {
        "cloud_api": bool(raw_avail.get("cloud_api", mode in ("cloud", "hybrid"))),
        "local_weights": bool(raw_avail.get("local_weights", mode == "local")),
        "web_app": bool(raw_avail.get("web_app", False)),
        "on_device_edge": bool(raw_avail.get("on_device_edge", False)),
    }
    is_open_weight = bool(raw_dep.get("is_open_weight", avail["local_weights"]))
    if is_open_weight and origin == "huggingface":
        avail["local_weights"] = True
    local_formats = sorted({str(x).lower() for x in (raw_dep.get("local_formats") or []) if x})
    local_variants = list(raw_dep.get("local_variants") or [])

    # License
    raw_lic = rec.get("license") or {}
    lic_group = raw_lic.get("group") or ("proprietary" if not is_open_weight else "unknown")
    if lic_group not in LICENSE_GROUPS:
        lic_group = "unknown"
    lic_name = raw_lic.get("name") or ("Proprietary" if lic_group == "proprietary" else "Unknown")
    comm = raw_lic.get("commercial_use")
    if comm is None:
        if lic_group in ("permissive_oss", "copyleft_oss"):
            comm = True
        elif lic_group == "non_commercial":
            comm = False
        elif lic_group == "proprietary":
            comm = True
    lic = {
        "name": str(lic_name),
        "group": lic_group,
        "commercial_use": comm if isinstance(comm, bool) or comm is None else bool(comm),
    }
    if clean_url(raw_lic.get("url")):
        lic["url"] = clean_url(raw_lic.get("url"))

    # Specs
    raw_specs = rec.get("specs") or {}
    specs = {
        "context_length": clean_int(raw_specs.get("context_length")),
        "max_output_tokens": clean_int(raw_specs.get("max_output_tokens")),
        "params_total_b": clean_num(raw_specs.get("params_total_b"), allow_zero=False),
        "params_active_b": clean_num(raw_specs.get("params_active_b"), allow_zero=False),
        "is_moe": bool(raw_specs.get("is_moe", False)),
        "architecture": raw_specs.get("architecture") or None,
        "release_date": clean_date(raw_specs.get("release_date")),
        "knowledge_cutoff": clean_cutoff(raw_specs.get("knowledge_cutoff")),
    }

    # Pricing
    raw_pr = rec.get("pricing") or {}
    billing = raw_pr.get("billing_type") or ("local_free" if mode == "local" else "unknown")
    if billing not in BILLING_TYPES:
        billing = "unknown"
    ptier = raw_pr.get("tier") or ("local_free" if mode == "local" else "unknown")
    if ptier not in PRICING_TIERS:
        ptier = "unknown"
    is_free = bool(raw_pr.get("is_free", ptier in ("free", "local_free") or billing in ("free", "local_free")))
    pricing: dict[str, Any] = {
        "billing_type": billing,
        "tier": ptier,
        "is_free": is_free,
        "free_tier_available": bool(raw_pr.get("free_tier_available", is_free)),
        "currency": str(raw_pr.get("currency") or "USD")[:3].upper(),
        "input_per_1m_tokens": clean_num(raw_pr.get("input_per_1m_tokens")),
        "output_per_1m_tokens": clean_num(raw_pr.get("output_per_1m_tokens")),
        "cached_input_per_1m_tokens": clean_num(raw_pr.get("cached_input_per_1m_tokens")),
        "per_image": clean_num(raw_pr.get("per_image")),
        "per_video_second": clean_num(raw_pr.get("per_video_second")),
        "per_audio_minute": clean_num(raw_pr.get("per_audio_minute")),
        "per_1m_chars": clean_num(raw_pr.get("per_1m_chars")),
        "per_page": clean_num(raw_pr.get("per_page")),
        "per_1k_queries": clean_num(raw_pr.get("per_1k_queries")),
        "monthly_subscription_from": clean_num(raw_pr.get("monthly_subscription_from")),
        "sort_price_usd": clean_num(raw_pr.get("sort_price_usd")),
        "hosted_providers": list(raw_pr.get("hosted_providers") or []),
    }

    # Hardware
    raw_hw = rec.get("hardware") or {}
    hw_tier = raw_hw.get("tier") or ("cloud_only" if mode == "cloud" else "gpu_8_12gb")
    if hw_tier not in HARDWARE_TIERS:
        hw_tier = "cloud_only" if mode == "cloud" else "gpu_8_12gb"
    runnable = bool(raw_hw.get("runnable_locally", hw_tier != "cloud_only"))
    min_vram = clean_num(raw_hw.get("min_vram_gb"))
    rec_vram = clean_num(raw_hw.get("recommended_vram_gb"))
    if min_vram is not None and rec_vram is not None and min_vram > rec_vram:
        rec_vram = min_vram
    raw_q = raw_hw.get("quantizations") or {}
    hardware = {
        "runnable_locally": runnable,
        "tier": hw_tier,
        "min_vram_gb": min_vram,
        "recommended_vram_gb": rec_vram,
        "min_ram_gb": clean_num(raw_hw.get("min_ram_gb")),
        "disk_gb": clean_num(raw_hw.get("disk_gb")),
        "cpu_runnable": bool(raw_hw.get("cpu_runnable", hw_tier == "cpu_friendly")),
        "apple_silicon_ram_gb": clean_num(raw_hw.get("apple_silicon_ram_gb")),
        "moe_cpu_offload_friendly": bool(raw_hw.get("moe_cpu_offload_friendly", False)),
        "quantizations": {
            "fp16_vram_gb": clean_num(raw_q.get("fp16_vram_gb")),
            "q8_vram_gb": clean_num(raw_q.get("q8_vram_gb")),
            "q4_vram_gb": clean_num(raw_q.get("q4_vram_gb")),
            "iq4_vram_gb": clean_num(raw_q.get("iq4_vram_gb")),
        },
    }

    # Flags
    raw_flags = rec.get("flags") or {}
    flags = {
        "is_deprecated": bool(raw_flags.get("is_deprecated", False)),
        "is_uncensored": bool(raw_flags.get("is_uncensored", False)),
        "requires_access_approval": bool(raw_flags.get("requires_access_approval", False)),
        "is_repack": bool(raw_flags.get("is_repack", False)),
    }

    # Metrics
    raw_met = rec.get("metrics") or {}
    metrics = {
        "hf_downloads": clean_int(raw_met.get("hf_downloads")) or 0,
        "hf_likes": clean_int(raw_met.get("hf_likes")) or 0,
        "benchmarks": dict(raw_met.get("benchmarks") or {}),
    }

    # Links
    raw_links = rec.get("links") or {}
    hf_id = rec.get("hugging_face_id") or None
    or_id = rec.get("openrouter_id") or None
    links = {
        "homepage": clean_url(raw_links.get("homepage")),
        "hugging_face": clean_url(raw_links.get("hugging_face"))
        or (f"https://huggingface.co/{hf_id}" if hf_id else None),
        "openrouter": clean_url(raw_links.get("openrouter"))
        or (f"https://openrouter.ai/{or_id}" if or_id else None),
        "docs": clean_url(raw_links.get("docs")),
        "ollama": clean_url(raw_links.get("ollama")),
    }
    for extra_lk in ("paper", "github"):
        u = clean_url(raw_links.get(extra_lk))
        if u:
            links[extra_lk] = u

    sources = [str(s) for s in (rec.get("sources") or [origin]) if s]
    tasks = sorted({str(t).strip().lower() for t in (rec.get("tasks") or []) if t and str(t).strip()})
    tags = sorted({str(t).strip().lower() for t in (rec.get("tags") or []) if t and str(t).strip()})[:15]

    return {
        "id": model_id,
        "slug": slug,
        "provider_id": provider_id,
        "name": name,
        "family": family,
        "hugging_face_id": hf_id,
        "openrouter_id": or_id,
        "primary_category": cat,
        "tasks": tasks,
        "modalities": {"input": in_mods, "output": out_mods},
        "capabilities": caps,
        "deployment": {
            "mode": mode,
            "availability": avail,
            "is_open_weight": is_open_weight,
            "local_formats": local_formats,
            "local_variants": local_variants[:MAX_LOCAL_VARIANTS],
        },
        "license": lic,
        "specs": specs,
        "pricing": pricing,
        "hardware": hardware,
        "flags": flags,
        "metrics": metrics,
        "description_en": rec.get("description_en") or None,
        "description_uk": rec.get("description_uk") or None,
        "summary_en": rec.get("summary_en") or None,
        "summary_uk": rec.get("summary_uk") or None,
        "links": links,
        "sources": sources,
        "tags": tags,
        "_origin": origin,
        "_curated": origin == "curated",
        "_merge_strategy": rec.get("merge_strategy", "upsert"),
        "_match_keys": list(rec.get("match_keys") or []),
    }


def merge_hosted_providers(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[tuple[str, str | None], dict[str, Any]] = {}
    for item in a + b:
        if not isinstance(item, dict) or not item.get("provider"):
            continue
        key = (str(item["provider"]).lower(), item.get("model_id"))
        if key not in seen:
            seen[key] = dict(item)
        else:
            # Fill missing price fields
            cur = seen[key]
            for k, v in item.items():
                if cur.get(k) is None and v is not None:
                    cur[k] = v
    return sorted(seen.values(), key=lambda x: (str(x.get("provider", "")), str(x.get("model_id") or "")))


def merge_local_variants(a: list[Any], b: list[Any]) -> list[Any]:
    seen: set[str] = set()
    out: list[Any] = []
    for item in a + b:
        key = item.get("repo_id") or item.get("url") or json.dumps(item, sort_keys=True) if isinstance(item, dict) else str(item)
        if key not in seen:
            seen.add(key)
            out.append(item)
        if len(out) >= MAX_LOCAL_VARIANTS:
            break
    return out


def merge_two_records(base: dict[str, Any], inc: dict[str, Any], inc_is_curated: bool = False) -> dict[str, Any]:
    """Merge incoming record `inc` into existing `base` record in-place and return `base`."""
    # Sources
    src_order = list(base["sources"])
    for s in inc["sources"]:
        if s not in src_order:
            src_order.append(s)
    base["sources"] = src_order

    if inc_is_curated:
        base["_curated"] = True
        if inc.get("name"):
            base["name"] = inc["name"]
        if inc.get("primary_category") in CANONICAL_CATEGORY_SET:
            base["primary_category"] = inc["primary_category"]
        if inc.get("family"):
            base["family"] = inc["family"]
    else:
        if not base.get("family") and inc.get("family"):
            base["family"] = inc["family"]
        # Prefer cleaner human-readable name from cloud over raw HF slug if base looks like slug
        if base["_origin"] == "huggingface" and inc["_origin"] == "cloud" and " " in inc["name"] and " " not in base["name"]:
            base["name"] = inc["name"]

    if not base.get("hugging_face_id") and inc.get("hugging_face_id"):
        base["hugging_face_id"] = inc["hugging_face_id"]
    if not base.get("openrouter_id") and inc.get("openrouter_id"):
        base["openrouter_id"] = inc["openrouter_id"]

    # Tasks, tags, modalities, capabilities
    base["tasks"] = sorted(set(base["tasks"]) | set(inc["tasks"]))
    base["tags"] = sorted(set(base["tags"]) | set(inc["tags"]))[:15]
    base["modalities"]["input"] = sorted(set(base["modalities"]["input"]) | set(inc["modalities"]["input"]))
    base["modalities"]["output"] = sorted(set(base["modalities"]["output"]) | set(inc["modalities"]["output"]))
    for k in CAPABILITY_KEYS:
        base["capabilities"][k] = bool(base["capabilities"].get(k) or inc["capabilities"].get(k))

    # Deployment
    b_dep, i_dep = base["deployment"], inc["deployment"]
    for ak in ("cloud_api", "local_weights", "web_app", "on_device_edge"):
        b_dep["availability"][ak] = bool(b_dep["availability"].get(ak) or i_dep["availability"].get(ak))
    b_dep["is_open_weight"] = bool(b_dep["is_open_weight"] or i_dep["is_open_weight"])
    b_dep["local_formats"] = sorted(set(b_dep["local_formats"]) | set(i_dep["local_formats"]))
    b_dep["local_variants"] = merge_local_variants(b_dep["local_variants"], i_dep["local_variants"])

    if inc_is_curated and i_dep["mode"] in DEPLOYMENT_MODES:
        # Respect explicit curated hybrid/edge mode, otherwise compute from availability
        if b_dep["availability"]["cloud_api"] and b_dep["availability"]["local_weights"]:
            b_dep["mode"] = "hybrid"
        else:
            b_dep["mode"] = i_dep["mode"]
    else:
        if b_dep["availability"]["cloud_api"] and b_dep["availability"]["local_weights"]:
            b_dep["mode"] = "hybrid"
        elif b_dep["mode"] == "hybrid" or i_dep["mode"] == "hybrid":
            b_dep["mode"] = "hybrid"

    # License: prefer specific open-weight license or curated license
    b_lic, i_lic = base["license"], inc["license"]
    if inc_is_curated and i_lic["group"] != "unknown":
        base["license"] = dict(i_lic)
    elif b_lic["group"] in ("unknown", "proprietary") and i_lic["group"] not in ("unknown", "proprietary"):
        base["license"] = dict(i_lic)
    elif b_lic["group"] == "unknown" and i_lic["group"] != "unknown":
        base["license"] = dict(i_lic)

    # Specs
    b_sp, i_sp = base["specs"], inc["specs"]
    for sk in ("context_length", "max_output_tokens", "params_total_b", "params_active_b", "architecture", "release_date", "knowledge_cutoff"):
        if inc_is_curated and i_sp.get(sk) is not None:
            b_sp[sk] = i_sp[sk]
        elif b_sp.get(sk) is None and i_sp.get(sk) is not None:
            b_sp[sk] = i_sp[sk]
        elif sk in ("context_length", "max_output_tokens") and b_sp.get(sk) and i_sp.get(sk):
            b_sp[sk] = max(b_sp[sk], i_sp[sk])
    b_sp["is_moe"] = bool(b_sp["is_moe"] or i_sp["is_moe"])

    # Pricing: cloud/curated pricing overrides local_free when model is hybrid!
    b_pr, i_pr = base["pricing"], inc["pricing"]
    b_pr["hosted_providers"] = merge_hosted_providers(b_pr["hosted_providers"], i_pr["hosted_providers"])
    if inc_is_curated and i_pr["billing_type"] not in ("unknown", "local_free"):
        for pk, pv in i_pr.items():
            if pk == "hosted_providers":
                continue
            if pv is not None:
                b_pr[pk] = pv
    elif b_pr["billing_type"] in ("local_free", "unknown") and i_pr["billing_type"] not in ("local_free", "unknown"):
        saved_hp = b_pr["hosted_providers"]
        base["pricing"] = copy.deepcopy(i_pr)
        base["pricing"]["hosted_providers"] = saved_hp
    else:
        for pk in (
            "input_per_1m_tokens",
            "output_per_1m_tokens",
            "cached_input_per_1m_tokens",
            "per_image",
            "per_video_second",
            "per_audio_minute",
            "per_1m_chars",
            "per_page",
            "per_1k_queries",
            "monthly_subscription_from",
            "sort_price_usd",
        ):
            if b_pr.get(pk) is None and i_pr.get(pk) is not None:
                b_pr[pk] = i_pr[pk]
        if i_pr.get("free_tier_available"):
            b_pr["free_tier_available"] = True

    # Hardware: HF hardware specs are preferred over cloud estimates (because of safetensors.total)
    b_hw, i_hw = base["hardware"], inc["hardware"]
    if inc_is_curated and i_hw["tier"] != "cloud_only":
        base["hardware"] = copy.deepcopy(i_hw)
    elif (b_hw["tier"] == "cloud_only" and i_hw["tier"] != "cloud_only") or (
        inc["_origin"] == "huggingface" and i_hw["tier"] != "cloud_only"
    ):
        base["hardware"] = copy.deepcopy(i_hw)

    # Flags
    base["flags"]["is_deprecated"] = bool(base["flags"]["is_deprecated"] or inc["flags"]["is_deprecated"])
    base["flags"]["is_uncensored"] = bool(base["flags"]["is_uncensored"] or inc["flags"]["is_uncensored"])
    base["flags"]["requires_access_approval"] = bool(
        base["flags"]["requires_access_approval"] or inc["flags"]["requires_access_approval"]
    )
    if not inc["flags"]["is_repack"]:
        base["flags"]["is_repack"] = False

    # Metrics
    base["metrics"]["hf_downloads"] = max(base["metrics"]["hf_downloads"], inc["metrics"]["hf_downloads"])
    base["metrics"]["hf_likes"] = max(base["metrics"]["hf_likes"], inc["metrics"]["hf_likes"])
    if inc["metrics"]["benchmarks"]:
        base["metrics"]["benchmarks"].update(inc["metrics"]["benchmarks"])

    # Links
    for lk, lv in inc["links"].items():
        if lv and (inc_is_curated or not base["links"].get(lk)):
            base["links"][lk] = lv

    # Descriptions & summaries (curated always wins)
    for tk in ("description_en", "description_uk", "summary_en", "summary_uk"):
        val = inc.get(tk)
        if val and isinstance(val, str) and val.strip():
            if inc_is_curated or not base.get(tk):
                base[tk] = val.strip()

    return base


def enforce_invariants(rec: dict[str, Any]) -> None:
    """Guarantee strict consistency between deployment, hardware, pricing, and license."""
    dep = rec["deployment"]
    avail = dep["availability"]
    hw = rec["hardware"]
    pr = rec["pricing"]

    # Mode reconciliation
    if dep["mode"] == "cloud":
        avail["local_weights"] = False
        hw["runnable_locally"] = False
        hw["tier"] = "cloud_only"
        hw["cpu_runnable"] = False
        hw["min_vram_gb"] = None
        hw["recommended_vram_gb"] = None
        hw["min_ram_gb"] = None
        hw["disk_gb"] = None
        hw["apple_silicon_ram_gb"] = None
        hw["moe_cpu_offload_friendly"] = False
        hw["quantizations"] = {
            "fp16_vram_gb": None,
            "q8_vram_gb": None,
            "q4_vram_gb": None,
            "iq4_vram_gb": None,
        }
    elif dep["mode"] == "local":
        avail["local_weights"] = True
        dep["is_open_weight"] = True
        hw["runnable_locally"] = True
        if hw["tier"] == "cloud_only":
            hw["tier"] = "gpu_8_12gb"
        if pr["billing_type"] == "unknown":
            pr["billing_type"] = "local_free"
        if pr["tier"] == "unknown":
            pr["tier"] = "local_free"
        if pr["billing_type"] == "local_free":
            pr["is_free"] = True
            pr["free_tier_available"] = True
            if pr["sort_price_usd"] is None:
                pr["sort_price_usd"] = 0.0
    elif dep["mode"] == "hybrid":
        if not avail["on_device_edge"]:
            avail["cloud_api"] = True
            avail["local_weights"] = True
            dep["is_open_weight"] = True
        if hw["tier"] == "cloud_only":
            hw["tier"] = "cpu_friendly" if avail["on_device_edge"] else "gpu_8_12gb"
            hw["runnable_locally"] = True
        else:
            hw["runnable_locally"] = True

    if hw["min_vram_gb"] is not None and hw["recommended_vram_gb"] is not None:
        if hw["min_vram_gb"] > hw["recommended_vram_gb"]:
            hw["recommended_vram_gb"] = hw["min_vram_gb"]

    if hw["tier"] == "cpu_friendly":
        hw["cpu_runnable"] = True

    # Pricing sanity
    if pr["tier"] in ("free", "local_free") or pr["billing_type"] in ("free", "local_free"):
        pr["is_free"] = True
        pr["free_tier_available"] = True
        if pr["sort_price_usd"] is None:
            pr["sort_price_usd"] = 0.0


def fmt_params(total_b: float | None, active_b: float | None, is_moe: bool) -> str | None:
    if not total_b or total_b <= 0:
        return None
    if total_b < 1.0:
        m = int(round(total_b * 1000))
        s = f"{m}M"
    elif total_b == int(total_b) or total_b >= 10:
        s = f"{total_b:.0f}B" if abs(total_b - round(total_b)) < 0.05 else f"{total_b:.1f}B"
    else:
        s = f"{total_b:.1f}B"
    if is_moe and active_b and active_b < total_b:
        a_str = f"{active_b:.0f}B" if abs(active_b - round(active_b)) < 0.05 else f"{active_b:.1f}B"
        return f"{s} MoE ({a_str} active)"
    return s


def fmt_params_uk(total_b: float | None, active_b: float | None, is_moe: bool) -> str | None:
    if not total_b or total_b <= 0:
        return None
    if total_b < 1.0:
        m = int(round(total_b * 1000))
        s = f"{m}M"
    elif abs(total_b - round(total_b)) < 0.05:
        s = f"{total_b:.0f}B"
    else:
        s = f"{total_b:.1f}B"
    if is_moe and active_b and active_b < total_b:
        a_str = f"{active_b:.0f}B" if abs(active_b - round(active_b)) < 0.05 else f"{active_b:.1f}B"
        return f"{s} MoE ({a_str} акт.)"
    return s


def fmt_context(ctx: int | None) -> str | None:
    if not ctx or ctx < 1024:
        return None
    if ctx >= 1_000_000:
        val = ctx / 1_000_000
        return f"{val:.0f}M" if abs(val - round(val)) < 0.05 else f"{val:.1f}M"
    val = ctx / 1000
    return f"{val:.0f}K"


def clean_text(text: str | None, max_len: int = MAX_RAW_DESC_CHARS) -> str | None:
    if not text or not isinstance(text, str):
        return None
    t = WS_RE.sub(" ", text).strip()
    if not t:
        return None
    # Strip markdown links [label](url) -> label
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"[`*_#]{1,3}", "", t)
    t = WS_RE.sub(" ", t).strip()
    if len(t) > max_len:
        cut = t[:max_len].rsplit(" ", 1)[0].rstrip(".,;:-")
        t = cut + "…"
    return t or None


def first_sentence(text: str, max_len: int = 210) -> str:
    t = WS_RE.sub(" ", text).strip()
    if len(t) <= max_len:
        return t
    # Try sentence boundary
    m = re.search(r"^(.{40,}?[.!?])(?:\s|$)", t[: max_len + 20])
    if m and len(m.group(1)) <= max_len:
        return m.group(1).strip()
    cut = t[: max_len - 1].rsplit(" ", 1)[0].rstrip(".,;:-")
    return cut + "…"


def sanitize_uk(text: str) -> str:
    """Guard against accidental Russian-only letters in Ukrainian text."""
    if not RUSSIAN_CHARS_RE.search(text):
        return text
    return (
        text.replace("ы", "и")
        .replace("Ы", "И")
        .replace("э", "е")
        .replace("Э", "Е")
        .replace("ё", "йо")
        .replace("Ё", "Йо")
        .replace("ъ", "'")
        .replace("Ъ", "'")
    )


def build_i18n(rec: dict[str, Any], company_name: str) -> dict[str, Any]:
    cat = rec["primary_category"]
    cat_en, cat_uk = CATEGORY_PHRASES.get(cat, ("AI model", "ШІ-модель"))
    mode = rec["deployment"]["mode"]
    avail = rec["deployment"]["availability"]
    hw_tier = rec["hardware"]["tier"]
    hw_en, hw_uk = HW_TIER_PHRASES.get(hw_tier, ("local hardware", "локальне залізо"))
    specs = rec["specs"]
    pr = rec["pricing"]

    p_en = fmt_params(specs["params_total_b"], specs["params_active_b"], specs["is_moe"])
    p_uk = fmt_params_uk(specs["params_total_b"], specs["params_active_b"], specs["is_moe"])
    ctx = fmt_context(specs["context_length"]) if cat in ("llm", "reasoning", "coding", "multimodal_vlm", "search_agent") else None

    # Build generated English summary
    spec_bits_en = []
    if p_en:
        spec_bits_en.append(p_en)
    if ctx:
        spec_bits_en.append(f"{ctx} ctx")
    spec_str_en = f" ({', '.join(spec_bits_en)})" if spec_bits_en else ""

    if mode == "cloud":
        if pr["billing_type"] == "subscription" and pr["monthly_subscription_from"]:
            dep_en = f"Cloud subscription (from ${pr['monthly_subscription_from']:g}/mo)."
        elif pr["is_free"]:
            dep_en = "Free cloud service."
        else:
            dep_en = "Cloud API."
    elif mode == "hybrid":
        if avail.get("on_device_edge") and not avail.get("local_weights"):
            dep_en = "On-device & cloud hybrid."
        else:
            dep_en = f"Cloud API & local ({hw_en})."
    else:
        dep_en = f"Local open-weight ({hw_en})."

    gen_sum_en = f"{cat_en} by {company_name}{spec_str_en}. {dep_en}"

    # Build generated Ukrainian summary
    spec_bits_uk = []
    if p_uk:
        spec_bits_uk.append(p_uk)
    if ctx:
        spec_bits_uk.append(f"{ctx} конт.")
    spec_str_uk = f" ({', '.join(spec_bits_uk)})" if spec_bits_uk else ""

    if mode == "cloud":
        if pr["billing_type"] == "subscription" and pr["monthly_subscription_from"]:
            dep_uk = f"Підписка від ${pr['monthly_subscription_from']:g}/міс."
        elif pr["is_free"]:
            dep_uk = "Безплатний хмарний сервіс."
        else:
            dep_uk = "Хмарний API."
    elif mode == "hybrid":
        if avail.get("on_device_edge") and not avail.get("local_weights"):
            dep_uk = "На пристрої та у хмарі."
        else:
            dep_uk = f"Хмара та локально ({hw_uk})."
    else:
        dep_uk = f"Локально ({hw_uk})."

    gen_sum_uk = sanitize_uk(f"{cat_uk} від {company_name}{spec_str_uk}. {dep_uk}")

    raw_desc_en = clean_text(rec.get("description_en"))
    raw_desc_uk = clean_text(rec.get("description_uk"))
    if raw_desc_uk:
        raw_desc_uk = sanitize_uk(raw_desc_uk)

    # Prefer curated summary/description
    cur_sum_en = clean_text(rec.get("summary_en"), max_len=240)
    cur_sum_uk = clean_text(rec.get("summary_uk"), max_len=240)
    if cur_sum_uk:
        cur_sum_uk = sanitize_uk(cur_sum_uk)

    if rec.get("_curated"):
        sum_en = cur_sum_en or (first_sentence(raw_desc_en) if raw_desc_en else gen_sum_en)
        sum_uk = cur_sum_uk or (first_sentence(raw_desc_uk) if raw_desc_uk else gen_sum_uk)
    else:
        sum_en = cur_sum_en or gen_sum_en
        sum_uk = cur_sum_uk or (first_sentence(raw_desc_uk) if (raw_desc_uk and CYRILLIC_RE.search(raw_desc_uk)) else gen_sum_uk)

    # Ensure Ukrainian summary strictly contains Cyrillic
    if not CYRILLIC_RE.search(sum_uk):
        sum_uk = gen_sum_uk

    return {
        "summary": {"en": sum_en, "uk": sum_uk},
        "description": {
            "en": raw_desc_en or sum_en,
            "uk": raw_desc_uk if (raw_desc_uk and CYRILLIC_RE.search(raw_desc_uk)) else sum_uk,
        },
    }


def resolve_provider_logo(
    provider_id: str,
    provider_type: str,
    icons_manifest: dict[str, Any],
) -> dict[str, Any]:
    prov_icons: dict[str, Any] = icons_manifest.get("providers", {})
    fallbacks: dict[str, Any] = icons_manifest.get("fallbacks", {})

    for cand in (provider_id, provider_id.replace("-", ""), provider_id.replace("_", "-")):
        if cand in prov_icons:
            return dict(prov_icons[cand])

    fb = fallbacks.get("community") if provider_type == "community" else fallbacks.get("generic_ai")
    if not fb:
        fb = next(iter(fallbacks.values()))
    return dict(fb)


def resolve_model_logo(
    rec: dict[str, Any],
    provider_id: str,
    company_logo: dict[str, Any],
    icons_manifest: dict[str, Any],
    compiled_rules: list[tuple[re.Pattern[str], str | None, str]],
) -> dict[str, Any]:
    model_icons: dict[str, Any] = icons_manifest.get("models", {})
    hay_primary = f"{provider_id}/{rec['slug']}"
    hay_name = rec["name"]

    for pat, req_prov, icon_key in compiled_rules:
        if req_prov and req_prov != provider_id:
            continue
        if icon_key not in model_icons:
            continue
        if pat.search(hay_primary) or pat.search(rec["slug"]) or pat.search(hay_name):
            out = dict(model_icons[icon_key])
            out["inherits_provider_logo"] = False
            return out

    # Direct family lookup fallback (only if family matches a distinct model icon)
    fam = (rec.get("family") or "").lower()
    if fam and fam in model_icons:
        out = dict(model_icons[fam])
        out["inherits_provider_logo"] = False
        return out

    inherited = dict(company_logo)
    inherited["inherits_provider_logo"] = True
    return inherited


def build_company_info(
    provider_id: str,
    providers_meta: dict[str, Any],
    icons_manifest: dict[str, Any],
) -> dict[str, Any]:
    meta = providers_meta.get(provider_id)
    if meta:
        p_type = meta.get("type", "company")
        logo = resolve_provider_logo(provider_id, p_type, icons_manifest)
        desc = meta.get("description") or {
            "en": f"{meta.get('name', provider_id)} AI organization.",
            "uk": f"ШІ-організація {meta.get('name', provider_id)}.",
        }
        return {
            "id": provider_id,
            "name": meta.get("name") or provider_id,
            "type": p_type,
            "country": meta.get("country"),
            "website": clean_url(meta.get("website")),
            "description": {
                "en": desc.get("en") or f"{meta.get('name', provider_id)} AI organization.",
                "uk": sanitize_uk(desc.get("uk") or f"ШІ-організація {meta.get('name', provider_id)}."),
            },
            "logo": logo,
        }

    # Unknown org/user -> clean community or org fallback
    has_direct_icon = provider_id in icons_manifest.get("providers", {})
    p_type = "company" if has_direct_icon else "community"
    logo = resolve_provider_logo(provider_id, p_type, icons_manifest)
    display_name = provider_id.replace("-", " ").replace("_", " ").title() if len(provider_id) > 3 else provider_id.upper()
    return {
        "id": provider_id,
        "name": display_name,
        "type": p_type,
        "country": None,
        "website": f"https://huggingface.co/{provider_id}" if p_type == "community" else None,
        "description": {
            "en": f"Open-source AI contributor ({provider_id})." if p_type == "community" else f"AI model developer ({display_name}).",
            "uk": (
                f"Незалежний автор відкритих ШІ-моделей ({provider_id})."
                if p_type == "community"
                else f"Розробник ШІ-моделей ({display_name})."
            ),
        },
        "logo": logo,
    }


def trim_to_target_scale(
    records: list[dict[str, Any]],
    providers_meta: dict[str, Any],
    max_total: int = TARGET_MAX_MODELS,
) -> tuple[list[dict[str, Any]], int]:
    """Gently trim lowest-priority HF-only long-tail models if total > max_total."""
    if len(records) <= max_total:
        return records, 0

    cat_counts = Counter(r["primary_category"] for r in records)
    excess = len(records) - max_total

    # Score trimmable candidates (lower score = trimmed first)
    trimmable: list[tuple[tuple[int, int, int, int, str], int]] = []
    for idx, r in enumerate(records):
        # Never trim cloud, hybrid, curated, or flagship-matching models
        if r["_curated"] or r["deployment"]["mode"] in ("cloud", "hybrid"):
            continue
        hay = f"{r['id']} {r['name']}"
        if PROTECTED_PATTERNS.search(hay):
            continue
        is_repack = 1 if r["flags"]["is_repack"] else 0
        is_known_org = 1 if r["provider_id"] in providers_meta else 0
        dls = r["metrics"]["hf_downloads"]
        likes = r["metrics"]["hf_likes"]
        # Sort ascending: repack first (0), unknown org first (0), lowest downloads first
        priority = (1 - is_repack, is_known_org, dls, likes, r["id"])
        trimmable.append((priority, idx))

    trimmable.sort(key=lambda x: x[0])

    # Keep healthy per-category floor so all 23 categories remain rich
    CAT_FLOOR = 80
    drop_indices: set[int] = set()
    for _, idx in trimmable:
        if len(drop_indices) >= excess:
            break
        cat = records[idx]["primary_category"]
        if cat_counts[cat] <= CAT_FLOOR:
            continue
        drop_indices.add(idx)
        cat_counts[cat] -= 1

    # Second pass if still above max_total (lower floor to 40)
    if len(drop_indices) < excess:
        for _, idx in trimmable:
            if len(drop_indices) >= excess:
                break
            if idx in drop_indices:
                continue
            cat = records[idx]["primary_category"]
            if cat_counts[cat] <= 40:
                continue
            drop_indices.add(idx)
            cat_counts[cat] -= 1

    kept = [r for idx, r in enumerate(records) if idx not in drop_indices]
    return kept, len(drop_indices)


def compact_logo_for_index(logo: dict[str, Any]) -> dict[str, Any]:
    """Compact LogoRef for catalog.index.json (keeps dark-mode + mono/color paths without long CDN URLs)."""
    out = {
        "local_mono": logo["local_mono"],
        "local_color": logo["local_color"],
        "monochrome_dark": bool(logo["monochrome_dark"]),
        "has_color_variant": bool(logo["has_color_variant"]),
    }
    if logo.get("icon_id"):
        out["icon_id"] = logo["icon_id"]
    if "inherits_provider_logo" in logo:
        out["inherits_provider_logo"] = bool(logo["inherits_provider_logo"])
    return out


def to_full_model(rec: dict[str, Any], company: dict[str, Any], model_logo: dict[str, Any], i18n: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": rec["id"],
        "slug": rec["slug"],
        "name": rec["name"],
        "family": rec["family"],
        "hugging_face_id": rec["hugging_face_id"],
        "openrouter_id": rec["openrouter_id"],
        "company": company,
        "logo": model_logo,
        "primary_category": rec["primary_category"],
        "tasks": rec["tasks"],
        "modalities": rec["modalities"],
        "capabilities": rec["capabilities"],
        "deployment": rec["deployment"],
        "license": rec["license"],
        "specs": rec["specs"],
        "pricing": rec["pricing"],
        "hardware": rec["hardware"],
        "flags": rec["flags"],
        "metrics": rec["metrics"],
        "i18n": i18n,
        "links": rec["links"],
        "sources": rec["sources"],
        "tags": rec["tags"],
    }


def to_index_model(full: dict[str, Any], use_string_logos: bool = False) -> dict[str, Any]:
    comp = full["company"]
    dep = full["deployment"]
    specs = full["specs"]
    pr = full["pricing"]
    hw = full["hardware"]
    lic = full["license"]
    caps_list = [k for k in CAPABILITY_KEYS if full["capabilities"].get(k)]

    if use_string_logos:
        prov_logo: Any = comp["logo"]["local_color"]
        mod_logo: Any = full["logo"]["local_color"]
    else:
        prov_logo = compact_logo_for_index(comp["logo"])
        mod_logo = compact_logo_for_index(full["logo"])

    item: dict[str, Any] = {
        "id": full["id"],
        "slug": full["slug"],
        "name": full["name"],
        "provider_id": comp["id"],
        "provider_name": comp["name"],
        "provider_logo": prov_logo,
        "logo": mod_logo,
        "deployment_mode": dep["mode"],
        "is_open_weight": dep["is_open_weight"],
        "primary_category": full["primary_category"],
        "tasks": full["tasks"],
        "modalities_in": full["modalities"]["input"],
        "modalities_out": full["modalities"]["output"],
        "capabilities": caps_list,
        "pricing_tier": pr["tier"],
        "billing_type": pr["billing_type"],
        "is_free": pr["is_free"],
        "hardware_tier": hw["tier"],
        "cpu_runnable": hw["cpu_runnable"],
        "license_group": lic["group"],
        "flags": full["flags"],
        "hf_downloads": full["metrics"]["hf_downloads"],
        "summary": full["i18n"]["summary"],
    }
    # Optional fields: include only when non-null to keep catalog.index.json ultra-lean (<3.5 MB raw)
    optional_fields = (
        ("family", full["family"]),
        ("context_length", specs["context_length"]),
        ("params_total_b", specs["params_total_b"]),
        ("params_active_b", specs["params_active_b"]),
        ("sort_price_usd", pr["sort_price_usd"]),
        ("input_per_1m", pr["input_per_1m_tokens"]),
        ("output_per_1m", pr["output_per_1m_tokens"]),
        ("per_image", pr["per_image"]),
        ("per_video_second", pr["per_video_second"]),
        ("min_vram_gb", hw["min_vram_gb"]),
        ("min_ram_gb", hw["min_ram_gb"]),
        ("commercial_use", lic["commercial_use"]),
        ("release_date", specs["release_date"]),
    )
    for k, v in optional_fields:
        if v is not None:
            item[k] = v
    if use_string_logos:
        if comp["logo"]["monochrome_dark"] and not comp["logo"]["has_color_variant"]:
            item["provider_logo_mono_dark"] = True
        if full["logo"]["monochrome_dark"] and not full["logo"]["has_color_variant"]:
            item["logo_mono_dark"] = True
    return item


def write_json(path: Path, data: Any, pretty: bool = False) -> tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if pretty:
        text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    else:
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    gz = gzip.compress(raw, compresslevel=9)
    return len(raw), len(gz)


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge raw sources and build static ai-models-catalog bundle")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root directory",
    )
    parser.add_argument(
        "--max-models",
        type=int,
        default=TARGET_MAX_MODELS,
        help=f"Maximum total models after gentle tail trim (default: {TARGET_MAX_MODELS})",
    )
    args = parser.parse_args()
    root: Path = args.root.resolve()
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Load reference files
    aliases_doc = load_json(root / "overrides" / "org-aliases.json")
    org_aliases = {k.lower(): v for k, v in (aliases_doc.get("org_aliases") or {}).items()}
    family_patterns = [
        (p["family"], p.get("provider_hint"), re.compile(p["pattern"], re.IGNORECASE))
        for p in (aliases_doc.get("model_family_patterns") or [])
    ]

    providers_meta = load_json(root / "overrides" / "providers-meta.json")
    icons_manifest = load_json(root / "build" / "icons_manifest.json")
    compiled_icon_rules = [
        (re.compile(r["pattern"], re.IGNORECASE), r.get("provider"), r["model_icon"])
        for r in (icons_manifest.get("family_rules") or [])
    ]

    raw_cloud = load_json(root / "build" / "raw_cloud.json").get("models", [])
    raw_hf = load_json(root / "build" / "raw_hf.json").get("models", [])

    curated_path = root / "overrides" / "curated-models.json"
    raw_curated: list[dict[str, Any]] = []
    if curated_path.exists():
        cdoc = load_json(curated_path)
        raw_curated = cdoc if isinstance(cdoc, list) else (cdoc.get("models") or [])
    else:
        print("[WARN] overrides/curated-models.json not found — proceeding without curated overrides.")

    print(f"Loaded inputs: cloud={len(raw_cloud)}, hf={len(raw_hf)}, curated={len(raw_curated)}")

    # 2. Index & Deduplicate: Cloud -> HF -> Curated
    records: list[dict[str, Any]] = []
    by_id: dict[str, int] = {}
    by_hf_id: dict[str, int] = {}
    by_or_id: dict[str, int] = {}
    by_fuzzy: dict[tuple[str, str], int] = {}

    def register_indexes(idx: int, rec: dict[str, Any]) -> None:
        by_id[rec["id"]] = idx
        if rec.get("hugging_face_id"):
            by_hf_id[rec["hugging_face_id"].lower()] = idx
        if rec.get("openrouter_id"):
            by_or_id[rec["openrouter_id"].lower()] = idx
        by_fuzzy[(rec["provider_id"], fuzzy_slug_key(rec["slug"]))] = idx

    def find_match(rec: dict[str, Any], allow_fuzzy: bool = True) -> int | None:
        if rec.get("hugging_face_id"):
            hit = by_hf_id.get(rec["hugging_face_id"].lower())
            if hit is not None:
                return hit
        if rec.get("openrouter_id"):
            hit = by_or_id.get(rec["openrouter_id"].lower())
            if hit is not None:
                return hit
        if rec["id"] in by_id:
            return by_id[rec["id"]]
        for mk in rec.get("_match_keys") or []:
            mk_l = str(mk).strip().lower()
            if mk_l in by_id:
                return by_id[mk_l]
            if mk_l in by_hf_id:
                return by_hf_id[mk_l]
            if mk_l in by_or_id:
                return by_or_id[mk_l]
        if allow_fuzzy:
            hit = by_fuzzy.get((rec["provider_id"], fuzzy_slug_key(rec["slug"])))
            if hit is not None:
                return hit
        return None

    cloud_merged_dupes = 0
    for item in raw_cloud:
        n = normalize_raw_record(item, "cloud", org_aliases, providers_meta, family_patterns)
        hit = find_match(n, allow_fuzzy=True)
        if hit is not None:
            merge_two_records(records[hit], n)
            register_indexes(hit, records[hit])
            cloud_merged_dupes += 1
        else:
            idx = len(records)
            records.append(n)
            register_indexes(idx, n)

    hf_merged_to_hybrid = 0
    for item in raw_hf:
        n = normalize_raw_record(item, "huggingface", org_aliases, providers_meta, family_patterns)
        hit = find_match(n, allow_fuzzy=True)
        if hit is not None:
            merge_two_records(records[hit], n)
            register_indexes(hit, records[hit])
            hf_merged_to_hybrid += 1
        else:
            idx = len(records)
            records.append(n)
            register_indexes(idx, n)

    curated_enriched = 0
    curated_inserted = 0
    curated_skipped = 0
    for item in raw_curated:
        n = normalize_raw_record(item, "curated", org_aliases, providers_meta, family_patterns)
        hit = find_match(n, allow_fuzzy=True)
        if hit is not None:
            merge_two_records(records[hit], n, inc_is_curated=True)
            register_indexes(hit, records[hit])
            curated_enriched += 1
        elif n["_merge_strategy"] == "enrich_if_exists":
            curated_skipped += 1
        else:
            idx = len(records)
            records.append(n)
            register_indexes(idx, n)
            curated_inserted += 1

    print(
        f"After cross-source dedup: {len(records)} models "
        f"(cloud_dupes={cloud_merged_dupes}, hf_matched_cloud={hf_merged_to_hybrid}, "
        f"curated_enriched={curated_enriched}, curated_inserted={curated_inserted}, curated_skipped={curated_skipped})"
    )

    # 3. Enforce invariants before trimming
    for r in records:
        enforce_invariants(r)

    # 4. Gentle tail trim if above max_models
    records, trimmed = trim_to_target_scale(records, providers_meta, max_total=args.max_models)
    if trimmed:
        print(f"Trimmed {trimmed} lowest-download local-tail models -> {len(records)} total models")

    # 5. Deterministic sort by id
    records.sort(key=lambda r: r["id"])

    # 6. Build full model records, company directory, and logos
    company_cache: dict[str, dict[str, Any]] = {}
    full_models: list[dict[str, Any]] = []
    prov_model_counts: Counter[str] = Counter()
    prov_categories: dict[str, set[str]] = defaultdict(set)

    for r in records:
        pid = r["provider_id"]
        if pid not in company_cache:
            company_cache[pid] = build_company_info(pid, providers_meta, icons_manifest)
        comp = company_cache[pid]
        mod_logo = resolve_model_logo(r, pid, comp["logo"], icons_manifest, compiled_icon_rules)
        i18n = build_i18n(r, comp["name"])
        full = to_full_model(r, comp, mod_logo, i18n)
        full_models.append(full)
        prov_model_counts[pid] += 1
        prov_categories[pid].add(r["primary_category"])

    # 7. Build providers.json (all active providers in catalog)
    providers_list: list[dict[str, Any]] = []
    for pid in sorted(company_cache.keys()):
        c = dict(company_cache[pid])
        c["model_count"] = prov_model_counts[pid]
        c["categories"] = sorted(prov_categories[pid])
        providers_list.append(c)

    # 8. Build catalog.index.json (auto-choose compact LogoRef vs string logos to stay < 3.5 MB raw & < 500 KB gz)
    index_models = [to_index_model(m, use_string_logos=False) for m in full_models]
    index_doc = {
        "version": SCHEMA_VERSION,
        "generated_at": now_iso,
        "total": len(index_models),
        "models": index_models,
    }
    test_raw = json.dumps(index_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    test_gz = gzip.compress(test_raw, compresslevel=9)
    if len(test_raw) > 3_450_000 or len(test_gz) > 500_000:
        print(
            f"[INFO] catalog.index.json with object logos was {len(test_raw)/1e6:.2f} MB raw / "
            f"{len(test_gz)/1024:.1f} KB gz; switching index logos to compact string paths."
        )
        index_models = [to_index_model(m, use_string_logos=True) for m in full_models]
        index_doc["models"] = index_models

    # 9. Write static data/ files
    data_dir = root / "data"
    by_cat_dir = data_dir / "by-category"
    by_prov_dir = data_dir / "by-provider"

    # Clean stale split files so removed providers don't linger
    if by_prov_dir.exists():
        for old_f in by_prov_dir.glob("*.json"):
            old_f.unlink()

    idx_raw_b, idx_gz_b = write_json(data_dir / "catalog.index.json", index_doc, pretty=False)

    full_doc = {
        "version": SCHEMA_VERSION,
        "generated_at": now_iso,
        "total": len(full_models),
        "models": full_models,
    }
    full_raw_b, full_gz_b = write_json(data_dir / "catalog.full.json", full_doc, pretty=False)

    prov_doc = {
        "version": SCHEMA_VERSION,
        "generated_at": now_iso,
        "total": len(providers_list),
        "providers": providers_list,
    }
    prov_raw_b, prov_gz_b = write_json(data_dir / "providers.json", prov_doc, pretty=True)

    # Split by-category (all 23 canonical categories)
    by_cat_buckets: dict[str, list[dict[str, Any]]] = {c: [] for c in CANONICAL_CATEGORIES}
    for m in full_models:
        by_cat_buckets[m["primary_category"]].append(m)

    cat_files: dict[str, str] = {}
    for cat in CANONICAL_CATEGORIES:
        cdoc = {
            "version": SCHEMA_VERSION,
            "generated_at": now_iso,
            "category": cat,
            "total": len(by_cat_buckets[cat]),
            "models": by_cat_buckets[cat],
        }
        write_json(by_cat_dir / f"{cat}.json", cdoc, pretty=False)
        cat_files[cat] = f"data/by-category/{cat}.json"

    # Split by-provider (all providers with >= 5 models)
    by_prov_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in full_models:
        by_prov_buckets[m["company"]["id"]].append(m)

    prov_files: dict[str, str] = {}
    for pid in sorted(by_prov_buckets.keys()):
        if len(by_prov_buckets[pid]) < 5:
            continue
        pdoc = {
            "version": SCHEMA_VERSION,
            "generated_at": now_iso,
            "provider": company_cache[pid],
            "total": len(by_prov_buckets[pid]),
            "models": by_prov_buckets[pid],
        }
        write_json(by_prov_dir / f"{pid}.json", pdoc, pretty=False)
        prov_files[pid] = f"data/by-provider/{pid}.json"

    # Counts & manifest.json
    counts_by_category = {c: len(by_cat_buckets[c]) for c in CANONICAL_CATEGORIES}
    counts_by_deployment = dict(sorted(Counter(m["deployment"]["mode"] for m in full_models).items()))
    counts_by_hardware = dict(sorted(Counter(m["hardware"]["tier"] for m in full_models).items()))

    manifest_doc = {
        "version": SCHEMA_VERSION,
        "generated_at": now_iso,
        "languages": ["en", "uk"],
        "total_models": len(full_models),
        "total_providers": len(providers_list),
        "lobe_icons_version": icons_manifest.get("lobe_icons_version"),
        "icons_cdn_base": icons_manifest.get("cdn_base"),
        "counts_by_category": counts_by_category,
        "counts_by_deployment": counts_by_deployment,
        "counts_by_hardware_tier": counts_by_hardware,
        "files": {
            "manifest": "data/manifest.json",
            "filters": "data/filters.json",
            "providers": "data/providers.json",
            "catalog_index": "data/catalog.index.json",
            "catalog_full": "data/catalog.full.json",
            "schema": "schema/model.schema.json",
            "by_category": cat_files,
            "by_provider": prov_files,
        },
        "file_sizes_bytes": {
            "catalog_index_raw": idx_raw_b,
            "catalog_index_gzip": idx_gz_b,
            "catalog_full_raw": full_raw_b,
            "catalog_full_gzip": full_gz_b,
            "providers_raw": prov_raw_b,
            "providers_gzip": prov_gz_b,
        },
    }
    write_json(data_dir / "manifest.json", manifest_doc, pretty=True)

    print(
        f"\nBuilt static catalog successfully:\n"
        f"  Total models       : {len(full_models)}\n"
        f"  Total providers    : {len(providers_list)} (split >=5 models: {len(prov_files)})\n"
        f"  Deployment modes   : {counts_by_deployment}\n"
        f"  catalog.index.json : {idx_raw_b/(1024*1024):.2f} MB raw | {idx_gz_b/1024:.1f} KB gzipped\n"
        f"  catalog.full.json  : {full_raw_b/(1024*1024):.2f} MB raw | {full_gz_b/1024:.1f} KB gzipped\n"
        f"  providers.json     : {prov_raw_b/1024:.1f} KB raw | {prov_gz_b/1024:.1f} KB gzipped"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
