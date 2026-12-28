#!/usr/bin/env python3
"""
Standalone read-only QA audit script for ai-models-catalog.
Python 3 standard library only (zero external dependencies).

Checks:
  1. File presence, valid JSON, and raw + gzipped size budgets (GitHub Pages / jsDelivr).
  2. Total model count (2,500-4,000), breakdown by deployment_mode, primary_category, hardware_tier.
  3. Cross-file consistency (manifest, filters, providers, catalog.index, catalog.full,
     by-category/*.json, by-provider/*.json) & deterministic sorting.
  4. Canonical enum validation & logical invariants (deployment vs hardware vs pricing).
  5. SVG validation: zero broken local paths, forward slashes, valid XML, and monochrome_dark audit.
  6. Bilingual en + uk text quality (presence, Cyrillic in uk, Russianism / placeholder check).
  7. Anti-repack-flood & deduplication audit (no duplicate GGUF/MLX/ONNX floods, no mis-tagged 3D LLMs).
  8. Flagship model spot-checks (20 flagship families/models from CONTRACT & brief).

Usage:
  python scripts/qa_audit.py [--root PATH] [--json OUT.json] [--verbose]
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Canonical enums from CONTRACT.md Section 2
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

KNOWN_REPACKERS = {
    "unsloth",
    "bartowski",
    "mradermacher",
    "quantstack",
    "lmstudio-community",
    "mlx-community",
    "onnx-community",
    "xenova",
    "comfy-org",
    "thebloke",
    "maziyarpanahi",
    "ggml-org",
    "atomicchat",
    "sc117",
    "argmaxinc",
    "audio-cpp",
}

MAX_RAW_FILE_BYTES = 20 * 1024 * 1024       # 20 MB jsDelivr / GitHub limit
INDEX_RAW_TARGET_BYTES = 3_500_000          # 3.5 MB soft target
INDEX_GZIP_LIMIT_BYTES = 500 * 1024         # 500 KB gzipped target
TARGET_MIN_MODELS = 2500
TARGET_MAX_MODELS = 4000

REPACK_SUFFIX_RE = re.compile(
    r"(?:[-_.](?:gguf|mlx|onnx|awq|gptq|exl2|fp8|fp16|bf16|int4|int8|nf4|"
    r"q[2-8]_[0km](?:_[sml])?|iq[1-4]_[a-z0-9]+|[2-8]bit|nvfp4|mxfp4|"
    r"abliterated|uncensored|comfyui|coreml|openvino|bnb|bitsandbytes|quant|quantized))+$",
    re.IGNORECASE,
)

CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
RUSSIAN_ONLY_CHARS_RE = re.compile(r"[ыэъёЫЭЪЁ]")
PLACEHOLDER_RE = re.compile(r"\b(?:None|undefined|TODO|FIXME|NaN)\b|\{[a-zA-Z0-9_]+\}")

# Colors considered non-chromatic (monochrome) in SVG inspection
MONO_COLOR_WORDS = {
    "", "none", "transparent", "currentcolor", "inherit",
    "black", "#000", "#000000", "#0000", "#000000ff",
    "white", "#fff", "#ffffff", "#ffff", "#ffffffff",
}
HEX_COLOR_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
RGB_COLOR_RE = re.compile(r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)")
STYLE_PROP_RE = re.compile(r"\b(fill|stroke|stop-color)\s*:\s*([^;\"']+)", re.IGNORECASE)


class AuditReport:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.info: list[str] = []
        self.metrics: dict[str, Any] = {}

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def note(self, msg: str) -> None:
        self.info.append(msg)


def load_json(path: Path, report: AuditReport) -> Any | None:
    if not path.exists():
        report.error(f"Missing required file: {path}")
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        report.error(f"Invalid JSON in {path}: {exc}")
        return None


def extract_model_list(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("models", "items", "data"):
            if isinstance(data.get(key), list):
                return data[key]
    return []


def extract_provider_list(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("providers", "items", "data"):
            if isinstance(data.get(key), list):
                return data[key]
        # Handle dict keyed by provider_id
        if all(isinstance(v, dict) for v in data.values()):
            out = []
            for k, v in data.items():
                item = dict(v)
                item.setdefault("id", k)
                out.append(item)
            return out
    return []


def fmt_bytes(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


def is_chromatic_color(raw: str) -> bool:
    """Return True if a CSS/SVG color string has noticeable chroma (non-grayscale)."""
    c = raw.strip().lower()
    if c in MONO_COLOR_WORDS or c.startswith("url("):
        return False
    m = HEX_COLOR_RE.match(c)
    if m:
        h = m.group(1)
        if len(h) in (3, 4):
            r, g, b = int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16)
        else:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        # Near-grayscale tolerance <= 18
        return (max(r, g, b) - min(r, g, b)) > 18
    m_rgb = RGB_COLOR_RE.match(c)
    if m_rgb:
        r, g, b = int(m_rgb.group(1)), int(m_rgb.group(2)), int(m_rgb.group(3))
        return (max(r, g, b) - min(r, g, b)) > 18
    # Named non-gray CSS color
    if c in {"gray", "grey", "darkgray", "darkgrey", "lightgray", "lightgrey", "dimgray", "dimgrey", "silver"}:
        return False
    return True


def inspect_svg_file(svg_path: Path) -> dict[str, Any]:
    """Validate SVG XML structure and inspect color/monochrome characteristics."""
    res: dict[str, Any] = {
        "exists": svg_path.exists(),
        "valid_xml": False,
        "root_is_svg": False,
        "size_bytes": 0,
        "has_chromatic_colors": False,
        "has_gradients": False,
        "colors_found": [],
        "error": None,
    }
    if not svg_path.exists():
        res["error"] = "file not found"
        return res
    raw_bytes = svg_path.read_bytes()
    res["size_bytes"] = len(raw_bytes)
    if len(raw_bytes) == 0:
        res["error"] = "empty file"
        return res
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        res["error"] = f"utf-8 decode error: {exc}"
        return res
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        res["error"] = f"XML parse error: {exc}"
        return res

    res["valid_xml"] = True
    tag_local = root.tag.split("}")[-1].lower()
    res["root_is_svg"] = tag_local == "svg"
    if not res["root_is_svg"]:
        res["error"] = f"root tag is <{tag_local}>, expected <svg>"

    chromatic_colors: set[str] = set()
    for elem in root.iter():
        el_tag = elem.tag.split("}")[-1].lower()
        if el_tag in ("lineargradient", "radialgradient"):
            res["has_gradients"] = True
        for attr in ("fill", "stroke", "stop-color"):
            val = elem.attrib.get(attr)
            if val and is_chromatic_color(val):
                chromatic_colors.add(val.strip())
        style = elem.attrib.get("style", "")
        if style:
            for _, val in STYLE_PROP_RE.findall(style):
                if is_chromatic_color(val):
                    chromatic_colors.add(val.strip())
        if el_tag == "style" and elem.text:
            for _, val in STYLE_PROP_RE.findall(elem.text):
                if is_chromatic_color(val):
                    chromatic_colors.add(val.strip())

    res["colors_found"] = sorted(chromatic_colors)
    res["has_chromatic_colors"] = len(chromatic_colors) > 0
    return res


def get_nested(obj: dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = obj
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur


def audit_file_sizes(root: Path, report: AuditReport) -> dict[str, dict[str, Any]]:
    data_dir = root / "data"
    size_summary: dict[str, dict[str, Any]] = {}
    if not data_dir.exists():
        report.error("data/ directory does not exist!")
        return size_summary

    json_files = sorted(data_dir.rglob("*.json"))
    for p in json_files:
        rel = p.relative_to(root).as_posix()
        raw = p.read_bytes()
        gz = gzip.compress(raw, compresslevel=9)
        size_summary[rel] = {
            "raw_bytes": len(raw),
            "gzip_bytes": len(gz),
            "raw_human": fmt_bytes(len(raw)),
            "gzip_human": fmt_bytes(len(gz)),
        }
        if len(raw) >= MAX_RAW_FILE_BYTES:
            report.error(f"File exceeds 20 MB jsDelivr limit: {rel} ({fmt_bytes(len(raw))})")
        if rel == "data/catalog.index.json":
            if len(gz) > INDEX_GZIP_LIMIT_BYTES:
                report.error(
                    f"data/catalog.index.json gzipped size {fmt_bytes(len(gz))} exceeds 500 KB budget!"
                )
            elif len(raw) > INDEX_RAW_TARGET_BYTES:
                report.warn(
                    f"data/catalog.index.json raw size {fmt_bytes(len(raw))} exceeds 3.5 MB soft target "
                    f"(gzipped: {fmt_bytes(len(gz))} OK)"
                )

    report.metrics["file_sizes"] = {
        k: v for k, v in size_summary.items()
        if not k.startswith("data/by-category/") and not k.startswith("data/by-provider/")
    }
    report.metrics["total_data_json_files"] = len(json_files)
    report.metrics["max_raw_data_file"] = max(
        ((k, v["raw_bytes"]) for k, v in size_summary.items()),
        key=lambda x: x[1],
        default=("none", 0),
    )
    return size_summary


def audit_filters(filters: Any, report: AuditReport) -> None:
    if not isinstance(filters, dict):
        report.error("data/filters.json must be a JSON object.")
        return

    def check_bilingual_entries(section_key: str, expected_ids: set[str] | None = None) -> None:
        sec = filters.get(section_key)
        if sec is None:
            report.warn(f"data/filters.json missing key '{section_key}'")
            return
        ids_found: set[str] = set()
        items = sec if isinstance(sec, list) else list(sec.values()) if isinstance(sec, dict) else []
        if isinstance(sec, dict):
            ids_found = set(sec.keys())
        for it in items:
            if not isinstance(it, dict):
                continue
            item_id = it.get("id")
            if item_id:
                ids_found.add(item_id)
            label = it.get("label") or it.get("name")
            desc = it.get("description")
            if isinstance(label, dict):
                if not label.get("en") or not label.get("uk"):
                    report.error(f"filters.json[{section_key}][{item_id}] missing en/uk label")
                else:
                    uk_check = str(label["uk"]) + " " + (str(desc.get("uk", "")) if isinstance(desc, dict) else "")
                    if not CYRILLIC_RE.search(uk_check):
                        report.warn(f"filters.json[{section_key}][{item_id}] uk label/desc has no Cyrillic: {label['uk']!r}")
        if expected_ids is not None:
            missing = expected_ids - ids_found
            if missing:
                report.error(f"filters.json[{section_key}] missing canonical IDs: {sorted(missing)}")

    # Flexible key lookup (e.g. categories vs primary_categories)
    cat_key = "categories" if "categories" in filters else "primary_categories"
    check_bilingual_entries(cat_key, CANONICAL_CATEGORY_SET)
    check_bilingual_entries("hardware_tiers", HARDWARE_TIERS)
    check_bilingual_entries("deployment_modes", DEPLOYMENT_MODES)
    check_bilingual_entries("pricing_tiers", PRICING_TIERS)
    check_bilingual_entries("billing_types", BILLING_TYPES)
    check_bilingual_entries("license_groups", LICENSE_GROUPS)
    check_bilingual_entries("modalities", MODALITIES)


def audit_logos_and_svgs(
    root: Path,
    full_models: list[dict[str, Any]],
    index_models: list[dict[str, Any]],
    providers: list[dict[str, Any]],
    icons_manifest: Any,
    report: AuditReport,
) -> None:
    referenced_paths: set[str] = set()
    mono_flags_by_path: dict[str, set[bool]] = defaultdict(set)
    bad_path_format: list[str] = []
    missing_company_logo = 0
    missing_model_logo = 0
    distinct_model_logo_count = 0
    inherited_model_logo_count = 0

    def register_logo(logo: Any, context: str) -> bool:
        if not isinstance(logo, dict):
            return False
        ok = True
        mono = logo.get("local_mono")
        color = logo.get("local_color")
        mono_dark = logo.get("monochrome_dark")
        has_color = logo.get("has_color_variant")

        for field_name, p in (("local_mono", mono), ("local_color", color)):
            if not p or not isinstance(p, str):
                report.error(f"{context}: missing {field_name}")
                ok = False
                continue
            if p.startswith("./") or p.startswith("/") or "\\" in p:
                bad_path_format.append(f"{context}.{field_name}={p!r}")
            referenced_paths.add(p)

        if isinstance(mono, str) and isinstance(mono_dark, bool):
            mono_flags_by_path[mono].add(mono_dark)

        if has_color is True and mono and color and mono == color:
            report.warn(f"{context}: has_color_variant=true but local_color == local_mono ({mono})")

        return ok

    # Check providers.json
    for p in providers:
        pid = p.get("id", "?")
        if not register_logo(p.get("logo"), f"provider:{pid}"):
            report.error(f"provider:{pid} missing logo object")

    # Check catalog.full.json
    for m in full_models:
        mid = m.get("id", "?")
        comp_logo = get_nested(m, "company", "logo") or m.get("provider_logo")
        mod_logo = m.get("logo")
        if not isinstance(comp_logo, dict):
            missing_company_logo += 1
        else:
            register_logo(comp_logo, f"model:{mid}.company.logo")

        if not isinstance(mod_logo, dict):
            missing_model_logo += 1
        else:
            register_logo(mod_logo, f"model:{mid}.logo")
            if mod_logo.get("inherits_provider_logo") is True:
                inherited_model_logo_count += 1
            elif mod_logo.get("inherits_provider_logo") is False:
                distinct_model_logo_count += 1
            else:
                # Infer from paths
                if isinstance(comp_logo, dict) and mod_logo.get("local_color") != comp_logo.get("local_color"):
                    distinct_model_logo_count += 1
                else:
                    inherited_model_logo_count += 1

    # Check catalog.index.json logo paths
    for m in index_models:
        mid = m.get("id", "?")
        for k in ("provider_logo", "logo"):
            v = m.get(k)
            if isinstance(v, dict):
                register_logo(v, f"index:{mid}.{k}")
            elif isinstance(v, str):
                if v.startswith("./") or v.startswith("/") or "\\" in v:
                    bad_path_format.append(f"index:{mid}.{k}={v!r}")
                if v.startswith("icons/"):
                    referenced_paths.add(v)

    if missing_company_logo:
        report.error(f"{missing_company_logo} models in catalog.full.json lack company.logo")
    if missing_model_logo:
        report.error(f"{missing_model_logo} models in catalog.full.json lack model logo")
    if bad_path_format:
        report.error(
            f"{len(bad_path_format)} icon paths have invalid format (leading ./ or \\): "
            f"{bad_path_format[:5]}"
        )

    # Check every referenced SVG path on disk
    missing_svgs: list[str] = []
    invalid_xml_svgs: list[str] = []
    mono_dark_mismatches: list[str] = []

    svg_cache: dict[str, dict[str, Any]] = {}
    for rel in sorted(referenced_paths):
        info = inspect_svg_file(root / rel)
        svg_cache[rel] = info
        if not info["exists"]:
            missing_svgs.append(rel)
        elif not info["valid_xml"] or not info["root_is_svg"]:
            invalid_xml_svgs.append(f"{rel} ({info['error']})")

    # Also validate EVERY .svg file physically present in icons/
    icons_dir = root / "icons"
    disk_svgs = sorted(icons_dir.rglob("*.svg")) if icons_dir.exists() else []
    disk_invalid: list[str] = []
    for p in disk_svgs:
        rel = p.relative_to(root).as_posix()
        info = svg_cache.get(rel) or inspect_svg_file(p)
        svg_cache[rel] = info
        if not info["valid_xml"] or not info["root_is_svg"]:
            disk_invalid.append(f"{rel} ({info['error']})")

    # Verify monochrome_dark flags against actual SVG contents
    for rel, flag_set in sorted(mono_flags_by_path.items()):
        if len(flag_set) > 1:
            report.warn(f"Inconsistent monochrome_dark flags for {rel}: {flag_set}")
        info = svg_cache.get(rel)
        if not info or not info["valid_xml"]:
            continue
        flagged_mono = True in flag_set
        is_color_svg = info["has_chromatic_colors"]
        if flagged_mono and is_color_svg:
            mono_dark_mismatches.append(
                f"{rel}: monochrome_dark=True but SVG has chromatic colors {info['colors_found'][:4]}"
            )
        elif (not flagged_mono) and (not is_color_svg) and (not info["has_gradients"]):
            mono_dark_mismatches.append(
                f"{rel}: monochrome_dark=False but SVG appears pure monochrome/black"
            )

    if missing_svgs:
        report.error(f"{len(missing_svgs)} broken/missing referenced SVG paths: {missing_svgs[:10]}")
    if invalid_xml_svgs:
        report.error(f"{len(invalid_xml_svgs)} referenced SVGs failed XML validation: {invalid_xml_svgs[:10]}")
    if disk_invalid:
        report.error(f"{len(disk_invalid)} on-disk SVGs in icons/ failed XML validation: {disk_invalid[:10]}")
    if mono_dark_mismatches:
        report.warn(
            f"{len(mono_dark_mismatches)} monochrome_dark flag anomalies: {mono_dark_mismatches[:8]}"
        )

    # Check icons_manifest consistency if present
    if isinstance(icons_manifest, dict):
        im_missing = []
        for group_key in ("providers", "models", "fallbacks"):
            grp = icons_manifest.get(group_key, {})
            if isinstance(grp, dict):
                for k, v in grp.items():
                    if not isinstance(v, dict):
                        continue
                    for fn in ("local_mono", "local_color"):
                        rp = v.get(fn)
                        if isinstance(rp, str) and not (root / rp).exists():
                            im_missing.append(f"{group_key}.{k}.{fn}={rp}")
        if im_missing:
            report.error(f"icons_manifest.json references {len(im_missing)} missing SVGs: {im_missing[:8]}")

    provider_svgs = len(list((icons_dir / "providers").glob("*.svg"))) if (icons_dir / "providers").exists() else 0
    model_svgs = len(list((icons_dir / "models").glob("*.svg"))) if (icons_dir / "models").exists() else 0
    report.metrics["icons"] = {
        "disk_provider_svgs": provider_svgs,
        "disk_model_svgs": model_svgs,
        "total_disk_svgs": len(disk_svgs),
        "referenced_unique_svgs": len(referenced_paths),
        "missing_svgs": len(missing_svgs),
        "invalid_xml_svgs": len(disk_invalid),
        "models_with_distinct_model_logo": distinct_model_logo_count,
        "models_inheriting_provider_logo": inherited_model_logo_count,
        "mono_dark_mismatches": len(mono_dark_mismatches),
    }


def audit_bilingual_text(
    full_models: list[dict[str, Any]],
    index_models: list[dict[str, Any]],
    providers: list[dict[str, Any]],
    report: AuditReport,
) -> None:
    missing_en = 0
    missing_uk = 0
    uk_no_cyrillic = 0
    uk_russian_chars: list[str] = []
    placeholders: list[str] = []

    def check_pair(en_val: Any, uk_val: Any, label: str) -> None:
        nonlocal missing_en, missing_uk, uk_no_cyrillic
        en = (en_val or "").strip() if isinstance(en_val, str) else ""
        uk = (uk_val or "").strip() if isinstance(uk_val, str) else ""
        if not en:
            missing_en += 1
        if not uk:
            missing_uk += 1
        else:
            if not CYRILLIC_RE.search(uk):
                uk_no_cyrillic += 1
            if RUSSIAN_ONLY_CHARS_RE.search(uk):
                uk_russian_chars.append(f"{label}: {uk[:90]!r}")
        for lang, txt in (("en", en), ("uk", uk)):
            if txt and PLACEHOLDER_RE.search(txt):
                placeholders.append(f"{label}.{lang}: {txt[:90]!r}")

    for m in index_models:
        mid = m.get("id", "?")
        s = m.get("summary") or {}
        check_pair(s.get("en"), s.get("uk"), f"index:{mid}.summary")

    full_missing_i18n = 0
    for m in full_models:
        mid = m.get("id", "?")
        s = get_nested(m, "i18n", "summary") or m.get("summary") or {}
        if not isinstance(s, dict) or not s.get("en") or not s.get("uk"):
            full_missing_i18n += 1

    prov_issues = 0
    for p in providers:
        pid = p.get("id", "?")
        d = p.get("description") or {}
        en = (d.get("en") or "").strip() if isinstance(d, dict) else ""
        uk = (d.get("uk") or "").strip() if isinstance(d, dict) else ""
        if not en or not uk or not CYRILLIC_RE.search(uk):
            prov_issues += 1
        elif RUSSIAN_ONLY_CHARS_RE.search(uk):
            uk_russian_chars.append(f"provider:{pid}.uk: {uk[:90]!r}")

    if missing_en:
        report.error(f"{missing_en} index models missing summary.en")
    if missing_uk:
        report.error(f"{missing_uk} index models missing summary.uk")
    if full_missing_i18n:
        report.error(f"{full_missing_i18n} full models missing i18n.summary en/uk")
    if uk_no_cyrillic:
        report.error(f"{uk_no_cyrillic} index models have summary.uk with NO Cyrillic characters!")
    if uk_russian_chars:
        report.warn(
            f"{len(uk_russian_chars)} Ukrainian strings contain Russian-only chars (ы/э/ъ/ё): "
            f"{uk_russian_chars[:5]}"
        )
    if placeholders:
        report.warn(f"{len(placeholders)} summaries contain placeholder tokens: {placeholders[:5]}")
    if prov_issues:
        report.warn(f"{prov_issues} providers in providers.json missing clean en/uk descriptions")

    report.metrics["i18n"] = {
        "index_missing_en": missing_en,
        "index_missing_uk": missing_uk,
        "full_missing_summary": full_missing_i18n,
        "uk_no_cyrillic": uk_no_cyrillic,
        "uk_russian_char_hits": len(uk_russian_chars),
        "placeholder_hits": len(placeholders),
        "provider_desc_issues": prov_issues,
    }


def audit_repacks_and_dedup(full_models: list[dict[str, Any]], report: AuditReport) -> None:
    repacker_providers = Counter()
    flagged_repacks = 0
    base_clusters: dict[str, list[str]] = defaultdict(list)
    mis_tagged_3d: list[str] = []

    for m in full_models:
        mid = str(m.get("id", ""))
        pid = str(get_nested(m, "company", "id") or m.get("provider_id") or "").lower()
        slug = str(m.get("slug") or (mid.split("/", 1)[-1] if "/" in mid else mid)).lower()
        cat = m.get("primary_category", "")
        is_repack = bool(get_nested(m, "flags", "is_repack", default=False))

        if is_repack:
            flagged_repacks += 1
        if pid in KNOWN_REPACKERS:
            repacker_providers[pid] += 1

        # Strip repack/quant suffixes to spot uncollapsed duplicate clusters
        base = REPACK_SUFFIX_RE.sub("", slug).strip("-_.")
        if base:
            base_clusters[base].append(mid)

        # Catch LLM GGUFs mis-tagged as 3D models
        if cat == "model_3d":
            low = f"{mid} {m.get('name', '')}".lower()
            if any(tok in low for tok in ("gguf", "llama", "qwen", "deepseek", "mistral", "gemma", "chat", "instruct")):
                if not any(ok in low for ok in ("3d", "mesh", "trellis", "tripo", "hunyuan3d", "shap-e", "point-e", "zero123")):
                    mis_tagged_3d.append(mid)

    flood_clusters = {k: v for k, v in base_clusters.items() if len(v) >= 3}
    # Separate true quant/repack floods from legitimate same-name across different providers
    repack_floods = {}
    for base, ids in flood_clusters.items():
        # Check if multiple IDs share provider or have quant keywords
        quant_ids = [i for i in ids if REPACK_SUFFIX_RE.search(i.split("/")[-1])]
        if len(quant_ids) >= 2:
            repack_floods[base] = ids

    if repack_floods:
        top = sorted(repack_floods.items(), key=lambda kv: -len(kv[1]))[:8]
        report.error(
            f"Detected {len(repack_floods)} repack/quant duplicate clusters (>=3 models): "
            + "; ".join(f"{b}({len(ids)}): {ids[:3]}" for b, ids in top)
        )
    elif len(flood_clusters) > 15:
        top = sorted(flood_clusters.items(), key=lambda kv: -len(kv[1]))[:5]
        report.warn(
            f"{len(flood_clusters)} base slugs appear >=3 times (check for dupes): "
            + "; ".join(f"{b}({len(ids)}): {ids[:3]}" for b, ids in top)
        )

    total_repacker_owned = sum(repacker_providers.values())
    if total_repacker_owned > 50:
        report.warn(
            f"{total_repacker_owned} models attributed to known repacker orgs: "
            f"{dict(repacker_providers.most_common(10))}"
        )

    if mis_tagged_3d:
        report.error(f"Found {len(mis_tagged_3d)} likely non-3D LLM/GGUF models in model_3d: {mis_tagged_3d[:8]}")

    report.metrics["dedup"] = {
        "flagged_is_repack": flagged_repacks,
        "known_repacker_provider_count": total_repacker_owned,
        "repacker_providers_top": dict(repacker_providers.most_common(8)),
        "repack_flood_clusters": len(repack_floods),
        "same_base_slug_ge3_clusters": len(flood_clusters),
        "mis_tagged_3d": len(mis_tagged_3d),
    }


def audit_models_and_enums(
    full_models: list[dict[str, Any]],
    index_models: list[dict[str, Any]],
    manifest: Any,
    providers: list[dict[str, Any]],
    root: Path,
    report: AuditReport,
) -> None:
    total_full = len(full_models)
    total_index = len(index_models)

    if total_full != total_index:
        report.error(f"Model count mismatch: catalog.full={total_full} vs catalog.index={total_index}")
    if total_full < TARGET_MIN_MODELS or total_full > TARGET_MAX_MODELS:
        report.error(
            f"Total model count {total_full} is outside target range [{TARGET_MIN_MODELS}, {TARGET_MAX_MODELS}]"
        )

    full_ids = [m.get("id") for m in full_models]
    index_ids = [m.get("id") for m in index_models]
    dup_full = [k for k, v in Counter(full_ids).items() if v > 1]
    dup_index = [k for k, v in Counter(index_ids).items() if v > 1]
    if dup_full:
        report.error(f"Duplicate IDs in catalog.full.json ({len(dup_full)}): {dup_full[:10]}")
    if dup_index:
        report.error(f"Duplicate IDs in catalog.index.json ({len(dup_index)}): {dup_index[:10]}")
    if set(full_ids) != set(index_ids):
        report.error("ID sets in catalog.full.json and catalog.index.json do not match!")

    # Deterministic sort check
    if full_ids != sorted(full_ids) and full_ids != [
        m.get("id") for m in sorted(full_models, key=lambda x: (get_nested(x, "company", "id") or "", x.get("id") or ""))
    ]:
        report.warn("catalog.full.json does not appear deterministically sorted by id or (provider_id, id)")

    cat_counts = Counter()
    dep_counts = Counter()
    hw_counts = Counter()
    prov_counts = Counter()
    price_tier_counts = Counter()
    license_counts = Counter()

    invalid_cats = Counter()
    invalid_deps = Counter()
    invalid_hw = Counter()
    invalid_bill = Counter()
    invalid_ptier = Counter()
    invalid_lic = Counter()
    invalid_mods = Counter()

    logic_issues: list[str] = []

    for m in full_models:
        mid = m.get("id", "?")
        cat = m.get("primary_category")
        dep_mode = get_nested(m, "deployment", "mode")
        avail = get_nested(m, "deployment", "availability") or {}
        hw_tier = get_nested(m, "hardware", "tier")
        runnable = get_nested(m, "hardware", "runnable_locally")
        min_vram = get_nested(m, "hardware", "min_vram_gb")
        rec_vram = get_nested(m, "hardware", "recommended_vram_gb")
        bill = get_nested(m, "pricing", "billing_type")
        ptier = get_nested(m, "pricing", "tier")
        lic_grp = get_nested(m, "license", "group")
        pid = get_nested(m, "company", "id") or m.get("provider_id") or ""

        cat_counts[cat] += 1
        dep_counts[dep_mode] += 1
        hw_counts[hw_tier] += 1
        prov_counts[pid] += 1
        price_tier_counts[ptier] += 1
        license_counts[lic_grp] += 1

        if cat not in CANONICAL_CATEGORY_SET:
            invalid_cats[cat] += 1
        if dep_mode not in DEPLOYMENT_MODES:
            invalid_deps[dep_mode] += 1
        if hw_tier not in HARDWARE_TIERS:
            invalid_hw[hw_tier] += 1
        if bill not in BILLING_TYPES:
            invalid_bill[bill] += 1
        if ptier not in PRICING_TIERS:
            invalid_ptier[ptier] += 1
        if lic_grp not in LICENSE_GROUPS:
            invalid_lic[lic_grp] += 1

        mods = m.get("modalities") or {}
        for side in ("input", "output"):
            for mod in mods.get(side) or []:
                if mod not in MODALITIES:
                    invalid_mods[mod] += 1

        # Logical checks
        if dep_mode == "cloud" and hw_tier != "cloud_only":
            logic_issues.append(f"{mid}: cloud mode but hardware.tier={hw_tier}")
        if dep_mode == "local" and hw_tier == "cloud_only":
            logic_issues.append(f"{mid}: local mode but hardware.tier=cloud_only")
        if dep_mode == "local" and runnable is False:
            logic_issues.append(f"{mid}: local mode but runnable_locally=False")
        if dep_mode == "hybrid":
            if not (avail.get("on_device_edge") or (avail.get("cloud_api") and avail.get("local_weights"))):
                logic_issues.append(f"{mid}: hybrid mode without (cloud_api+local_weights) or on_device_edge")
        if isinstance(min_vram, (int, float)) and isinstance(rec_vram, (int, float)) and min_vram > rec_vram:
            logic_issues.append(f"{mid}: min_vram_gb ({min_vram}) > recommended_vram_gb ({rec_vram})")

        # Negative pricing check
        pricing = m.get("pricing") or {}
        for pf in (
            "input_per_1m_tokens",
            "output_per_1m_tokens",
            "per_image",
            "per_video_second",
            "per_audio_minute",
            "sort_price_usd",
        ):
            val = pricing.get(pf)
            if isinstance(val, (int, float)) and val < 0:
                logic_issues.append(f"{mid}: negative pricing.{pf}={val}")

    for label, ctr in (
        ("primary_category", invalid_cats),
        ("deployment.mode", invalid_deps),
        ("hardware.tier", invalid_hw),
        ("pricing.billing_type", invalid_bill),
        ("pricing.tier", invalid_ptier),
        ("license.group", invalid_lic),
        ("modalities", invalid_mods),
    ):
        if ctr:
            report.error(f"Invalid {label} values: {dict(ctr)}")

    if logic_issues:
        report.warn(f"{len(logic_issues)} deployment/hardware/pricing logic anomalies: {logic_issues[:8]}")

    # Check all 23 categories represented
    empty_cats = [c for c in CANONICAL_CATEGORIES if cat_counts[c] == 0]
    if empty_cats:
        report.error(f"Categories with 0 models: {empty_cats}")

    # Check data/by-category/*.json
    by_cat_dir = root / "data" / "by-category"
    by_cat_total = 0
    for cat in CANONICAL_CATEGORIES:
        p = by_cat_dir / f"{cat}.json"
        if not p.exists():
            report.error(f"Missing category split file: data/by-category/{cat}.json")
            continue
        cdata = load_json(p, report)
        if cdata is not None:
            cmodels = extract_model_list(cdata)
            by_cat_total += len(cmodels)
            if len(cmodels) != cat_counts[cat]:
                report.error(
                    f"data/by-category/{cat}.json has {len(cmodels)} models, expected {cat_counts[cat]}"
                )
            wrong = [x.get("id") for x in cmodels if x.get("primary_category") != cat]
            if wrong:
                report.error(f"data/by-category/{cat}.json contains wrong category models: {wrong[:5]}")
    if by_cat_total != total_full:
        report.error(f"Sum of by-category/*.json ({by_cat_total}) != catalog.full ({total_full})")

    # Check data/by-provider/*.json (all providers with >= 5 models)
    by_prov_dir = root / "data" / "by-provider"
    expected_top_provs = {pid for pid, cnt in prov_counts.items() if pid and cnt >= 5}
    missing_prov_files = []
    for pid in sorted(expected_top_provs):
        p = by_prov_dir / f"{pid}.json"
        if not p.exists():
            missing_prov_files.append(pid)
        else:
            pdata = load_json(p, report)
            if pdata is not None:
                pmodels = extract_model_list(pdata)
                if len(pmodels) != prov_counts[pid]:
                    report.error(
                        f"data/by-provider/{pid}.json has {len(pmodels)} models, expected {prov_counts[pid]}"
                    )
    if missing_prov_files:
        report.error(
            f"Missing data/by-provider/*.json for {len(missing_prov_files)} providers with >=5 models: "
            f"{missing_prov_files[:10]}"
        )

    # Check manifest consistency
    if isinstance(manifest, dict):
        if manifest.get("total_models") != total_full:
            report.error(f"manifest.total_models={manifest.get('total_models')} != actual {total_full}")
        if manifest.get("total_providers") != len(providers):
            report.error(f"manifest.total_providers={manifest.get('total_providers')} != providers.json {len(providers)}")
        m_cats = manifest.get("counts_by_category") or {}
        if dict(m_cats) != {k: v for k, v in cat_counts.items() if k in CANONICAL_CATEGORY_SET}:
            # Compare ignoring 0-count keys if omitted
            m_clean = {k: v for k, v in m_cats.items() if v}
            a_clean = {k: v for k, v in cat_counts.items() if v}
            if m_clean != a_clean:
                report.error("manifest.counts_by_category disagrees with catalog.full.json")
        m_dep = manifest.get("counts_by_deployment") or {}
        if dict(m_dep) != dict(dep_counts):
            report.error(f"manifest.counts_by_deployment={m_dep} != actual {dict(dep_counts)}")

    report.metrics["counts"] = {
        "total_models": total_full,
        "total_providers": len(providers),
        "providers_with_ge5_models": len(expected_top_provs),
        "by_deployment": dict(dep_counts),
        "by_category": {c: cat_counts[c] for c in CANONICAL_CATEGORIES},
        "by_hardware_tier": dict(hw_counts),
        "by_pricing_tier": dict(price_tier_counts),
        "by_license_group": dict(license_counts),
    }


def audit_flagships(full_models: list[dict[str, Any]], report: AuditReport) -> list[dict[str, Any]]:
    """Spot-check the 20 flagship models/families required by the brief."""
    specs = [
        {
            "label": "OpenAI GPT (4o/5/o3)",
            "provider": "openai",
            "regex": r"(gpt-5|gpt-4o|gpt-4\.1|o3|o4-mini)",
            "expected_cats": {"llm", "reasoning", "multimodal_vlm", "coding"},
            "expect_distinct_model_logo": False,
        },
        {
            "label": "OpenAI DALL-E / GPT Image",
            "provider": "openai",
            "regex": r"(dall-?e|gpt-image)",
            "expected_cats": {"image_generation", "image_editing"},
            "expect_distinct_model_logo": True,
        },
        {
            "label": "OpenAI Sora",
            "provider": "openai",
            "regex": r"\bsora\b|sora[-_]",
            "expected_cats": {"video_generation"},
            "expect_distinct_model_logo": True,
        },
        {
            "label": "OpenAI Whisper",
            "provider": "openai",
            "regex": r"whisper",
            "expected_cats": {"audio_stt"},
            "expect_distinct_model_logo": False,
        },
        {
            "label": "Anthropic Claude",
            "provider": "anthropic",
            "regex": r"claude",
            "expected_cats": {"llm", "reasoning", "coding", "multimodal_vlm"},
            "expect_distinct_model_logo": True,
        },
        {
            "label": "Google Gemini",
            "provider": "google",
            "regex": r"gemini-(2|3|1\.5)",
            "expected_cats": {"llm", "reasoning", "multimodal_vlm", "coding"},
            "expect_distinct_model_logo": True,
        },
        {
            "label": "Google Gemma",
            "provider": "google",
            "regex": r"gemma",
            "expected_cats": {"llm", "multimodal_vlm"},
            "expect_modes": {"local", "hybrid"},
            "expect_distinct_model_logo": True,
        },
        {
            "label": "Google Veo",
            "provider": "google",
            "regex": r"\bveo\b|veo[-_]",
            "expected_cats": {"video_generation"},
            "expect_distinct_model_logo": False,
        },
        {
            "label": "Meta Llama",
            "provider": "meta",
            "regex": r"llama[-_ ]?(3|4)",
            "expected_cats": {"llm", "multimodal_vlm"},
            "expect_modes": {"local", "hybrid"},
            "expect_distinct_model_logo": False,
        },
        {
            "label": "DeepSeek R1",
            "provider": "deepseek",
            "regex": r"deepseek[-_ ]?r1",
            "expected_cats": {"reasoning"},
            "expect_modes": {"local", "hybrid"},
            "expect_distinct_model_logo": False,
        },
        {
            "label": "DeepSeek V3",
            "provider": "deepseek",
            "regex": r"deepseek[-_ ]?v3",
            "expected_cats": {"llm", "coding", "reasoning"},
            "expect_modes": {"local", "hybrid"},
            "expect_distinct_model_logo": False,
        },
        {
            "label": "Alibaba Qwen",
            "provider": "alibaba",
            "regex": r"qwen",
            "expected_cats": {"llm", "coding", "reasoning", "multimodal_vlm"},
            "expect_distinct_model_logo": True,
        },
        {
            "label": "BFL Flux",
            "provider": "bfl",
            "regex": r"flux",
            "expected_cats": {"image_generation", "image_editing"},
            "expect_distinct_model_logo": True,
        },
        {
            "label": "Midjourney",
            "provider": "midjourney",
            "regex": r"midjourney",
            "expected_cats": {"image_generation"},
            "expect_modes": {"cloud"},
            "expect_distinct_model_logo": False,
        },
        {
            "label": "Suno",
            "provider": "suno",
            "regex": r"suno[-_ /]?v?[345]|suno[-_ ]?chirp",
            "expected_cats": {"audio_music"},
            "expect_modes": {"cloud"},
            "expect_distinct_model_logo": False,
        },
        {
            "label": "Apple Intelligence / Foundation",
            "provider": "apple",
            "regex": r"(apple[-_ ]?(intelligence|foundation)|openelm)",
            "expected_cats": {"llm", "multimodal_vlm"},
            "expect_modes": {"hybrid", "local"},
            "expect_distinct_model_logo": False,
        },
        {
            "label": "Google Gemini Nano",
            "provider": "google",
            "regex": r"gemini[-_ ]?nano(?!-?banana)",
            "expected_cats": {"llm", "multimodal_vlm"},
            "expect_modes": {"hybrid", "local"},
            "expect_distinct_model_logo": True,
        },
        {
            "label": "Kokoro TTS",
            "provider": None,
            "regex": r"kokoro",
            "expected_cats": {"audio_tts"},
            "expect_modes": {"local", "hybrid"},
            "expect_distinct_model_logo": False,
        },
        {
            "label": "Alibaba Wan Video",
            "provider": "alibaba",
            "regex": r"\bwan[-_ ]?2|wan2\.",
            "expected_cats": {"video_generation"},
            "expect_modes": {"local", "hybrid"},
            "expect_distinct_model_logo": False,
        },
        {
            "label": "BAAI BGE-M3",
            "provider": "baai",
            "regex": r"bge[-_ ]?m3",
            "expected_cats": {"embeddings"},
            "expect_modes": {"local", "hybrid"},
            "expect_distinct_model_logo": False,
        },
        {
            "label": "OPUS-MT uk/en",
            "provider": "helsinki-nlp",
            "regex": r"opus[-_ ]?mt[-_ ]?(en[-_ ]?uk|uk[-_ ]?en)",
            "expected_cats": {"translation"},
            "expect_modes": {"local", "hybrid"},
            "expect_distinct_model_logo": False,
        },
    ]

    results: list[dict[str, Any]] = []
    for sp in specs:
        pat = re.compile(sp["regex"], re.IGNORECASE)
        matches = []
        for m in full_models:
            pid = str(get_nested(m, "company", "id") or m.get("provider_id") or "").lower()
            if sp["provider"] and pid != sp["provider"]:
                continue
            hay = f"{m.get('id', '')} {m.get('name', '')}"
            if pat.search(hay):
                matches.append(m)

        # Fallback: relax provider if 0 matches (to detect wrong provider attribution!)
        relaxed_matches = []
        if not matches and sp["provider"]:
            for m in full_models:
                hay = f"{m.get('id', '')} {m.get('name', '')}"
                if pat.search(hay):
                    relaxed_matches.append(m)

        if not matches:
            if relaxed_matches:
                ex = relaxed_matches[0]
                actual_pid = get_nested(ex, "company", "id") or ex.get("provider_id")
                report.error(
                    f"Flagship '{sp['label']}' found under wrong provider '{actual_pid}' "
                    f"(expected '{sp['provider']}'): {ex.get('id')}"
                )
            else:
                report.error(f"Flagship '{sp['label']}' NOT FOUND in catalog!")
            results.append({"label": sp["label"], "status": "MISSING", "match_count": 0})
            continue

        # Pick best representative (prefer matching expected_cats & hybrid/curated)
        def score_rep(m: dict[str, Any]) -> tuple[int, int, int]:
            in_cat = 1 if m.get("primary_category") in sp["expected_cats"] else 0
            has_curated = 1 if "curated" in (m.get("sources") or []) else 0
            dls = int(get_nested(m, "metrics", "hf_downloads") or 0)
            return (in_cat, has_curated, dls)

        rep = sorted(matches, key=score_rep, reverse=True)[0]
        cat = rep.get("primary_category")
        mode = get_nested(rep, "deployment", "mode")
        hw_tier = get_nested(rep, "hardware", "tier")
        comp_logo = get_nested(rep, "company", "logo") or {}
        mod_logo = rep.get("logo") or {}
        sum_en = get_nested(rep, "i18n", "summary", "en") or ""
        sum_uk = get_nested(rep, "i18n", "summary", "uk") or ""
        pricing = rep.get("pricing") or {}

        issues: list[str] = []
        if cat not in sp["expected_cats"]:
            issues.append(f"cat={cat} not in {sorted(sp['expected_cats'])}")
        if "expect_modes" in sp and mode not in sp["expect_modes"]:
            issues.append(f"mode={mode} not in {sorted(sp['expect_modes'])}")
        if not comp_logo.get("local_color") or not mod_logo.get("local_color"):
            issues.append("missing company or model logo")
        if sp.get("expect_distinct_model_logo") and mod_logo.get("inherits_provider_logo") is True:
            issues.append(f"expected distinct model logo, got inherited ({mod_logo.get('icon_id')})")
        if not sum_en or not sum_uk or not CYRILLIC_RE.search(sum_uk):
            issues.append("missing/non-Cyrillic uk or en summary")

        status = "OK" if not issues else "WARN"
        if issues:
            report.warn(f"Flagship '{sp['label']}' ({rep.get('id')}): " + "; ".join(issues))

        results.append({
            "label": sp["label"],
            "status": status,
            "match_count": len(matches),
            "sample_id": rep.get("id"),
            "provider": get_nested(rep, "company", "id"),
            "category": cat,
            "mode": mode,
            "hardware_tier": hw_tier,
            "pricing_tier": pricing.get("tier"),
            "billing_type": pricing.get("billing_type"),
            "company_icon": comp_logo.get("icon_id"),
            "model_icon": mod_logo.get("icon_id"),
            "inherits_provider_logo": mod_logo.get("inherits_provider_logo"),
            "issues": issues,
        })

    report.metrics["flagships"] = results
    return results


def print_report(report: AuditReport, flagships: list[dict[str, Any]], verbose: bool) -> None:
    print("=" * 72)
    print("AI MODELS CATALOG — INDEPENDENT QA AUDIT REPORT")
    print("=" * 72)

    counts = report.metrics.get("counts", {})
    if counts:
        print(f"\n[1] SCALE & BREAKDOWN")
        print(f"  Total models    : {counts.get('total_models')} (target: {TARGET_MIN_MODELS}-{TARGET_MAX_MODELS})")
        print(f"  Total providers : {counts.get('total_providers')} (>=5 models: {counts.get('providers_with_ge5_models')})")
        print(f"  Deployment modes: {counts.get('by_deployment')}")
        print(f"  Hardware tiers  : {counts.get('by_hardware_tier')}")
        print(f"  Pricing tiers   : {counts.get('by_pricing_tier')}")
        print(f"  23 Categories   :")
        by_cat = counts.get("by_category", {})
        for c in CANONICAL_CATEGORIES:
            print(f"    - {c:22s}: {by_cat.get(c, 0):4d}")

    fsizes = report.metrics.get("file_sizes", {})
    if fsizes:
        print(f"\n[2] FILE SIZES (GitHub Pages / jsDelivr safety: <20 MB raw, index <500 KB gz)")
        for rel, st in sorted(fsizes.items()):
            print(f"  - {rel:28s}: raw={st['raw_human']:>9s} | gz={st['gzip_human']:>9s}")
        max_f, max_b = report.metrics.get("max_raw_data_file", ("none", 0))
        print(f"  Total data/*.json files: {report.metrics.get('total_data_json_files')} | Largest: {max_f} ({fmt_bytes(max_b)})")

    icons = report.metrics.get("icons", {})
    if icons:
        print(f"\n[3] SVG ICONS & MONOCHROME_DARK AUDIT")
        print(
            f"  Disk SVGs: {icons['total_disk_svgs']} "
            f"(providers={icons['disk_provider_svgs']}, models={icons['disk_model_svgs']})"
        )
        print(
            f"  Referenced unique SVGs: {icons['referenced_unique_svgs']} | "
            f"Missing: {icons['missing_svgs']} | Invalid XML: {icons['invalid_xml_svgs']}"
        )
        print(
            f"  Model logos: distinct={icons['models_with_distinct_model_logo']} | "
            f"inherited={icons['models_inheriting_provider_logo']} | "
            f"mono_dark_anomalies={icons['mono_dark_mismatches']}"
        )

    i18n = report.metrics.get("i18n", {})
    if i18n:
        print(f"\n[4] BILINGUAL EN + UK QUALITY")
        print(f"  {i18n}")

    dedup = report.metrics.get("dedup", {})
    if dedup:
        print(f"\n[5] REPACK & DEDUPLICATION CHECK")
        print(f"  {dedup}")

    print(f"\n[6] FLAGSHIP SPOT-CHECKS ({len(flagships)} targets)")
    for row in flagships:
        if row["status"] == "MISSING":
            print(f"  [FAIL] {row['label']:32s} -> MISSING")
        else:
            tag = " OK " if row["status"] == "OK" else "WARN"
            extra = f" | ISSUES: {'; '.join(row['issues'])}" if row.get("issues") else ""
            print(
                f"  [{tag}] {row['label']:32s} ({row['match_count']:3d} hits) "
                f"ex={row['sample_id']} | cat={row['category']} | mode={row['mode']} | "
                f"hw={row['hardware_tier']} | icons={row['company_icon']}/{row['model_icon']}"
                f"{'(inh)' if row['inherits_provider_logo'] else '(own)'}{extra}"
            )

    print(f"\n[7] VERDICT")
    print(f"  Errors  : {len(report.errors)}")
    print(f"  Warnings: {len(report.warnings)}")
    if report.errors:
        print("\n  ERRORS:")
        for e in report.errors:
            print(f"    [X] {e}")
    if report.warnings:
        print("\n  WARNINGS:")
        limit = len(report.warnings) if verbose else 20
        for w in report.warnings[:limit]:
            print(f"    [!] {w}")
        if not verbose and len(report.warnings) > limit:
            print(f"    ... and {len(report.warnings) - limit} more warnings (use --verbose)")
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only QA audit for ai-models-catalog")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to ai-models-catalog project root",
    )
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write JSON audit report")
    parser.add_argument("--verbose", action="store_true", help="Show all warnings")
    args = parser.parse_args()

    root: Path = args.root.resolve()
    report = AuditReport()

    audit_file_sizes(root, report)

    manifest = load_json(root / "data" / "manifest.json", report)
    filters = load_json(root / "data" / "filters.json", report)
    providers_raw = load_json(root / "data" / "providers.json", report)
    index_raw = load_json(root / "data" / "catalog.index.json", report)
    full_raw = load_json(root / "data" / "catalog.full.json", report)

    icons_manifest_path = root / "build" / "icons_manifest.json"
    icons_manifest = load_json(icons_manifest_path, report) if icons_manifest_path.exists() else None

    if filters is not None:
        audit_filters(filters, report)

    providers = extract_provider_list(providers_raw) if providers_raw is not None else []
    index_models = extract_model_list(index_raw) if index_raw is not None else []
    full_models = extract_model_list(full_raw) if full_raw is not None else []

    flagships: list[dict[str, Any]] = []
    if full_models and index_models:
        audit_models_and_enums(full_models, index_models, manifest, providers, root, report)
        audit_logos_and_svgs(root, full_models, index_models, providers, icons_manifest, report)
        audit_bilingual_text(full_models, index_models, providers, report)
        audit_repacks_and_dedup(full_models, report)
        flagships = audit_flagships(full_models, report)
    else:
        report.error("Cannot run model audits because catalog.full.json or catalog.index.json is empty/missing.")

    print_report(report, flagships, verbose=args.verbose)

    if args.json:
        payload = {
            "errors": report.errors,
            "warnings": report.warnings,
            "metrics": report.metrics,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
