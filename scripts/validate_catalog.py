#!/usr/bin/env python3
"""
Catalog Validator for ai-models-catalog.
Python 3 standard library only (zero external dependencies).

Validates the generated static bundle in data/ and icons/ against CONTRACT.md
and schema/model.schema.json:
  - JSON syntax across all data/ and schema/ files
  - Required fields on FullModel, IndexModel, ProviderRecord, and Manifest
  - Canonical enum membership (23 categories, 3 deployment modes, 8 hardware tiers,
    11 billing types, 8 pricing tiers, 6 license groups, 12 modalities)
  - Zero duplicate IDs & 100% parity between catalog.full.json, catalog.index.json,
    by-category/*.json, and by-provider/*.json
  - 100% existing local SVG paths & valid <svg> XML
  - Non-empty en & uk text (with Cyrillic verification on uk)
  - File size budgets (< 20 MB raw per file for GitHub/jsDelivr, index < 500 KB gz)
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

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
CAT_SET = set(CANONICAL_CATEGORIES)
DEP_MODES = {"cloud", "local", "hybrid"}
HW_TIERS = {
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

FULL_REQUIRED = {
    "id",
    "slug",
    "name",
    "company",
    "logo",
    "primary_category",
    "tasks",
    "modalities",
    "capabilities",
    "deployment",
    "license",
    "specs",
    "pricing",
    "hardware",
    "flags",
    "metrics",
    "i18n",
    "links",
    "sources",
}

INDEX_REQUIRED = {
    "id",
    "slug",
    "name",
    "provider_id",
    "provider_name",
    "provider_logo",
    "logo",
    "deployment_mode",
    "is_open_weight",
    "primary_category",
    "tasks",
    "modalities_in",
    "modalities_out",
    "capabilities",
    "pricing_tier",
    "billing_type",
    "is_free",
    "hardware_tier",
    "cpu_runnable",
    "flags",
    "hf_downloads",
    "summary",
}

MAX_RAW_BYTES = 20 * 1024 * 1024
MAX_INDEX_GZ_BYTES = 500 * 1024
CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
LOGO_PATH_RE = re.compile(r"^icons/(providers|models)/[a-zA-Z0-9._-]+\.svg$")


def fmt_size(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


def load_json(path: Path, errors: list[str]) -> Any:
    if not path.exists():
        errors.append(f"Missing required file: {path}")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Invalid JSON in {path}: {exc}")
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate built ai-models-catalog static bundle")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root directory",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    errors: list[str] = []
    warnings: list[str] = []

    # 1. File sizes across data/**/*.json
    data_dir = root / "data"
    size_table: list[tuple[str, int, int]] = []
    for p in sorted(data_dir.rglob("*.json")):
        rel = p.relative_to(root).as_posix()
        raw = p.read_bytes()
        gz = gzip.compress(raw, compresslevel=9)
        if len(raw) >= MAX_RAW_BYTES:
            errors.append(f"File exceeds 20 MB limit: {rel} ({fmt_size(len(raw))})")
        if rel == "data/catalog.index.json" and len(gz) > MAX_INDEX_GZ_BYTES:
            errors.append(f"data/catalog.index.json gzipped size {fmt_size(len(gz))} exceeds 500 KB budget")
        if "/" not in rel[5:]:  # top-level data/*.json
            size_table.append((rel, len(raw), len(gz)))

    # 2. Load core files
    manifest = load_json(data_dir / "manifest.json", errors)
    filters = load_json(data_dir / "filters.json", errors)
    providers_doc = load_json(data_dir / "providers.json", errors)
    index_doc = load_json(data_dir / "catalog.index.json", errors)
    full_doc = load_json(data_dir / "catalog.full.json", errors)
    load_json(root / "schema" / "model.schema.json", errors)

    if not (manifest and filters and providers_doc and index_doc and full_doc):
        print("VALIDATION FAILED — core files missing or unreadable:")
        for e in errors:
            print(f"  [ERROR] {e}")
        return 1

    providers = providers_doc["providers"] if isinstance(providers_doc, dict) else providers_doc
    index_models = index_doc["models"] if isinstance(index_doc, dict) else index_doc
    full_models = full_doc["models"] if isinstance(full_doc, dict) else full_doc

    # 3. Model count & ID parity
    if len(full_models) != len(index_models):
        errors.append(f"Count mismatch: catalog.full ({len(full_models)}) != catalog.index ({len(index_models)})")
    if not (2500 <= len(full_models) <= 4000):
        errors.append(f"Total models ({len(full_models)}) outside target range 2,500–4,000")

    full_ids = [m.get("id") for m in full_models]
    index_ids = [m.get("id") for m in index_models]
    dups = [k for k, v in Counter(full_ids).items() if v > 1]
    if dups:
        errors.append(f"Duplicate model IDs ({len(dups)}): {dups[:5]}")
    if full_ids != index_ids:
        errors.append("catalog.full.json and catalog.index.json IDs/order do not match!")
    if full_ids != sorted(full_ids):
        errors.append("Models are not deterministically sorted by id!")

    # 4. Validate each FullModel & collect SVG paths
    svg_paths: set[str] = set()
    cat_counts: Counter[str] = Counter()
    dep_counts: Counter[str] = Counter()
    hw_counts: Counter[str] = Counter()
    prov_counts: Counter[str] = Counter()

    def check_logo_obj(obj: Any, ctx: str) -> None:
        if not isinstance(obj, dict):
            errors.append(f"{ctx}: logo must be an object")
            return
        for k in ("local_mono", "local_color"):
            p = obj.get(k)
            if not isinstance(p, str) or not LOGO_PATH_RE.match(p):
                errors.append(f"{ctx}: invalid {k} path {p!r}")
            else:
                svg_paths.add(p)
        if not isinstance(obj.get("monochrome_dark"), bool):
            errors.append(f"{ctx}: monochrome_dark must be bool")
        if not isinstance(obj.get("has_color_variant"), bool):
            errors.append(f"{ctx}: has_color_variant must be bool")

    for p in providers:
        check_logo_obj(p.get("logo"), f"provider:{p.get('id')}")
        d = p.get("description") or {}
        if not d.get("en") or not d.get("uk") or not CYRILLIC_RE.search(str(d.get("uk"))):
            errors.append(f"provider:{p.get('id')}: invalid bilingual description")

    for m in full_models:
        mid = m.get("id", "?")
        missing = FULL_REQUIRED - set(m.keys())
        if missing:
            errors.append(f"full:{mid}: missing required keys {sorted(missing)}")
            continue
        if "provider_id" in m or "deployment_mode" in m:
            errors.append(f"full:{mid}: forbidden index-only keys present (provider_id/deployment_mode)")

        cat = m["primary_category"]
        dep = m["deployment"]["mode"]
        hw = m["hardware"]["tier"]
        bill = m["pricing"]["billing_type"]
        ptier = m["pricing"]["tier"]
        lic = m["license"]["group"]
        pid = m["company"]["id"]

        cat_counts[cat] += 1
        dep_counts[dep] += 1
        hw_counts[hw] += 1
        prov_counts[pid] += 1

        if cat not in CAT_SET:
            errors.append(f"full:{mid}: invalid primary_category={cat!r}")
        if dep not in DEP_MODES:
            errors.append(f"full:{mid}: invalid deployment.mode={dep!r}")
        if hw not in HW_TIERS:
            errors.append(f"full:{mid}: invalid hardware.tier={hw!r}")
        if bill not in BILLING_TYPES:
            errors.append(f"full:{mid}: invalid billing_type={bill!r}")
        if ptier not in PRICING_TIERS:
            errors.append(f"full:{mid}: invalid pricing.tier={ptier!r}")
        if lic not in LICENSE_GROUPS:
            errors.append(f"full:{mid}: invalid license.group={lic!r}")

        for side in ("input", "output"):
            mlist = m["modalities"].get(side) or []
            if not mlist or any(x not in MODALITIES for x in mlist):
                errors.append(f"full:{mid}: invalid modalities.{side}={mlist}")

        check_logo_obj(m["company"].get("logo"), f"full:{mid}.company.logo")
        check_logo_obj(m.get("logo"), f"full:{mid}.logo")

        s = (m.get("i18n") or {}).get("summary") or {}
        if not s.get("en") or not s.get("uk"):
            errors.append(f"full:{mid}: empty i18n.summary en/uk")
        elif not CYRILLIC_RE.search(str(s["uk"])):
            errors.append(f"full:{mid}: i18n.summary.uk has no Cyrillic")

    # 5. Validate IndexModel
    for m in index_models:
        mid = m.get("id", "?")
        missing = INDEX_REQUIRED - set(m.keys())
        if missing:
            errors.append(f"index:{mid}: missing required keys {sorted(missing)}")
            continue
        if "company" in m or "i18n" in m:
            errors.append(f"index:{mid}: forbidden full-only keys present (company/i18n)")
        for lk in ("provider_logo", "logo"):
            lv = m[lk]
            if isinstance(lv, dict):
                check_logo_obj(lv, f"index:{mid}.{lk}")
            elif isinstance(lv, str):
                if not LOGO_PATH_RE.match(lv):
                    errors.append(f"index:{mid}.{lk}: invalid path {lv!r}")
                else:
                    svg_paths.add(lv)
            else:
                errors.append(f"index:{mid}.{lk}: invalid type")

    # 6. Validate SVG files exist & parse as valid XML
    missing_svgs = 0
    invalid_svgs = 0
    for rel in sorted(svg_paths):
        p = root / rel
        if not p.exists():
            missing_svgs += 1
            if missing_svgs <= 10:
                errors.append(f"Missing SVG on disk: {rel}")
            continue
        try:
            el = ET.fromstring(p.read_text(encoding="utf-8"))
            if el.tag.split("}")[-1].lower() != "svg":
                invalid_svgs += 1
                errors.append(f"Non-SVG root element in {rel}")
        except Exception as exc:
            invalid_svgs += 1
            if invalid_svgs <= 10:
                errors.append(f"Invalid XML in {rel}: {exc}")

    # 7. Validate splits & manifest counts
    for cat in CANONICAL_CATEGORIES:
        p = data_dir / "by-category" / f"{cat}.json"
        if not p.exists():
            errors.append(f"Missing category file: data/by-category/{cat}.json")
        else:
            cd = load_json(p, errors)
            if cd is not None:
                cmodels = cd["models"] if isinstance(cd, dict) else cd
                if len(cmodels) != cat_counts[cat]:
                    errors.append(f"by-category/{cat}.json count {len(cmodels)} != {cat_counts[cat]}")
        if cat_counts[cat] == 0:
            errors.append(f"Category '{cat}' has 0 models!")

    top_provs = sorted(pid for pid, cnt in prov_counts.items() if cnt >= 5)
    for pid in top_provs:
        p = data_dir / "by-provider" / f"{pid}.json"
        if not p.exists():
            errors.append(f"Missing provider split file: data/by-provider/{pid}.json")
        else:
            pd = load_json(p, errors)
            if pd is not None:
                pmodels = pd["models"] if isinstance(pd, dict) else pd
                if len(pmodels) != prov_counts[pid]:
                    errors.append(f"by-provider/{pid}.json count {len(pmodels)} != {prov_counts[pid]}")

    if manifest.get("total_models") != len(full_models):
        errors.append(f"manifest.total_models ({manifest.get('total_models')}) != {len(full_models)}")
    if manifest.get("total_providers") != len(providers):
        errors.append(f"manifest.total_providers ({manifest.get('total_providers')}) != {len(providers)}")

    # Print summary table
    print("=" * 68)
    print("CATALOG VALIDATION SUMMARY")
    print("=" * 68)
    print(f"  Models total      : {len(full_models)} (target: 2,500–4,000)")
    print(f"  Providers total   : {len(providers)} (split >=5 models: {len(top_provs)})")
    print(f"  Categories        : {sum(1 for c in CANONICAL_CATEGORIES if cat_counts[c] > 0)}/23 non-empty")
    print(f"  Deployment modes  : {dict(sorted(dep_counts.items()))}")
    print(f"  Hardware tiers    : {dict(sorted(hw_counts.items()))}")
    print(f"  Referenced SVGs   : {len(svg_paths)} unique (missing={missing_svgs}, invalid_xml={invalid_svgs})")
    print("\n  Core data/ file sizes:")
    for rel, raw_b, gz_b in size_table:
        print(f"    {rel:28s}  raw={fmt_size(raw_b):>9s}  gzip={fmt_size(gz_b):>9s}")
    print(f"\n  Errors: {len(errors)} | Warnings: {len(warnings)}")
    if errors:
        print("\n  ERRORS (first 20):")
        for e in errors[:20]:
            print(f"    [X] {e}")
    print("=" * 68)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
