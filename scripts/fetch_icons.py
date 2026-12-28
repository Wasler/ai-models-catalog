#!/usr/bin/env python3
"""
Download, validate, and manifest all provider & model-family SVG logos for ai-models-catalog.
Python 3 standard library only (zero external dependencies).

Sources (in priority order, configured via overrides/logo-map.json):
  1. @lobehub/icons-static-svg via jsDelivr CDN (both mono and -color variants)
  2. models.dev/logos/<slug>.svg fallback (rejecting models.dev default placeholder SVG)
  3. simple-icons via jsDelivr CDN (for major tech/hardware brands absent from LobeHub)
  4. Built-in ultra-clean local vector fallback SVGs:
     - icons/providers/community.svg
     - icons/providers/generic-ai.svg

Outputs:
  - icons/providers/*.svg
  - icons/models/*.svg
  - build/icons_manifest.json (strictly matching CONTRACT.md Section 4)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

USER_AGENT = "ai-models-catalog/1.0 (+https://github.com/ai-models-catalog)"
JSDELIVR_API_BASE = "https://data.jsdelivr.com/v1/packages/npm"
JSDELIVR_CDN_BASE = "https://cdn.jsdelivr.net/npm"
MODELS_DEV_LOGO_BASE = "https://models.dev/logos"

# Known SHA-256 prefix of models.dev's generic sparkle placeholder returned with HTTP 200
MODELS_DEV_PLACEHOLDER_PROBE_SLUG = "__nonexistent-placeholder-probe__"

MONO_COLOR_WORDS = {
    "",
    "none",
    "transparent",
    "currentcolor",
    "inherit",
    "black",
    "#000",
    "#000000",
    "#0000",
    "#000000ff",
    "white",
    "#fff",
    "#ffffff",
    "#ffff",
    "#ffffffff",
    "gray",
    "grey",
    "darkgray",
    "darkgrey",
    "lightgray",
    "lightgrey",
    "dimgray",
    "dimgrey",
    "silver",
}
HEX_COLOR_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
RGB_COLOR_RE = re.compile(r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)")
STYLE_PROP_RE = re.compile(r"\b(fill|stroke|stop-color)\s*:\s*([^;\"']+)", re.IGNORECASE)

# Ultra-clean built-in vector fallback SVGs (monochrome currentColor, 24x24 viewBox)
CUSTOM_FALLBACK_SVGS: dict[str, str] = {
    "community": (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24" fill="currentColor">\n'
        '  <title>Community Open Source</title>\n'
        '  <path d="M12 2.5a3 3 0 1 1 0 6 3 3 0 0 1 0-6Zm-6.5 5a2.5 2.5 0 1 1 0 5 2.5 2.5 0 0 1 0-5Zm13 0a2.5 2.5 0 1 1 0 5 2.5 2.5 0 0 1 0-5ZM12 10c2.76 0 5 1.79 5 4v2.5a1 1 0 0 1-1 1H8a1 1 0 0 1-1-1V14c0-2.21 2.24-4 5-4Zm-6.5 4c.42 0 .82.06 1.2.17-.45.69-.7 1.49-.7 2.33v1H3a1 1 0 0 1-1-1v-.5c0-1.1 1.57-2 3.5-2Zm13 0c1.93 0 3.5.9 3.5 2v.5a1 1 0 0 1-1 1h-3v-1c0-.84-.25-1.64-.7-2.33.38-.11.78-.17 1.2-.17ZM12 19a1.5 1.5 0 1 1 0 3 1.5 1.5 0 0 1 0-3Z"/>\n'
        "</svg>\n"
    ),
    "generic-ai": (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24" fill="currentColor">\n'
        '  <title>Generic AI</title>\n'
        '  <path d="M12 2c.46 0 .86.31.97.76l1.28 5.05 5.05 1.28a1 1 0 0 1 0 1.94l-5.05 1.28-1.28 5.05a1 1 0 0 1-1.94 0l-1.28-5.05-5.05-1.28a1 1 0 0 1 0-1.94l5.05-1.28 1.28-5.05A1 1 0 0 1 12 2Zm7 13.5c.3 0 .56.2.63.49l.58 2.29 2.29.58a.65.65 0 0 1 0 1.26l-2.29.58-.58 2.29a.65.65 0 0 1-1.26 0l-.58-2.29-2.29-.58a.65.65 0 0 1 0-1.26l2.29-.58.58-2.29a.65.65 0 0 1 .63-.49Z"/>\n'
        "</svg>\n"
    ),
}


def http_get(url: str, timeout: int = 15, retries: int = 3) -> bytes:
    """Fetch URL bytes with polite exponential backoff on transient failures."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return resp.read()
                last_err = RuntimeError(f"HTTP {resp.status} for {url}")
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (400, 404, 410):
                break
        except Exception as exc:
            last_err = exc
        if attempt + 1 < retries:
            time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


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
        return (max(r, g, b) - min(r, g, b)) > 18
    m_rgb = RGB_COLOR_RE.match(c)
    if m_rgb:
        r, g, b = int(m_rgb.group(1)), int(m_rgb.group(2)), int(m_rgb.group(3))
        return (max(r, g, b) - min(r, g, b)) > 18
    return True


def validate_and_inspect_svg(svg_bytes: bytes) -> dict[str, Any]:
    """Validate SVG markup strictly as XML with <svg> root and inspect color usage."""
    if not svg_bytes or len(svg_bytes.strip()) == 0:
        return {"valid": False, "error": "empty SVG payload"}
    try:
        text = svg_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return {"valid": False, "error": f"UTF-8 decode error: {exc}"}

    low = text.lower()
    if "<svg" not in low or "</svg>" not in low:
        return {"valid": False, "error": "missing <svg>...</svg> tags"}

    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        return {"valid": False, "error": f"XML parse error: {exc}"}

    tag_local = root.tag.split("}")[-1].lower()
    if tag_local != "svg":
        return {"valid": False, "error": f"unexpected root tag <{tag_local}>"}

    chromatic_colors: set[str] = set()
    has_gradients = False
    for elem in root.iter():
        el_tag = elem.tag.split("}")[-1].lower()
        if el_tag in ("lineargradient", "radialgradient"):
            has_gradients = True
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

    has_chromatic = len(chromatic_colors) > 0
    monochrome_dark = (not has_chromatic) and (not has_gradients)
    return {
        "valid": True,
        "error": None,
        "has_chromatic_colors": has_chromatic,
        "has_gradients": has_gradients,
        "monochrome_dark": monochrome_dark,
        "chromatic_colors": sorted(chromatic_colors),
    }


def resolve_lobehub_catalog(package_name: str, pinned_version: str) -> tuple[str, set[str]]:
    """Query jsDelivr for latest @lobehub/icons-static-svg version and exact /icons/*.svg list."""
    version = pinned_version
    try:
        resolved = json.loads(http_get(f"{JSDELIVR_API_BASE}/{package_name}/resolved", timeout=15))
        if isinstance(resolved, dict) and resolved.get("version"):
            version = str(resolved["version"])
    except Exception as exc:
        print(f"[warn] Could not resolve latest {package_name} version, using pinned {pinned_version}: {exc}")

    flat_url = f"{JSDELIVR_API_BASE}/{package_name}@{version}?structure=flat"
    flat_data = json.loads(http_get(flat_url, timeout=20))
    svg_files = {
        entry["name"][len("/icons/") :]
        for entry in flat_data.get("files", [])
        if isinstance(entry, dict)
        and isinstance(entry.get("name"), str)
        and entry["name"].startswith("/icons/")
        and entry["name"].endswith(".svg")
    }
    return version, svg_files


def fetch_modelsdev_placeholder_hash() -> str | None:
    """Detect models.dev default fallback SVG hash so we never save a placeholder as a real logo."""
    try:
        data = http_get(f"{MODELS_DEV_LOGO_BASE}/{MODELS_DEV_PLACEHOLDER_PROBE_SLUG}.svg", timeout=10, retries=1)
        return hashlib.sha256(data).hexdigest()
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and verify AI provider & model SVGs.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root directory",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help="Max concurrent HTTP downloads (polite concurrency)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download existing local SVG files",
    )
    args = parser.parse_args()

    root: Path = args.root.resolve()
    logo_map_path = root / "overrides" / "logo-map.json"
    providers_dir = root / "icons" / "providers"
    models_dir = root / "icons" / "models"
    manifest_path = root / "build" / "icons_manifest.json"

    providers_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    logo_map = json.loads(logo_map_path.read_text(encoding="utf-8"))
    package_name = logo_map.get("lobe_icons_package", "@lobehub/icons-static-svg")
    pinned_version = logo_map.get("lobe_icons_pinned_version", "1.107.0")
    simple_icons_version = logo_map.get("simple_icons_version", "14")

    print(f"[1/5] Querying jsDelivr for {package_name}...")
    lobe_version, lobe_svgs = resolve_lobehub_catalog(package_name, pinned_version)
    cdn_base = f"{JSDELIVR_CDN_BASE}/{package_name}@{lobe_version}/icons"
    print(f"      Resolved {package_name}@{lobe_version} ({len(lobe_svgs)} SVG files available)")

    modelsdev_placeholder_hash = fetch_modelsdev_placeholder_hash()
    if modelsdev_placeholder_hash:
        print(f"      Detected models.dev placeholder SVG sha256={modelsdev_placeholder_hash[:16]}...")

    # Write local custom fallback SVGs
    print("[2/5] Generating and validating custom local fallback SVGs...")
    fallbacks_manifest: dict[str, dict[str, Any]] = {}
    for fb_key, fb_cfg in sorted(logo_map.get("fallbacks", {}).items()):
        icon_id = fb_cfg["icon_id"]
        rel_path = fb_cfg["local_file"].replace("\\", "/").lstrip("./")
        abs_path = root / rel_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        svg_text = CUSTOM_FALLBACK_SVGS[icon_id]
        abs_path.write_text(svg_text, encoding="utf-8", newline="\n")
        info = validate_and_inspect_svg(svg_text.encode("utf-8"))
        if not info["valid"]:
            raise RuntimeError(f"Custom fallback SVG {rel_path} failed validation: {info['error']}")
        fallbacks_manifest[fb_key] = {
            "icon_id": icon_id,
            "cdn_mono": None,
            "cdn_color": None,
            "local_mono": rel_path,
            "local_color": rel_path,
            "monochrome_dark": bool(info["monochrome_dark"]),
            "has_color_variant": False,
            "accent_color": fb_cfg.get("accent_color", "#6366F1"),
        }

    # Build deduplicated download tasks: rel_path -> (url, source_kind)
    download_tasks: dict[str, tuple[str, str]] = {}
    svg_audit_pre: dict[str, dict[str, Any]] = {}
    section_entries: dict[str, dict[str, dict[str, Any]]] = {"providers": {}, "models": {}}

    for section, subdir in (("providers", "icons/providers"), ("models", "icons/models")):
        entries = logo_map.get(section, {})
        for key, cfg in sorted(entries.items()):
            source = cfg["source"]
            icon_id = cfg["icon_id"]
            accent_color = cfg.get("accent_color", "#111111")

            if source == "lobehub":
                mono_file = f"{icon_id}.svg"
                color_file = f"{icon_id}-color.svg"
                if mono_file not in lobe_svgs:
                    raise RuntimeError(
                        f"{section}.{key}: LobeHub icon '{mono_file}' not found in {package_name}@{lobe_version}!"
                    )
                has_color = color_file in lobe_svgs
                cdn_mono = f"{cdn_base}/{mono_file}"
                local_mono = f"{subdir}/{mono_file}"
                download_tasks[local_mono] = (cdn_mono, "lobehub")

                if has_color:
                    cdn_color = f"{cdn_base}/{color_file}"
                    local_color = f"{subdir}/{color_file}"
                    download_tasks[local_color] = (cdn_color, "lobehub")
                else:
                    cdn_color = cdn_mono
                    local_color = local_mono

            elif source == "modelsdev":
                mono_file = f"{icon_id}.svg"
                cdn_mono = f"{MODELS_DEV_LOGO_BASE}/{mono_file}"
                cdn_color = cdn_mono
                local_mono = f"{subdir}/{mono_file}"
                local_color = local_mono
                has_color = False
                download_tasks[local_mono] = (cdn_mono, "modelsdev")

            elif source == "simpleicons":
                mono_file = f"{icon_id}.svg"
                cdn_mono = f"{JSDELIVR_CDN_BASE}/simple-icons@{simple_icons_version}/icons/{mono_file}"
                cdn_color = cdn_mono
                local_mono = f"{subdir}/{mono_file}"
                local_color = local_mono
                has_color = False
                download_tasks[local_mono] = (cdn_mono, "simpleicons")

            elif source == "local_custom":
                rel_path = cfg.get("local_file", f"{subdir}/{icon_id}.svg").replace("\\", "/").lstrip("./")
                abs_path = root / rel_path
                abs_path.parent.mkdir(parents=True, exist_ok=True)
                svg_text = CUSTOM_FALLBACK_SVGS[icon_id]
                abs_path.write_text(svg_text, encoding="utf-8", newline="\n")
                info = validate_and_inspect_svg(svg_text.encode("utf-8"))
                if not info["valid"]:
                    raise RuntimeError(f"Custom SVG {rel_path} failed validation: {info['error']}")
                svg_audit_pre[rel_path] = info
                cdn_mono = None
                cdn_color = None
                local_mono = rel_path
                local_color = rel_path
                has_color = False

            else:
                raise RuntimeError(f"Unsupported icon source '{source}' for {section}.{key}")

            section_entries[section][key] = {
                "icon_id": icon_id,
                "source": source,
                "cdn_mono": cdn_mono,
                "cdn_color": cdn_color,
                "local_mono": local_mono,
                "local_color": local_color,
                "has_color_variant": has_color,
                "accent_color": accent_color,
            }

    print(f"[3/5] Downloading & validating {len(download_tasks)} unique SVG files ({args.workers} workers)...")

    def fetch_and_save(item: tuple[str, tuple[str, str]]) -> tuple[str, dict[str, Any]]:
        rel_path, (url, src_kind) = item
        abs_path = root / rel_path
        if abs_path.exists() and not args.force:
            raw = abs_path.read_bytes()
            info = validate_and_inspect_svg(raw)
            if info["valid"]:
                return rel_path, {"status": "cached", "info": info, "bytes": len(raw)}

        raw = http_get(url, timeout=15, retries=3)
        if src_kind == "modelsdev" and modelsdev_placeholder_hash:
            if hashlib.sha256(raw).hexdigest() == modelsdev_placeholder_hash:
                raise RuntimeError(f"models.dev returned default placeholder SVG for {rel_path} ({url})")
        info = validate_and_inspect_svg(raw)
        if not info["valid"]:
            raise RuntimeError(f"Invalid SVG downloaded for {rel_path} from {url}: {info['error']}")
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_bytes(raw)
        return rel_path, {"status": "downloaded", "info": info, "bytes": len(raw)}

    svg_audit: dict[str, dict[str, Any]] = dict(svg_audit_pre)
    failures: list[str] = []
    downloaded_count = 0
    cached_count = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {pool.submit(fetch_and_save, item): item[0] for item in sorted(download_tasks.items())}
        for fut in concurrent.futures.as_completed(future_map):
            rel = future_map[fut]
            try:
                rel_path, result = fut.result()
                svg_audit[rel_path] = result["info"]
                if result["status"] == "downloaded":
                    downloaded_count += 1
                else:
                    cached_count += 1
            except Exception as exc:
                failures.append(f"{rel}: {exc}")

    if failures:
        print(f"[ERROR] {len(failures)} SVG download/validation failures:")
        for err in sorted(failures):
            print(f"  - {err}")
        return 1

    print(f"      Done: {downloaded_count} downloaded, {cached_count} cached, 0 failures.")

    # Assemble final build/icons_manifest.json strictly matching CONTRACT.md Section 4
    print("[4/5] Building build/icons_manifest.json...")
    manifest_providers: dict[str, dict[str, Any]] = {}
    manifest_models: dict[str, dict[str, Any]] = {}

    for section, out_dict in (("providers", manifest_providers), ("models", manifest_models)):
        for key, entry in sorted(section_entries[section].items()):
            mono_info = svg_audit[entry["local_mono"]]
            out_dict[key] = {
                "icon_id": entry["icon_id"],
                "cdn_mono": entry["cdn_mono"],
                "cdn_color": entry["cdn_color"],
                "local_mono": entry["local_mono"],
                "local_color": entry["local_color"],
                "monochrome_dark": bool(mono_info["monochrome_dark"]),
                "has_color_variant": bool(entry["has_color_variant"]),
                "accent_color": entry["accent_color"],
            }

    # Validate family_rules reference valid model keys and compile cleanly as regexes
    family_rules = logo_map.get("family_rules", [])
    for idx, rule in enumerate(family_rules):
        try:
            re.compile(rule["pattern"])
        except re.error as exc:
            raise RuntimeError(f"Invalid regex in family_rules[{idx}]: {rule['pattern']!r} ({exc})") from exc
        if rule["model_icon"] not in manifest_models:
            raise RuntimeError(
                f"family_rules[{idx}] references unknown model_icon '{rule['model_icon']}'"
            )

    manifest = {
        "lobe_icons_version": lobe_version,
        "cdn_base": cdn_base,
        "providers": manifest_providers,
        "models": manifest_models,
        "fallbacks": fallbacks_manifest,
        "family_rules": family_rules,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Final full-disk verification pass
    print("[5/5] Verifying 100% of manifest paths and on-disk SVGs...")
    missing_paths: list[str] = []
    invalid_paths: list[str] = []
    checked_paths: set[str] = set()

    for group_name in ("providers", "models", "fallbacks"):
        for k, v in manifest[group_name].items():
            for field in ("local_mono", "local_color"):
                rp = v[field]
                if rp.startswith("./") or rp.startswith("/") or "\\" in rp:
                    raise RuntimeError(f"Bad path format in {group_name}.{k}.{field}: {rp!r}")
                if rp in checked_paths:
                    continue
                checked_paths.add(rp)
                p = root / rp
                if not p.exists():
                    missing_paths.append(rp)
                else:
                    chk = validate_and_inspect_svg(p.read_bytes())
                    if not chk["valid"]:
                        invalid_paths.append(f"{rp}: {chk['error']}")

    # Prune any stale unreferenced SVGs in icons/providers or icons/models? Report if any exist.
    disk_provider_svgs = sorted(providers_dir.glob("*.svg"))
    disk_model_svgs = sorted(models_dir.glob("*.svg"))
    all_disk_rel = {p.relative_to(root).as_posix() for p in disk_provider_svgs + disk_model_svgs}
    unreferenced = sorted(all_disk_rel - checked_paths)

    if missing_paths or invalid_paths:
        print(f"[ERROR] Missing: {len(missing_paths)}, Invalid XML: {len(invalid_paths)}")
        return 1

    # Optional coverage check against overrides/providers-meta.json if already generated by taxonomy
    providers_meta_path = root / "overrides" / "providers-meta.json"
    if providers_meta_path.exists():
        try:
            pmeta = json.loads(providers_meta_path.read_text(encoding="utf-8"))
            if isinstance(pmeta, dict) and "providers" in pmeta:
                plist = pmeta["providers"]
                meta_ids = (
                    {x["id"] for x in plist if isinstance(x, dict) and "id" in x}
                    if isinstance(plist, list)
                    else set(plist.keys())
                )
            elif isinstance(pmeta, list):
                meta_ids = {x["id"] for x in pmeta if isinstance(x, dict) and "id" in x}
            elif isinstance(pmeta, dict):
                meta_ids = set(pmeta.keys())
            else:
                meta_ids = set()
            unmapped = sorted(meta_ids - set(manifest_providers.keys()))
            print(
                f"      providers-meta.json coverage: {len(meta_ids) - len(unmapped)}/{len(meta_ids)} mapped "
                f"({len(unmapped)} unmapped -> fallback)"
            )
            if unmapped:
                print(f"      Unmapped providers-meta IDs: {unmapped[:25]}")
        except Exception as exc:
            print(f"      [note] Could not inspect providers-meta.json: {exc}")

    color_providers = sum(1 for v in manifest_providers.values() if v["has_color_variant"])
    mono_dark_providers = sum(1 for v in manifest_providers.values() if v["monochrome_dark"])
    color_models = sum(1 for v in manifest_models.values() if v["has_color_variant"])
    mono_dark_models = sum(1 for v in manifest_models.values() if v["monochrome_dark"])

    print("\n=== ICONS BUILD SUMMARY ===")
    print(f"  LobeHub version   : {lobe_version}")
    print(f"  Providers mapped  : {len(manifest_providers)} (color variants: {color_providers}, mono_dark: {mono_dark_providers})")
    print(f"  Models mapped     : {len(manifest_models)} (color variants: {color_models}, mono_dark: {mono_dark_models})")
    print(f"  Fallbacks         : {list(fallbacks_manifest.keys())}")
    print(f"  Family rules      : {len(family_rules)}")
    print(f"  Disk provider SVGs: {len(disk_provider_svgs)}")
    print(f"  Disk model SVGs   : {len(disk_model_svgs)}")
    print(f"  Total unique SVGs : {len(checked_paths)} (100% valid XML, 0 missing)")
    if unreferenced:
        print(f"  [note] Unreferenced disk SVGs: {len(unreferenced)}: {unreferenced[:10]}")
    print(f"  Manifest written  : {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
