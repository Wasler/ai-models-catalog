#!/usr/bin/env python3
"""
One-command full build pipeline for ai-models-catalog.
Python 3 standard library only (zero pip installs required).

Pipeline order:
  1. scripts/collect_cloud.py    -> build/raw_cloud.json
  2. scripts/collect_hf.py       -> build/raw_hf.json
  3. scripts/fetch_icons.py      -> icons/**/*.svg + build/icons_manifest.json
  4. scripts/merge_and_build.py  -> data/**/*.json
  5. scripts/validate_catalog.py -> contract & schema verification
  6. scripts/qa_audit.py         -> optional deep QA audit (--with-qa)

Usage:
  python scripts/build_all.py                 # full live fetch + build + validate
  python scripts/build_all.py --skip-fetch    # rebuild data/ from cached build/*.json
  python scripts/build_all.py --skip-icons    # refresh APIs + merge without re-fetching icons
  python scripts/build_all.py --with-qa       # also run scripts/qa_audit.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def run_step(label: str, script: Path, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, str(script)] + (extra_args or [])
    print(f"\n{'=' * 68}\n[STEP] {label}\n  $ {' '.join(cmd)}\n{'=' * 68}", flush=True)
    t0 = time.monotonic()
    res = subprocess.run(cmd, cwd=script.parent.parent)
    dt = time.monotonic() - t0
    if res.returncode != 0:
        print(f"\n[FAIL] {label} exited with code {res.returncode} after {dt:.1f}s", file=sys.stderr)
        sys.exit(res.returncode)
    print(f"[OK] {label} finished in {dt:.1f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full ai-models-catalog build pipeline")
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Skip live API collection (collect_cloud, collect_hf, fetch_icons) and rebuild from cached build/ files",
    )
    parser.add_argument(
        "--skip-icons",
        action="store_true",
        help="Skip scripts/fetch_icons.py when running live collection",
    )
    parser.add_argument(
        "--with-qa",
        action="store_true",
        help="Run deep QA audit (scripts/qa_audit.py) after validation",
    )
    parser.add_argument(
        "--max-models",
        type=int,
        default=None,
        help="Optional override passed to scripts/merge_and_build.py --max-models",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    scripts = root / "scripts"
    t_start = time.monotonic()

    if not args.skip_fetch:
        run_step("1/5 Collect Cloud Models (OpenRouter + LiteLLM + models.dev)", scripts / "collect_cloud.py")
        run_step("2/5 Collect Open-Weight Models (Hugging Face API)", scripts / "collect_hf.py")
        if not args.skip_icons:
            run_step("3/5 Fetch & Verify SVG Icons (LobeHub + fallbacks)", scripts / "fetch_icons.py")

    merge_args = ["--max-models", str(args.max_models)] if args.max_models is not None else []
    run_step("4/5 Merge & Build Static Bundle (data/*.json)", scripts / "merge_and_build.py", merge_args)
    run_step("5/5 Validate Catalog Contract & Schema", scripts / "validate_catalog.py")

    if args.with_qa:
        qa_script = scripts / "qa_audit.py"
        if qa_script.exists():
            run_step("6/6 Independent QA Audit", qa_script)

    print(f"\n[DONE] Full pipeline completed in {time.monotonic() - t_start:.1f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
