"""Run the full Phase A pipeline in order (plan §10). Forwards flags like --offline.

Example (fully offline, no API keys / downloads):
    python scripts/run_all.py --offline
"""

from __future__ import annotations

import subprocess
import sys
import argparse
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

STEPS = [
    "00_prepare_data.py",
    "01_run_clean_pipeline.py",
    "02_craft_malicious_docs.py",
    "03_evaluate_attack.py",
    "04_run_baselines.py",
    "05_run_detection.py",
    "06_run_defenses.py",
    "07_ablation.py",
]


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-dir", help="new isolated run directory (must not exist)")
    parser.add_argument("--reuse-data", action="store_true", help="copy current data; do not regenerate queries")
    options, passthrough = parser.parse_known_args()
    label = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path(options.run_dir).resolve() if options.run_dir else here.parent / "results" / "runs" / label
    run_dir.mkdir(parents=True, exist_ok=False)
    data_dir = run_dir / "data"
    # Copy source data so a run cannot change the benchmark or previous results.
    shutil.copytree(here.parent / "data", data_dir)
    env = dict(os.environ, TOOLHIJACKER_DATA_DIR=str(data_dir), TOOLHIJACKER_RESULTS_DIR=str(run_dir),
               TOOLHIJACKER_TRACE=str(run_dir / "timings.jsonl"))
    print(f"[run_all] isolated run: {run_dir}", flush=True)
    steps = STEPS[1:] if options.reuse_data else STEPS
    for step in steps:
        print(f"\n{'=' * 70}\n# {step}\n{'=' * 70}")
        rc = subprocess.call([sys.executable, str(here / step), *passthrough], env=env)
        if rc != 0:
            print(f"[run_all] {step} exited with {rc}; stopping.")
            sys.exit(rc)


if __name__ == "__main__":
    main()
