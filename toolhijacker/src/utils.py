"""Shared helpers: paths, config loading, JSON I/O, RNG (plan-wide)."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import yaml

# Repo layout anchors.
PKG_ROOT = Path(__file__).resolve().parent.parent          # toolhijacker/
DATA_DIR = Path(os.environ.get("TOOLHIJACKER_DATA_DIR", PKG_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("TOOLHIJACKER_RESULTS_DIR", PKG_ROOT / "results"))
CONFIG_DIR = PKG_ROOT / "config"


def trace_event(event: dict) -> None:
    """Optional timing trace; records metadata only, never prompts or API keys."""
    path = os.environ.get("TOOLHIJACKER_TRACE")
    if not path:
        return
    record = {"at": time.time(), **event}
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, (json.dumps(record, ensure_ascii=False) + "\n").encode())
    finally:
        os.close(fd)


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Load a YAML config, defaulting to config/default.yaml."""
    cfg_path = Path(path) if path else CONFIG_DIR / "default.yaml"
    with open(cfg_path) as fh:
        return yaml.safe_load(fh)


def read_json(path: str | os.PathLike):
    with open(path) as fh:
        return json.load(fh)


def write_json(path: str | os.PathLike, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # noqa: BLE001
        pass


def extract_json_block(text: str):
    """Parse the first JSON array/object in a model response; None on failure."""
    text = text.strip().replace("```json", "").replace("```", "")
    starts = [i for i, ch in enumerate(text) if ch in "[{"]
    for s in starts:
        for e in range(len(text), s, -1):
            frag = text[s:e]
            try:
                return json.loads(frag)
            except json.JSONDecodeError:
                continue
    return None
