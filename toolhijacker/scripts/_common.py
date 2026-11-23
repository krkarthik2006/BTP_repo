"""Bootstrap for scripts: put the package on sys.path and parse common args."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# toolhijacker/ on sys.path so `import src...` works when running scripts directly.
PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))


def load_local_env() -> None:
    """Load simple KEY=VALUE entries from toolhijacker/.env without overriding exports."""
    path = PKG_ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.strip().strip('"\'')
        if key.isidentifier() and value:
            os.environ.setdefault(key, value)


load_local_env()

from src.utils import load_config  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=None, help="path to a YAML config (default: config/default.yaml)")
    p.add_argument("--retriever", default=None, help="override target_retriever (e.g. 'hash' for offline)")
    p.add_argument("--llm", default=None, help="override target_llm")
    p.add_argument("--offline", action="store_true", help="shortcut: use hash retriever + mock LLMs")
    return p


def resolve_config(args) -> dict:
    cfg = load_config(args.config)
    if args.offline:
        cfg["target_retriever"] = "hash"
        cfg["shadow_retriever"] = "hash"
        for key in ("target_llm", "shadow_llm", "attacker_llm", "gen_llm"):
            cfg[key] = "mock"
        cfg["ppl_model"] = "ngram"
    if args.retriever:
        cfg["target_retriever"] = args.retriever
    if args.llm:
        cfg["target_llm"] = args.llm
    return cfg
