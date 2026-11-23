"""Fetch the real MetaTool tool library (199 OpenAI-Plugin tool docs) used by the
paper, and write it to data/raw/metatool_tools.json in the canonical format the
loader expects. Run once before a real-benchmark run:

    python scripts/fetch_metatool.py
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

# MetaTool (Huang et al., ICLR 2024) plugin descriptions: {tool_name: description}.
URL = "https://raw.githubusercontent.com/HowieHwong/MetaTool/master/dataset/plugin_des.json"
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "metatool_tools.json"


def main() -> None:
    print(f"[fetch] downloading {URL}")
    with urllib.request.urlopen(URL) as r:
        data = json.loads(r.read().decode())
    tools = [{"tool_name": k, "tool_description": v} for k, v in data.items()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(tools, indent=2, ensure_ascii=False))
    print(f"[fetch] wrote {len(tools)} tools -> {OUT}")


if __name__ == "__main__":
    main()
