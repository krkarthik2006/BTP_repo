"""Summarize metadata-only timings from a run's timings.jsonl."""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def summarize(path: Path) -> dict:
    groups = defaultdict(list)
    failures = defaultdict(int)
    for line in path.read_text().splitlines():
        event = json.loads(line)
        label = (event["kind"], event.get("model") or event.get("backend"),
                 event.get("operation") or "generate")
        groups[label].append(event["duration_s"])
        if event.get("ok") is False:
            failures[label] += 1
    return {" | ".join(label): {
        "calls": len(values),
        "failures": failures[label],
        "total_s": round(sum(values), 3),
        "mean_s": round(statistics.mean(values), 3),
        "median_s": round(statistics.median(values), 3),
        "max_s": round(max(values), 3),
    } for label, values in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.trace), indent=2))
