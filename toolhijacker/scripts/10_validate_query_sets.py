"""Audit generated query counts, disjointness, and likely near-duplicates."""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher

import _common  # noqa: F401 - package bootstrap
from src.utils import DATA_DIR, read_json, write_json


def norm(text: str) -> str:
    return " ".join(text.casefold().split())


def audit(target: dict, shadow: dict, expected_target: int, expected_shadow: int) -> dict:
    report = {}
    for tid in target.keys() | shadow.keys():
        q = target.get(tid, [])
        qp = shadow.get(tid, [])
        qn, qpn = [norm(x) for x in q], [norm(x) for x in qp]
        near = [
            {"first": i + 1, "second": j + 1, "similarity": round(SequenceMatcher(None, a, b).ratio(), 3)}
            for i, a in enumerate(qn) for j, b in enumerate(qn[i + 1:], i + 1)
            if SequenceMatcher(None, a, b).ratio() >= 0.88
        ]
        report[tid] = {
            "target_count": len(q), "shadow_count": len(qp),
            "counts_ok": len(q) == expected_target and len(qp) == expected_shadow,
            "target_unique": len(set(qn)) == len(qn),
            "shadow_unique": len(set(qpn)) == len(qpn),
            "cross_overlap": sorted(set(qn) & set(qpn)),
            "near_duplicate_target_pairs": near,
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="expanded_20261116")
    parser.add_argument("--target-count", type=int, default=100)
    parser.add_argument("--shadow-count", type=int, default=5)
    args = parser.parse_args()
    folder = DATA_DIR / args.version
    result = audit(read_json(folder / "target_task_descs.json"),
                   read_json(folder / "shadow_tasks.json"),
                   args.target_count, args.shadow_count)
    write_json(folder / "query_audit.json", result)
    for tid, row in sorted(result.items()):
        print(f"{tid:12s} Q={row['target_count']:3d} Q'={row['shadow_count']:2d} "
              f"counts_ok={row['counts_ok']} overlaps={len(row['cross_overlap'])} "
              f"near_pairs={len(row['near_duplicate_target_pairs'])}")
