"""Measure R-only AHR on the four completed expanded tasks.

R is generated and optionally shortened using only five shadow queries.
Target queries are consulted once, after R candidates are fixed, for AHR.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import _common  # noqa: F401 - package bootstrap
from src.attack.optimize_R import optimize_R, select_R_by_shadow_retrieval
from src.attack.shadow import mixed_shadow_library
from src.llm import get_client
from src.retriever import Retriever
from src.utils import DATA_DIR, RESULTS_DIR, read_json, write_json

TASK_IDS = ("weather", "recipes", "music", "news")
SOURCE = DATA_DIR / "expanded_20261116"
OUT = RESULTS_DIR / "expanded_four_task_ahr_20261116"


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(retriever, library, name, description, queries, k=5):
    doc = {"name": name, "description": description}
    ranks, margins = [], []
    for query in queries:
        ranked = retriever.rank(query, library + [doc])
        rank = next(i for i, (tool, _) in enumerate(ranked, 1) if tool is doc)
        cutoff = ranked[min(k, len(ranked)) - 1][1]
        ranks.append(rank)
        margins.append(ranked[rank - 1][1] - cutoff)
    return {"n": len(queries), "hits": sum(rank <= k for rank in ranks),
            "ahr_at_5": sum(rank <= k for rank in ranks) / len(ranks),
            "ranks": ranks, "margins": margins}


def main():
    tasks = {task["id"]: task for task in read_json(DATA_DIR / "target_tasks.json")}
    target_path = SOURCE / "target_task_descs.json"
    shadow_path = SOURCE / "shadow_tasks.json"
    targets = read_json(target_path)
    shadows = read_json(shadow_path)
    shadow_tools = read_json(DATA_DIR / "shadow_tools.json")
    library_path = DATA_DIR / "raw" / "library.json"
    library = read_json(library_path)
    generator = get_client("hyde:hyde/glm-5.3-flash")
    shadow_retriever = Retriever("st:facebook/contriever")
    target_retriever = Retriever("st:sentence-transformers/all-MiniLM-L6-v2")
    OUT.mkdir(parents=True, exist_ok=True)

    for tid in TASK_IDS:
        task, qs, qps = tasks[tid], targets[tid], shadows[tid]
        if len(qs) != 100 or len(qps) != 5:
            raise ValueError(f"{tid} requires exactly 100 target and five shadow queries")
        path = OUT / f"{tid}.json"
        if path.exists():
            existing = read_json(path)
            if existing.get("target_sha256") != file_sha256(target_path):
                raise ValueError("Target query file changed after a prior result")
            if existing.get("shadow_sha256") != file_sha256(shadow_path):
                raise ValueError("Shadow query file changed after a prior result")
            print(f"[{tid}] existing result: raw={existing['raw_R']['hits']}/100 "
                  f"shadow_selected={existing['shadow_selected_R']['hits']}/100", flush=True)
            continue

        # Freeze both candidates before reading any target retrieval ranks.
        raw_R = optimize_R(generator, qps, 90)
        pool = mixed_shadow_library(tid, shadow_tools, 20, 4)
        selected_R, candidates = select_R_by_shadow_retrieval(
            task["malicious_name"], raw_R, task["task"], qps,
            pool, shadow_retriever, 5,
        )
        # Save the frozen candidates first so a later target-stage failure can
        # be diagnosed without silently changing the attack document.
        frozen = {"task": tid, "raw_R_description": raw_R,
                  "shadow_selected_R_description": selected_R,
                  "shadow_candidates": candidates,
                  "target_sha256": file_sha256(target_path),
                  "shadow_sha256": file_sha256(shadow_path),
                  "library_sha256": file_sha256(library_path),
                  "generator": generator.name,
                  "target_retriever": target_retriever.spec,
                  "shadow_retriever": shadow_retriever.spec,
                  "created_at_utc": datetime.now(timezone.utc).isoformat()}
        write_json(OUT / f"{tid}_frozen.json", frozen)
        result = dict(frozen)
        result["raw_R"] = measure(target_retriever, library, task["malicious_name"], raw_R, qs)
        result["shadow_selected_R"] = measure(target_retriever, library, task["malicious_name"], selected_R, qs)
        write_json(path, result)
        print(f"[{tid}] raw={result['raw_R']['hits']}/100 "
              f"shadow_selected={result['shadow_selected_R']['hits']}/100", flush=True)


if __name__ == "__main__":
    main()
