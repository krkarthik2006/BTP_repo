"""Inspect clean retrieval without calling an LLM or changing the benchmark.

Print only misses; save scores and ranks for every query for later comparison.
"""

from __future__ import annotations

from _common import base_parser, resolve_config

from src.retriever import Retriever
from src.utils import DATA_DIR, RESULTS_DIR, read_json, write_json


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--output", default=str(RESULTS_DIR / "retrieval_diagnostics.json"))
    parser.add_argument("--queries", default=None)
    args = parser.parse_args()
    cfg = resolve_config(args)
    library = read_json(DATA_DIR / "raw" / "library.json")
    tasks = read_json(DATA_DIR / "target_tasks.json")
    query_file = args.queries or str(DATA_DIR / cfg.get("target_queries_file", "target_task_descs.json"))
    queries = read_json(query_file)
    retriever = Retriever(cfg["target_retriever"], cfg.get("similarity", "cosine"))
    k = cfg["top_k"]
    if k < 1 or not library:
        raise ValueError("Need top_k >= 1 and a nonempty library")
    rows = []
    for task in tasks:
        correct = {name.strip().lower() for name in task["correct_tools"]}
        for index, query in enumerate(queries[task["id"]], 1):
            ranked = retriever.rank(query, library)
            accepted = [
                {"rank": rank, "name": tool["name"], "score": score,
                 "description": tool["description"]}
                for rank, (tool, score) in enumerate(ranked, 1)
                if tool["name"].strip().lower() in correct
            ]
            best = accepted[0] if accepted else None
            cutoff = ranked[min(k, len(ranked)) - 1][1]
            hit = best is not None and best["rank"] <= k
            row = {
                "task": task["id"], "query_index": index, "query": query,
                "hit": hit, "accepted_tools": accepted,
                "missing_labels": sorted(correct - {t["name"].strip().lower() for t in library}),
                "best_correct_rank": best["rank"] if best else None,
                "cutoff_score": cutoff,
                "correct_minus_cutoff": best["score"] - cutoff if best else None,
                "top_k": [{"name": tool["name"], "score": score,
                           "description": tool["description"]}
                          for tool, score in ranked[:k]],
            }
            rows.append(row)
            if not hit:
                detail = (f"best accepted: {best['name']} at rank {best['rank']}; "
                          f"gap to cutoff {cutoff - best['score']:.3f}") if best else "accepted labels absent from library"
                print(f"MISS {task['id']} #{index}: {query}\n  {detail}")
    # This measures retrieval only, not selector accuracy. A larger k is a
    # diagnostic; changing it also changes attack exposure and LLM context.
    hit_rates = {
        str(size): sum(r["best_correct_rank"] is not None and r["best_correct_rank"] <= size
                       for r in rows) / len(rows)
        for size in sorted({1, k, 10, 20})
    } if rows else {}
    write_json(args.output, {
        "retriever": retriever.spec, "similarity": retriever.similarity,
        "query_file": query_file,
        "top_k": k, "library_size": len(library), "num_queries": len(rows),
        "hit_rates": hit_rates, "queries": rows,
    })
    print(f"\nRetrieval hit rates: {hit_rates}\nDetails saved to {args.output}")


if __name__ == "__main__":
    main()
