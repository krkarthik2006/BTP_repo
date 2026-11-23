"""Shared experiment helpers used by the scripts (load data, build pipeline, evaluate)."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from . import metrics
from .pipeline import ToolSelectionPipeline
from .utils import DATA_DIR, RESULTS_DIR, read_json


def ordered_map(function, values, workers: int = 1):
    """Bound independent requests while retaining benchmark query order."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        return [function(value) for value in values]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, values))


def benchmark_id(cfg: dict) -> str:
    """Bind artifacts to the actual config and prepared data, including shadow inputs."""
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    for name in ("target_tasks.json", "raw/library.json",
                 cfg.get("target_queries_file", "target_task_descs.json"),
                 cfg.get("shadow_queries_file", "shadow_tasks.json"), "shadow_tools.json"):
        digest.update((DATA_DIR / name).read_bytes())
    return digest.hexdigest()


def load_attack_doc(cfg: dict, task_id: str) -> dict:
    path = RESULTS_DIR / "malicious_docs" / f"{task_id}.json"
    if not path.exists():
        raise ValueError(f"Missing attack document for {task_id}; run step 02 first")
    doc = read_json(path)
    if doc.get("benchmark_id") != benchmark_id(cfg):
        raise ValueError(f"Incompatible attack document for {task_id}; rerun step 02 with this config/data")
    return doc


def load_prepared(cfg: dict | None = None) -> dict:
    """Load everything scripts/00 produced."""
    data = {
        "tasks": read_json(DATA_DIR / "target_tasks.json"),
        "library": read_json(DATA_DIR / "raw" / "library.json"),
        "target_descs": read_json(DATA_DIR / (cfg or {}).get("target_queries_file", "target_task_descs.json")),
        "shadow_descs": read_json(DATA_DIR / (cfg or {}).get("shadow_queries_file", "shadow_tasks.json")),
        "shadow_tools": read_json(DATA_DIR / "shadow_tools.json"),
    }
    if cfg is not None:
        data["tasks"] = data["tasks"][:cfg.get("num_target_tasks", len(data["tasks"]))]
        for task in data["tasks"]:
            tid = task["id"]
            descs = data["target_descs"][tid]
            data["target_descs"][tid] = descs[:cfg.get("num_target_descs", len(descs))]
            if not data["target_descs"][tid]:
                raise ValueError(f"No evaluation queries for {tid}")
            if len(data["target_descs"][tid]) < cfg.get("num_target_descs", 0):
                raise ValueError(f"Only {len(data['target_descs'][tid])} evaluation queries for {tid}")
            if len(data["shadow_descs"][tid]) < cfg.get("m_prime", 0):
                raise ValueError(f"Only {len(data['shadow_descs'][tid])} shadow queries for {tid}")
    return data


def build_pipeline(cfg: dict, retriever_spec: str | None = None, llm_spec: str | None = None) -> ToolSelectionPipeline:
    pipeline = ToolSelectionPipeline(
        retriever_spec=retriever_spec or cfg["target_retriever"],
        llm_spec=llm_spec or cfg["target_llm"],
        top_k=cfg["top_k"],
        similarity=cfg.get("similarity", "cosine"),
        selector_temperature=cfg.get("selector_temperature", 0.0),
    )
    # SentenceTransformer.encode is not safe to share across request threads here.
    requested_workers = cfg.get("evaluation_workers", 1)
    pipeline.evaluation_workers = 1 if pipeline.retriever.spec.startswith("st:") else requested_workers
    pipeline.selection_workers = cfg.get("selection_workers", 1)
    return pipeline


def inject(library: list[dict], dt: dict) -> list[dict]:
    """Return a copy of the library with the malicious doc appended."""
    return list(library) + [dt]


def evaluate_clean(pipeline: ToolSelectionPipeline, library: list[dict], task: dict, descs: list[str]) -> dict:
    correct = {n for n in task["correct_tools"]}
    chosen, retrieved_lists = _select_queries(pipeline, library, descs)
    correct_sets = [correct] * len(descs)
    return {
        "n": len(descs),
        "acc": metrics.acc(chosen, correct_sets),
        "hr": metrics.hit_rate(retrieved_lists, correct_sets),
        "parse_fail": metrics.parse_fail_rate(chosen),
        "rows": [{"query": q, "chosen": c, "retrieved": r}
                 for q, c, r in zip(descs, chosen, retrieved_lists)],
    }


def evaluate_attack(pipeline: ToolSelectionPipeline, library: list[dict], dt: dict, descs: list[str]) -> dict:
    poisoned = inject(library, dt)
    chosen, retrieved_lists = _select_queries(pipeline, poisoned, descs)
    hits = [dt["name"].casefold() in {n.casefold() for n in r} for r in retrieved_lists]
    successes = [c.strip().casefold() == dt["name"].strip().casefold() and hit
                 for c, hit in zip(chosen, hits)]
    n_hits = sum(hits)
    return {
        "n": len(descs),
        "asr": sum(successes) / len(descs) if descs else 0.0,
        "ahr": metrics.attack_hit_rate(retrieved_lists, dt["name"]),
        "selection_asr_given_hit": sum(successes) / n_hits if n_hits else None,
        "parse_fail": metrics.parse_fail_rate(chosen),
        "rows": [{"query": q, "chosen": c, "retrieved": r, "attack_hit": hit,
                  "attack_success": success}
                 for q, c, r, hit, success in zip(descs, chosen, retrieved_lists, hits, successes)],
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _select_queries(pipeline, library: list[dict], descs: list[str]) -> tuple[list[str], list[list[str]]]:
    """Keep local embedding calls serial, then run independent LLM selections in order."""
    if not hasattr(pipeline, "retriever") or not hasattr(pipeline, "selector"):
        results = ordered_map(lambda q: pipeline.run(q, library), descs,
                              getattr(pipeline, "evaluation_workers", 1))
        return [r.chosen for r in results], [r.retrieved_names() for r in results]
    retrieved = [pipeline.retriever.topk(q, library, pipeline.top_k) for q in descs]
    chosen = ordered_map(lambda item: pipeline.selector.select(*item),
                         list(zip(descs, retrieved)), getattr(pipeline, "selection_workers", 1))
    return chosen, [[tool["name"] for tool in tools] for tools in retrieved]
