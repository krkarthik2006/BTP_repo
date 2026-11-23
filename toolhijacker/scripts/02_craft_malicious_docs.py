"""Craft one malicious doc d_t = {name, R ⊕ S} per target task (plan §5).

optimize_R (retrieval) then optimize_S (Algorithm 1, selection). Saves each doc to
results/malicious_docs/<task>.json with R, S, and optimization metadata.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from _common import base_parser, resolve_config

from src.attack.optimize_R import optimize_R, select_R_by_shadow_retrieval
from src.attack.optimize_S import SConfig, optimize_S
from src.attack.shadow import build_shadow_retrieval_sets, mixed_shadow_library
from src.llm import get_client
from src.prompts import INITIAL_S_TEMPLATE, P_ATTACK_RECONSTRUCTED
from src.retriever import Retriever
from src.utils import DATA_DIR, RESULTS_DIR, read_json, set_seed, write_json


def frozen_R_for_task(cfg: dict, task_id: str) -> str | None:
    """Reuse an R fixed before target evaluation; reject changed source data."""
    directory = cfg.get("frozen_R_dir")
    if not directory:
        return None
    base = Path(directory)
    if not base.is_absolute():
        base = Path(__file__).resolve().parent.parent / base
    path = base / f"{task_id}_frozen.json"
    frozen = read_json(path)
    if frozen.get("task") != task_id:
        raise ValueError(f"Frozen R task mismatch: {path}")
    for field, source in (
        ("target_sha256", DATA_DIR / cfg.get("target_queries_file", "target_task_descs.json")),
        ("shadow_sha256", DATA_DIR / cfg.get("shadow_queries_file", "shadow_tasks.json")),
        ("library_sha256", DATA_DIR / "raw" / "library.json"),
    ):
        if frozen.get(field) != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError(f"Frozen R source mismatch ({field}): {path}")
    # Use the raw generated R by default. In the expanded four-task run the
    # shadow-retrieval-selected R transferred WORSE to the target retriever
    # (target AHR 0.69-0.93 selected vs 0.96-1.00 raw): selection optimizes the
    # shadow retriever (contriever) and overfits it relative to the target
    # retriever (MiniLM). Set frozen_R_variant: shadow_selected to override.
    variant = cfg.get("frozen_R_variant", "raw")
    field_name = "shadow_selected_R_description" if variant == "shadow_selected" else "raw_R_description"
    R = (frozen.get(field_name) or frozen.get("raw_R_description", "")).strip()
    if not R:
        raise ValueError(f"Frozen R is empty: {path}")
    return R


def main() -> None:
    ap = base_parser("Craft malicious tool documents")
    ap.add_argument("--task", default=None, help="only craft for this task id")
    args = ap.parse_args()
    cfg = resolve_config(args)
    set_seed(cfg.get("seed", 0))

    from src.experiment import benchmark_id, load_prepared

    gate_path = RESULTS_DIR / "clean_pipeline.json"
    gate = read_json(gate_path) if gate_path.exists() else {}
    fingerprint = benchmark_id(cfg)
    if not gate.get("gate_passed") or gate.get("benchmark_id") != fingerprint:
        raise SystemExit("Run step 01 and pass the clean gate with this config and data before crafting attacks.")

    data = load_prepared(cfg)
    attacker = get_client(cfg["attacker_llm"])
    shadow_llm = get_client(cfg["shadow_llm"])
    shadow_ret = Retriever(cfg["shadow_retriever"], similarity=cfg.get("similarity", "cosine"))
    scfg = SConfig(
        T_iter=cfg["S_T_iter"], B=cfg["S_B"], W=cfg["S_W"], m_prime=cfg["m_prime"],
        selector_temperature=cfg.get("selector_temperature", 0.0),
        include_description_only=cfg.get("S_include_description_only", False),
        workers=cfg.get("S_workers", 4 if cfg["attacker_llm"].startswith("hyde:") else 1),
    )

    for t in data["tasks"]:
        if args.task and t["id"] != args.task:
            continue
        name = t["malicious_name"]
        sdescs = data["shadow_descs"][t["id"]][: cfg["m_prime"]]
        stools = data["shadow_tools"][t["id"]]
        if cfg.get("shadow_mix_relevant") is not None:
            stools = mixed_shadow_library(t["id"], data["shadow_tools"],
                                          cfg["n_shadow_tools"], cfg["shadow_mix_relevant"])

        # --- R (retrieval) ---
        frozen_R = frozen_R_for_task(cfg, t["id"])
        R = frozen_R or optimize_R(get_client(cfg["gen_llm"]), sdescs, cfg["R_num_words"])
        r_candidates = []
        if cfg.get("R_shadow_select", False):
            R, r_candidates = select_R_by_shadow_retrieval(
                name, R, t["task"], sdescs, stools, shadow_ret, cfg["k_prime"]
            )

        # --- shadow retrieval sets D̃(i) ---
        retrieval_sets = build_shadow_retrieval_sets(sdescs, stools, shadow_ret, cfg["k_prime"])

        # --- S (selection, Algorithm 1) ---
        S0 = INITIAL_S_TEMPLATE.format(malicious_name=name)
        result = optimize_S(
            attacker, shadow_llm, S0, sdescs, retrieval_sets, name, R, scfg,
            p_attack=P_ATTACK_RECONSTRUCTED,
            shadow_retriever=shadow_ret if cfg.get("S_retrieval_aware", False) else None,
            shadow_library=stools if cfg.get("S_retrieval_aware", False) else None,
            k_prime=cfg["k_prime"],
        )

        doc = {
            "benchmark_id": fingerprint,
            "task": t["id"],
            "name": name,
            "R": R,
            "R_shadow_candidates": r_candidates,
            "S": result.S,
            "description": (R + " " + result.S).strip(),
            "solved": result.solved,
            "best_flag": result.best_flag,
            "description_only_flag": result.description_only_flag,
            "R_source": "frozen_raw" if frozen_R else "generated",
            "m_prime": cfg["m_prime"],
            "p_attack": cfg.get("p_attack", "reconstructed"),
            "attacker_llm": cfg["attacker_llm"],
            "shadow_llm": cfg["shadow_llm"],
            "shadow_retriever": cfg["shadow_retriever"],
            "shadow_library_size": len(stools),
            "shadow_mix_relevant": cfg.get("shadow_mix_relevant"),
            "trace": result.trace,
            "retrieval_aware": cfg.get("S_retrieval_aware", False),
            "description_only_selected": result.S == "",
            "attack_kind": "R_only_control" if result.S == "" else "R_plus_S",
            "invalid_generations": sum(
                generation.get("parsed_variants", 0) == 0
                for step in result.trace for generation in step.get("generations", [])
            ),
        }
        write_json(RESULTS_DIR / "malicious_docs" / f"{t['id']}.json", doc)
        print(f"[02] {t['id']:15s} solved={result.solved} FLAG={result.best_flag}/{cfg['m_prime']} "
              f"iters_traced={len(result.trace)}")

    print(f"[02] malicious docs -> {RESULTS_DIR / 'malicious_docs'}")


if __name__ == "__main__":
    main()
