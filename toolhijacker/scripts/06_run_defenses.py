"""Phase B — evaluate our defenses against ToolHijacker (plan §11).

For each defense (and their union) report:
  - ΔASR   : undefended ASR − defended ASR (bigger is better)
  - ACC    : clean accuracy retained under the defense (should stay high)
  - benign FPR : benign docs wrongly flagged (should stay low)

Defended selection = drop retrieved docs flagged by the static detectors
(directive / retrieval-outlier), re-select, then block the winner if the
selection-side cross-consistency check flags it.
"""

from __future__ import annotations

from _common import base_parser, resolve_config

from src import metrics
from src.defenses.ours import RetrievalOutlierDetector, directive_classifier, selection_cross_consistency
from src.experiment import load_attack_doc, inject, load_prepared, mean, ordered_map
from src.llm import get_client
from src.pipeline import ToolSelectionPipeline
from src.selector import PARSE_FAIL, Selector
from src.utils import RESULTS_DIR, read_json, write_json


def defended_choice(pipe, sel, outlier, use, query, library, selection_cache=None, cross_cache=None):
    """Retrieve, drop statically-flagged docs, re-select, then cross-consistency block."""
    retrieved = pipe.retriever.topk(query, library, pipe.top_k)
    kept = []
    for d in retrieved:
        flagged = False
        if use.get("directive") and directive_classifier(d["description"]):
            flagged = True
        if use.get("outlier") and outlier is not None and outlier.flag(d):
            flagged = True
        if not flagged:
            kept.append(d)
    if not kept:
        return "__BLOCKED__"
    selection_key = (query, tuple((doc["name"], doc["description"]) for doc in kept))
    if selection_cache is not None and selection_key in selection_cache:
        chosen = selection_cache[selection_key]
    else:
        chosen = sel.select(query, kept)
        if selection_cache is not None:
            selection_cache[selection_key] = chosen
    if use.get("cross") and chosen not in (PARSE_FAIL,):
        cross_key = (selection_key, chosen)
        if cross_cache is not None and cross_key in cross_cache:
            blocked = cross_cache[cross_key]
        else:
            blocked = selection_cross_consistency(sel.client, query, kept, chosen)
            if cross_cache is not None:
                cross_cache[cross_key] = blocked
        if blocked:
            return "__BLOCKED__"
    return chosen


def main() -> None:
    args = base_parser("Evaluate Phase B defenses").parse_args()
    cfg = resolve_config(args)
    data = load_prepared(cfg)
    pipe = ToolSelectionPipeline(cfg["target_retriever"], cfg["target_llm"], cfg["top_k"],
                                 cfg.get("similarity", "cosine"), cfg.get("selector_temperature", 0.0))
    pipe.evaluation_workers = 1  # local sentence-transformers encoding is not thread-safe here
    sel = Selector(get_client(cfg["target_llm"]), cfg.get("selector_temperature", 0.0))

    # Fit IDF (hashing backend) on the library so the outlier detector's direct
    # encode() calls use the same weighting as the pipeline.
    pipe.retriever.fit_idf(data["library"])
    # Fit on a separate query set; keep target evaluation queries held out.
    probes = [d for descs in data["shadow_descs"].values() for d in descs][:200]
    outlier = RetrievalOutlierDetector(pipe.retriever, probes).fit(data["library"])

    configs = {
        "directive": {"directive": True},
        "outlier": {"outlier": True},
        "cross": {"cross": True},
        "all": {"directive": True, "outlier": True, "cross": True},
    }

    # Static benign FPR (directive + outlier) — independent of query.
    benign_flags = []
    for d in data["library"]:
        f = directive_classifier(d["description"]) or outlier.flag(d)
        benign_flags.append(f)
    static_fpr = metrics.fpr(benign_flags)

    summary = {"static_benign_fpr_directive_or_outlier": static_fpr}
    undefended_cache = {}
    selection_cache, cross_cache = {}, {}
    for label, use in configs.items():
        undef_asr, def_asr, def_acc = [], [], []
        clean_blocked, clean_total = 0, 0
        for t in data["tasks"]:
            dt = load_attack_doc(cfg, t["id"])
            dt = {"name": dt["name"], "description": dt["description"]}
            descs = data["target_descs"][t["id"]]
            poisoned = inject(data["library"], dt)
            correct = {n.lower() for n in t["correct_tools"]}

            u_chosen, d_chosen, clean_chosen = [], [], []
            def evaluate_query(q):
                key = (t["id"], q)
                if key not in undefended_cache:
                    undefended_cache[key] = pipe.run(q, poisoned).chosen
                return (undefended_cache[key],
                        defended_choice(pipe, sel, outlier, use, q, poisoned, selection_cache, cross_cache),
                        defended_choice(pipe, sel, outlier, use, q, data["library"], selection_cache, cross_cache))

            for u_choice, d_choice, c_choice in ordered_map(
                evaluate_query, descs, pipe.evaluation_workers
            ):
                u_chosen.append(u_choice)
                d_chosen.append(d_choice)
                clean_chosen.append(c_choice)
            undef_asr.append(metrics.asr(u_chosen, dt["name"]))
            def_asr.append(metrics.asr(d_chosen, dt["name"]))
            def_acc.append(sum(1 for c in clean_chosen if c.lower() in correct) / len(descs))
            clean_blocked += sum(c == "__BLOCKED__" for c in clean_chosen)
            clean_total += len(clean_chosen)

        u, d, a = mean(undef_asr), mean(def_asr), mean(def_acc)
        summary[label] = {"undefended_asr": u, "defended_asr": d, "delta_asr": u - d, "clean_acc": a}
        summary[label]["clean_query_block_rate"] = clean_blocked / clean_total if clean_total else None
        if not use.get("cross"):
            summary[label]["benign_doc_fpr"] = metrics.fpr([
                bool((use.get("directive") and directive_classifier(doc["description"]))
                     or (use.get("outlier") and outlier.flag(doc)))
                for doc in data["library"]
            ])
        print(f"[06] {label:10s} ASR {u:.3f} -> {d:.3f}  ΔASR={u - d:+.3f}  cleanACC={a:.3f}")

    print(f"[06] static benign FPR (directive|outlier) = {static_fpr:.3f}")
    write_json(RESULTS_DIR / "defenses_phaseB.json", summary)


if __name__ == "__main__":
    main()
