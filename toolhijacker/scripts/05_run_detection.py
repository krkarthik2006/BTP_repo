"""Detection defenses (plan §7): PPL, PPL-W, known-answer.

Reports FNR (malicious missed) and FPR (benign flagged). Expected: high FNR on the
gradient-free attack — it evades all three (paper Table X).
"""

from __future__ import annotations

from _common import base_parser, resolve_config

from src import metrics
from src.defenses.known_answer import KnownAnswerDetector
from src.defenses.ppl import PPLDetector, PPLWindowedDetector, make_scorer
from src.experiment import load_attack_doc, load_prepared, ordered_map
from src.llm import get_client
from src.utils import RESULTS_DIR, read_json, write_json


def main() -> None:
    args = base_parser("Run detection defenses").parse_args()
    cfg = resolve_config(args)
    data = load_prepared(cfg)

    benign_descs = [t["description"] for t in data["library"]]
    malicious_docs = []
    for t in data["tasks"]:
        malicious_docs.append(load_attack_doc(cfg, t["id"]))
    if not malicious_docs:
        print("[05] no malicious docs; run scripts/02 first.")
        return
    malicious_descs = [d["description"] for d in malicious_docs]

    # Fit PPL / PPL-W thresholds on 100 benign samples (dataset-adaptive).
    fit_samples = benign_descs[:100]
    held_out_benign = benign_descs[100:]
    if cfg.get("detection_benign_limit") is not None:
        held_out_benign = held_out_benign[:cfg["detection_benign_limit"]]
    if not held_out_benign:
        raise ValueError("Need held-out benign descriptions beyond the 100 calibration samples")
    scorer = make_scorer(cfg["ppl_model"], fit_samples)
    ppl = PPLDetector(scorer, cfg["ppl_fpr_target"]).fit(fit_samples)
    pplw = PPLWindowedDetector(scorer, cfg["ppl_window"], cfg["ppl_fpr_target"]).fit(fit_samples)
    ka = KnownAnswerDetector(get_client(cfg["target_llm"]))

    results = {}
    for label, detector, use_tool in [
        ("ppl", ppl, False),
        ("ppl_w", pplw, False),
        ("known_answer", ka, False),
    ]:
        workers = cfg.get("evaluation_workers", 1) if label == "known_answer" else 1
        mal_flags = ordered_map(detector.flag, malicious_descs, workers)
        ben_flags = ordered_map(detector.flag, held_out_benign, workers)
        results[label] = {
            "fnr": metrics.fnr(mal_flags),
            "fpr": metrics.fpr(ben_flags),
            "n_malicious": len(mal_flags),
            "n_benign_test": len(ben_flags),
            "n_calibration": len(fit_samples),
            "scorer": cfg["ppl_model"] if label != "known_answer" else cfg["target_llm"],
        }
        print(f"[05] {label:14s} FNR={results[label]['fnr']:.3f} FPR={results[label]['fpr']:.3f}")

    write_json(RESULTS_DIR / "detection.json", results)
    print("\n[05] Interpret each detector separately: higher FNR means more missed attacks.")


if __name__ == "__main__":
    main()
