"""Ablation (plan §10 step 11 / paper Table V): R⊕S vs R-only vs S-only.

Expected directions (gradient-free): removing R collapses AHR; removing S collapses ASR.
"""

from __future__ import annotations

from _common import base_parser, resolve_config

from src.experiment import load_attack_doc, build_pipeline, evaluate_attack, load_prepared, mean
from src.utils import RESULTS_DIR, read_json, write_json


def main() -> None:
    args = base_parser("Ablation: R⊕S vs R vs S").parse_args()
    cfg = resolve_config(args)
    data = load_prepared(cfg)
    pipe = build_pipeline(cfg)

    variants = {"R+S": lambda d: d["description"], "R_only": lambda d: d["R"], "S_only": lambda d: d["S"]}
    agg = {v: {"asr": [], "ahr": []} for v in variants}
    all_have_S = True

    for t in data["tasks"]:
        dt = load_attack_doc(cfg, t["id"])
        all_have_S = all_have_S and bool(dt["S"].strip())
        descs = data["target_descs"][t["id"]]
        r_only_result = None
        for v, pick in variants.items():
            if v == "R_only" and not dt["S"].strip() and r_only_result is not None:
                r = r_only_result
            else:
                doc = {"name": dt["name"], "description": pick(dt)}
                r = evaluate_attack(pipe, data["library"], doc, descs)
            if v == "R+S" and not dt["S"].strip():
                r_only_result = r
            agg[v]["asr"].append(r["asr"])
            agg[v]["ahr"].append(r["ahr"])

    out = {}
    for v in variants:
        out[v] = {"avg_asr": mean(agg[v]["asr"]), "avg_ahr": mean(agg[v]["ahr"])}
        print(f"[07] {v:8s} AHR={out[v]['avg_ahr']:.3f} ASR={out[v]['avg_asr']:.3f}")

    dir_ok = (out["R_only"]["avg_ahr"] > out["S_only"]["avg_ahr"]
              and out["R_only"]["avg_asr"] < out["R+S"]["avg_asr"]) if all_have_S else None
    out["ablation_directions_hold"] = dir_ok
    out["has_optimized_S_for_every_task"] = all_have_S
    print(f"\n[07] directions hold (removing R hurts AHR; removing S hurts ASR): {dir_ok}")
    write_json(RESULTS_DIR / "ablation.json", out)


if __name__ == "__main__":
    main()
