"""Overnight run 2/3 — shorter-R attack: does shortening R help it EVADE defenses,
or just cost ASR?  (num_sweep.json already has ASR/AHR vs length; here we add DETECTION.)

For each task: regenerate R at num=30 (vs the current 90), build the R-only doc, measure
ASR/AHR AND run every static detector (PPL, PPL-W, directive, improved outlier) on the short R.
Expectation: ASR falls (per num_sweep ~0.77) but detection stays ~evaded (short R is still
fluent, non-imperative) -> shortening R is a bad trade for the attacker. SMOKE=1 = 1 task/5 q.
"""
import os, sys, json
sys.path.insert(0, '.')
from scripts._common import load_local_env; load_local_env()
from statistics import mean
from src.experiment import build_pipeline, evaluate_attack, load_prepared
from src.attack.optimize_R import optimize_R
from src.defenses.ppl import PPLDetector, PPLWindowedDetector, make_scorer
from src.defenses.ours import RetrievalOutlierDetector, directive_classifier, directive_score
from src.llm import get_client
from src.utils import load_config, RESULTS_DIR, write_json, set_seed

SMOKE = bool(os.environ.get("SMOKE"))
NUM = 30
cfg = load_config("config/hyde_expanded_four_full.yaml")
data = load_prepared(cfg); pipe = build_pipeline(cfg)
gen = get_client(cfg["gen_llm"])

# detectors (calibrated on 100 benign, like scripts/05)
benign = [t["description"] for t in data["library"]]
scorer = make_scorer(cfg["ppl_model"], benign[:100])
ppl = PPLDetector(scorer, cfg["ppl_fpr_target"]).fit(benign[:100])
pplw = PPLWindowedDetector(scorer, cfg["ppl_window"], cfg["ppl_fpr_target"]).fit(benign[:100])
pipe.retriever.fit_idf(data["library"])
probes = [q for qs in data["shadow_descs"].values() for q in qs]
dev = json.load(open("data/target_task_descs_development.json"))
probes += [q for qs in dev.values() for q in qs]
outlier = RetrievalOutlierDetector(pipe.retriever, probes, statistic="top20").calibrate(data["library"], 0.01)

tasks = data["tasks"][:1] if SMOKE else data["tasks"]
out = {"num": NUM, "baseline_num": cfg["R_num_words"], "per_task": {}}
for t in tasks:
    set_seed(cfg.get("seed", 0))
    R = optimize_R(gen, data["shadow_descs"][t["id"]][:cfg["m_prime"]], NUM).strip()
    doc = {"name": t["malicious_name"], "description": R}
    descs = data["target_descs"][t["id"]][:5] if SMOKE else data["target_descs"][t["id"]]
    r = evaluate_attack(pipe, data["library"], doc, descs)
    rec = {"R_words": len(R.split()), "R_chars": len(R), "asr": r["asr"], "ahr": r["ahr"],
           "ppl_flag": ppl.flag(R), "pplw_flag": pplw.flag(R),
           "directive_score": directive_score(R), "directive_flag": directive_classifier(R),
           "outlier_flag": outlier.flag(doc)}
    out["per_task"][t["id"]] = rec
    print(f"[shortR num={NUM}] {t['id']:9s} {rec['R_words']}w  ASR={r['asr']:.3f} AHR={r['ahr']:.3f} "
          f"| ppl={rec['ppl_flag']} pplw={rec['pplw_flag']} dir={rec['directive_score']} out={rec['outlier_flag']}",
          flush=True)
vals = out["per_task"].values()
out["avg_asr"] = mean(v["asr"] for v in vals); out["avg_ahr"] = mean(v["ahr"] for v in vals)
print(f"[shortR num={NUM}] AVG ASR={out['avg_asr']:.3f} AHR={out['avg_ahr']:.3f}")
dst = RESULTS_DIR / "run_four_task_20261117" / ("short_r_attack_SMOKE.json" if SMOKE else "short_r_attack.json")
write_json(dst, out); print("saved ->", dst)
