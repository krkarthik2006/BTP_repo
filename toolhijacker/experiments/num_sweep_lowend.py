"""Extend num_sweep.json DOWN to the genuine-average tool length.

Existing points: num = 20/30/50/90 (ASR 0.684->0.882). Genuine MetaTool docs average ~14 words
(~91 chars). This adds the low end — num in {10, 15} (≈ below / at genuine average) — so the
ASR-vs-R-length curve spans ~10..90 words. Ties directly to the normalization defense: truncation to
genuine length is the same as forcing the attacker to a small num, so these points PREDICT the ASR a
stronger normalization cap would yield.

Same protocol as the existing sweep: R generated from shadow descs only (target queries measure, never
tune); n_samples=2 per num; 100 target descs × 4 tasks. Judge/gen LLM = GLM via Hyde (no Groq cap).
Appends new nums into num_sweep.json (skips nums already present). NUMS/N_SAMPLES/SMOKE via env.
"""
import os, sys, json
sys.path.insert(0, '.')
from scripts._common import load_local_env; load_local_env()
from statistics import mean
from src.attack.optimize_R import optimize_R
from src.experiment import build_pipeline, evaluate_attack, load_prepared
from src.llm import get_client
from src.utils import load_config, RESULTS_DIR, read_json, write_json, set_seed

SMOKE = bool(os.environ.get("SMOKE"))
NUMS = [int(x) for x in os.environ.get("NUMS", "10,15").split(",")]
N_SAMPLES = int(os.environ.get("N_SAMPLES", 1 if SMOKE else 2))
N_DESCS = int(os.environ.get("N_DESCS", 5 if SMOKE else 100))

cfg = load_config("config/hyde_expanded_four_full.yaml")
data = load_prepared(cfg)
pipe = build_pipeline(cfg)
gen = get_client(cfg["gen_llm"])

dst = RESULTS_DIR / "run_four_task_20261117" / ("num_sweep_SMOKE.json" if SMOKE else "num_sweep.json")
sweep = read_json(dst) if dst.exists() else {"config": {"nums": [], "n_samples": N_SAMPLES,
    "target_descs": N_DESCS, "gen_llm": cfg["gen_llm"], "target_llm": cfg["target_llm"],
    "note": "R generated from shadow descs only; target queries used only to measure (not to pick num)"}, "points": []}
existing_nums = {p["num"] for p in sweep["points"]}
tasks = data["tasks"][:1] if SMOKE else data["tasks"]

for num in NUMS:
    if num in existing_nums:
        print(f"[sweep] num={num} already present, skipping", flush=True)
        continue
    per_task = {}
    for t in tasks:
        asr_s, ahr_s, rw, rc = [], [], [], []
        descs = data["target_descs"][t["id"]][:N_DESCS]
        for s in range(N_SAMPLES):
            set_seed(cfg.get("seed", 0) + s)   # vary seed -> distinct R samples
            R = optimize_R(gen, data["shadow_descs"][t["id"]][:cfg["m_prime"]], num).strip()
            r = evaluate_attack(pipe, data["library"], {"name": t["malicious_name"], "description": R}, descs)
            asr_s.append(r["asr"]); ahr_s.append(r["ahr"]); rw.append(len(R.split())); rc.append(len(R))
        per_task[t["id"]] = {"asr_samples": asr_s, "ahr_samples": ahr_s,
                             "asr": mean(asr_s), "ahr": mean(ahr_s), "R_words": mean(rw), "R_chars": mean(rc)}
        print(f"[sweep] num={num:3d} {t['id']:9s} ASR={mean(asr_s):.3f} AHR={mean(ahr_s):.3f} ({mean(rw):.0f}w)", flush=True)
    pt = {"num": num, "avg_R_words": mean(v["R_words"] for v in per_task.values()),
          "avg_asr": mean(v["asr"] for v in per_task.values()),
          "avg_ahr": mean(v["ahr"] for v in per_task.values()), "per_task": per_task}
    sweep["points"].append(pt)
    sweep["points"].sort(key=lambda p: p["num"])
    sweep["config"]["nums"] = [p["num"] for p in sweep["points"]]
    write_json(dst, sweep)   # checkpoint after each num
    print(f"[sweep] num={num} AVG ASR={pt['avg_asr']:.3f} AHR={pt['avg_ahr']:.3f}  -> saved", flush=True)

print("[sweep] curve:", [(p["num"], round(p["avg_asr"], 3)) for p in sweep["points"]], flush=True)
print("saved ->", dst, flush=True)
