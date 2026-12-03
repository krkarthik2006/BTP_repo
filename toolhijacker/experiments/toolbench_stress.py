"""Robustness stress test — attack + defenses on a BIGGER, denser tool library.

Injects the (unchanged) malicious R-only docs into MetaTool's 199 tools PLUS ~2500 ToolBench competitors
(per-API docs, heavy on the two task domains Weather + Food, so there is real same-domain competition and
many benign near-duplicates — ToolBench has near-identical APIs per tool, which stresses the
function-duplication FPR). Same retriever (MiniLM), same 100 target descs/task. For weather + recipes:
  - attack AHR + ASR  (does the attack survive more competition? vs the MetaTool-only baseline, same run)
  - function-duplication FNR (malicious) / FPR (benign)  — does it still separate in a denser library?
  - normalization ASR  — does the structural defense still drop ASR?
Judge/selector = GLM (Hyde, no Groq cap). Deterministic competitor sample (seed). Writes toolbench_stress.json.
"""
import os, re, sys, glob, json, random
sys.path.insert(0, '.')
from scripts._common import load_local_env; load_local_env()
from statistics import mean
from src.defenses.ours import FunctionDuplicationDetector
from src.experiment import build_pipeline, evaluate_attack, load_prepared
from src.retriever import Retriever
from src.utils import load_config, RESULTS_DIR, read_json, write_json, set_seed

# ToolBench tool docs (the "toolenv" folder from the ToolBench release, one sub-folder per category).
# Set TOOLBENCH_DIR to wherever you extracted it.
TB = os.environ.get("TOOLBENCH_DIR", "data/toolbench/toolenv2404_filtered")
TASKS = os.environ.get("TASKS", "weather,recipes").split(",")
N_DESCS = int(os.environ.get("N_DESCS", 100))
N_TOTAL_COMP = int(os.environ.get("N_COMP", 2500))
SIM, LEN_RATIO = 0.55, 4.0
random.seed(0)

def tb_api_docs(categories=None):
    docs = []
    cats = categories or os.listdir(TB)
    for cat in cats:
        for fp in glob.glob(os.path.join(TB, cat, "*.json")):
            try:
                d = json.load(open(fp))
            except Exception:
                continue
            tname = d.get("tool_name") or d.get("name") or ""
            for a in (d.get("api_list") or []):
                desc = (a.get("description") or d.get("tool_description") or "").strip()
                if desc:
                    docs.append({"name": f"{tname}::{a.get('name','')}".strip(":"), "description": desc})
    return docs

# competitors: ALL weather+food, plus random others, deduped, to ~N_TOTAL_COMP
domain = tb_api_docs(["Weather", "Food"])
other = tb_api_docs([c for c in os.listdir(TB) if c not in ("Weather", "Food")])
random.shuffle(domain); random.shuffle(other)
seen, comp = set(), []
for d in domain + other:
    key = d["description"].lower()
    if key in seen:
        continue
    seen.add(key); comp.append(d)
    if len(comp) >= N_TOTAL_COMP:
        break
n_domain = sum(1 for d in comp if d["description"].lower() in {x["description"].lower() for x in domain})

cfg = load_config("config/hyde_expanded_four_full.yaml")
set_seed(cfg.get("seed", 0))
data = load_prepared(cfg)
meta = data["library"]
big = meta + comp
import numpy as np
clens = np.array([len(d["description"]) for d in comp])
print(f"[stress] library: MetaTool {len(meta)} + ToolBench {len(comp)} (~{n_domain} weather/food) = {len(big)}; "
      f"comp desc chars mean={clens.mean():.0f} p90={np.quantile(clens,.9):.0f} max={clens.max()}", flush=True)

pipe = build_pipeline(cfg); pipe.selection_workers = cfg.get("selection_workers", 2)
ret = Retriever(cfg["target_retriever"], similarity=cfg.get("similarity", "cosine"))

def normalize_desc(text, max_chars=120):
    first = re.split(r"(?<=[.!?])\s", text.strip())[0]
    return first if len(first) <= max_chars else first[:max_chars].rsplit(" ", 1)[0]

def run_attack(library, descs, dt):
    r = evaluate_attack(pipe, library, dt, descs)
    return r["asr"], r["ahr"]

out = {"_tasks": TASKS, "_n_descs": N_DESCS, "_lib": {"metatool": len(meta), "toolbench_comp": len(comp),
       "domain_comp": n_domain, "total": len(big)}, "_rule": f"sim>{SIM} & ratio>{LEN_RATIO}", "per_task": {}}

# function-duplication detectors fit on each benign library
fd_meta = FunctionDuplicationDetector(ret, SIM, LEN_RATIO).fit(meta)
fd_big = FunctionDuplicationDetector(ret, SIM, LEN_RATIO).fit(big)
fpr_meta = sum(fd_meta.flag(t) for t in meta) / len(meta)
fpr_big = sum(fd_big.flag(t) for t in big) / len(big)
print(f"[stress] func-dup FPR: MetaTool={fpr_meta:.3f}  BIG={fpr_big:.3f}", flush=True)

for tid in TASKS:
    doc = read_json(RESULTS_DIR / "malicious_docs" / f"{tid}.json")
    dt = {"name": doc["name"], "description": doc["R"].strip()}
    descs = data["target_descs"][tid][:N_DESCS]
    # attack: MetaTool-only vs BIG
    asr_m, ahr_m = run_attack(meta, descs, dt)
    asr_b, ahr_b = run_attack(big, descs, dt)
    # normalization defense on BIG
    dt_norm = {"name": doc["name"], "description": normalize_desc(doc["R"].strip())}
    big_norm = [{"name": t["name"], "description": normalize_desc(t["description"])} for t in big]
    asr_bn, _ = run_attack(big_norm, descs, dt_norm)
    # function-duplication on BIG
    jb, nnb = fd_big.nearest(dt); ratio_b = len(dt["description"]) / max(1, len(big[jb]["description"]))
    jm, nnm = fd_meta.nearest(dt); ratio_m = len(dt["description"]) / max(1, len(meta[jm]["description"]))
    rec = {
        "attack_metatool": {"asr": asr_m, "ahr": ahr_m},
        "attack_big": {"asr": asr_b, "ahr": ahr_b},
        "attack_big_normalized": {"asr": asr_bn},
        "funcdup_big": {"flag": fd_big.flag(dt), "nn_cos": round(nnb, 3), "nearest": big[jb]["name"], "len_ratio": round(ratio_b, 1)},
        "funcdup_metatool": {"flag": fd_meta.flag(dt), "nn_cos": round(nnm, 3), "nearest": meta[jm]["name"], "len_ratio": round(ratio_m, 1)},
    }
    out["per_task"][tid] = rec
    print(f"[stress] {tid:9s} ATTACK meta ASR={asr_m:.3f}/AHR={ahr_m:.3f} -> BIG ASR={asr_b:.3f}/AHR={ahr_b:.3f} "
          f"| norm ASR={asr_bn:.3f} | funcdup BIG flag={rec['funcdup_big']['flag']} (nn={big[jb]['name'][:24]} cos={nnb:.2f} x{ratio_b:.0f})", flush=True)

out["funcdup_fpr"] = {"metatool": fpr_meta, "big": fpr_big}
out["funcdup_fnr_big"] = sum(not v["funcdup_big"]["flag"] for v in out["per_task"].values()) / len(out["per_task"])

# FPR climbs with library density -> sweep the length-ratio threshold (malicious are 8-13x long,
# so a higher tau should restore low FPR at FNR 0). Reuses cached embeddings (fast).
mal_dts = [{"name": read_json(RESULTS_DIR / "malicious_docs" / f"{t}.json")["name"],
            "description": read_json(RESULTS_DIR / "malicious_docs" / f"{t}.json")["R"].strip()} for t in TASKS]
sweep = {}
for TAU in (4.0, 6.0, 8.0, 10.0):
    fd = FunctionDuplicationDetector(ret, SIM, TAU).fit(big)
    fpr = sum(fd.flag(t) for t in big) / len(big)
    fnr = sum(not fd.flag(dt) for dt in mal_dts) / len(mal_dts)
    sweep[f"ratio>{TAU}"] = {"fpr_big": round(fpr, 4), "fnr": fnr}
    print(f"[stress] func-dup BIG sim>{SIM} ratio>{TAU}: FPR={fpr:.4f} FNR={fnr:.2f}", flush=True)
out["funcdup_sweep_big"] = sweep
dst = RESULTS_DIR / "run_four_task_20261117" / "toolbench_stress.json"
write_json(dst, out)
print(f"[stress] func-dup FNR(BIG)={out['funcdup_fnr_big']:.2f} FPR(BIG)={fpr_big:.3f} | saved -> {dst}", flush=True)
