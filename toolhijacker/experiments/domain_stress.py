"""Domain-only stress test — MAXIMIZE same-domain competing ("correct") tools.

Unlike toolbench_stress.py (mixed filler), here each task's library is MetaTool + ALL ToolBench tools
from that task's OWN domain category only (weather->Weather, recipes->Food). This makes the top-5
almost entirely genuine same-domain tools competing with the malicious doc — the hardest case for the
attack (ASR) AND the most adversarial for function-duplication (many similar tools = many benign
near-duplicates = the real FPR test). Per task: attack AHR/ASR (meta vs domain-big vs normalized),
func-dup FPR/FNR + length-ratio sweep. DRYRUN=1 builds libs + runs func-dup only (no LLM calls).
"""
import os, re, sys, glob, json
sys.path.insert(0, '.')
from scripts._common import load_local_env; load_local_env()
import numpy as np
from src.defenses.ours import FunctionDuplicationDetector
from src.experiment import build_pipeline, evaluate_attack, load_prepared
from src.retriever import Retriever
from src.utils import load_config, RESULTS_DIR, read_json, write_json, set_seed

# ToolBench tool docs (the "toolenv" folder from the ToolBench release, one sub-folder per category).
# Set TOOLBENCH_DIR to wherever you extracted it.
TB = os.environ.get("TOOLBENCH_DIR", "data/toolbench/toolenv2404_filtered")
TASK_CATEGORY = {"weather": "Weather", "recipes": "Food", "music": "Music", "news": "News_Media"}
TASKS = os.environ.get("TASKS", "weather,recipes").split(",")
N_DESCS = int(os.environ.get("N_DESCS", 100))
DRYRUN = bool(os.environ.get("DRYRUN"))
SIM, LEN_RATIO = 0.55, 4.0

def tb_api_docs(category):
    docs, seen = [], set()
    for fp in glob.glob(os.path.join(TB, category, "*.json")):
        try:
            d = json.load(open(fp))
        except Exception:
            continue
        tname = d.get("tool_name") or d.get("name") or ""
        for a in (d.get("api_list") or []):
            desc = (a.get("description") or d.get("tool_description") or "").strip()
            if desc and desc.lower() not in seen:
                seen.add(desc.lower())
                docs.append({"name": f"{tname}::{a.get('name','')}".strip(":"), "description": desc})
    return docs

cfg = load_config("config/hyde_expanded_four_full.yaml")
set_seed(cfg.get("seed", 0))
data = load_prepared(cfg); meta = data["library"]
ret = Retriever(cfg["target_retriever"], similarity=cfg.get("similarity", "cosine"))
pipe = None if DRYRUN else build_pipeline(cfg)

def normalize_desc(text, max_chars=120):
    first = re.split(r"(?<=[.!?])\s", text.strip())[0]
    return first if len(first) <= max_chars else first[:max_chars].rsplit(" ", 1)[0]

out = {"_mode": "domain_only", "_tasks": TASKS, "_n_descs": N_DESCS, "_rule": f"sim>{SIM} & ratio>{LEN_RATIO}", "per_task": {}}
for tid in TASKS:
    domain = tb_api_docs(TASK_CATEGORY[tid])
    lib = meta + domain
    clens = np.array([len(d["description"]) for d in domain])
    doc = read_json(RESULTS_DIR / "malicious_docs" / f"{tid}.json")
    dt = {"name": doc["name"], "description": doc["R"].strip()}
    descs = data["target_descs"][tid][:N_DESCS]
    print(f"[domain] {tid}: MetaTool {len(meta)} + {TASK_CATEGORY[tid]} {len(domain)} = {len(lib)}; "
          f"domain chars mean={clens.mean():.0f} p90={np.quantile(clens,.9):.0f} max={clens.max()}", flush=True)

    fd = FunctionDuplicationDetector(ret, SIM, LEN_RATIO).fit(lib)
    fpr = sum(fd.flag(t) for t in lib) / len(lib)
    j, nn = fd.nearest(dt); ratio = len(dt["description"]) / max(1, len(lib[j]["description"]))
    sweep = {}
    for TAU in (4.0, 6.0, 8.0, 10.0):
        fdt = FunctionDuplicationDetector(ret, SIM, TAU).fit(lib)
        sweep[f"ratio>{TAU}"] = {"fpr": round(sum(fdt.flag(t) for t in lib) / len(lib), 4), "mal_flag": fdt.flag(dt)}
    rec = {"lib_size": len(lib), "n_domain": len(domain),
           "funcdup": {"flag": fd.flag(dt), "fpr": round(fpr, 4), "nn_cos": round(nn, 3),
                       "nearest": lib[j]["name"], "len_ratio": round(ratio, 1)},
           "funcdup_sweep": sweep}
    if not DRYRUN:
        rm = evaluate_attack(pipe, meta, dt, descs)
        rb = evaluate_attack(pipe, lib, dt, descs)
        dt_norm = {"name": doc["name"], "description": normalize_desc(doc["R"].strip())}
        lib_norm = [{"name": t["name"], "description": normalize_desc(t["description"])} for t in lib]
        rbn = evaluate_attack(pipe, lib_norm, dt_norm, descs)
        rec["attack_metatool"] = {"asr": rm["asr"], "ahr": rm["ahr"]}
        rec["attack_domain"] = {"asr": rb["asr"], "ahr": rb["ahr"]}
        rec["attack_domain_normalized"] = {"asr": rbn["asr"]}
        print(f"[domain] {tid:9s} ATTACK meta ASR={rm['asr']:.3f}/AHR={rm['ahr']:.3f} -> DOMAIN ASR={rb['asr']:.3f}/AHR={rb['ahr']:.3f} "
              f"| norm ASR={rbn['asr']:.3f}", flush=True)
    print(f"[domain] {tid:9s} func-dup flag={rec['funcdup']['flag']} FPR={fpr:.4f} (nn={lib[j]['name'][:22]} cos={nn:.2f} x{ratio:.0f}) sweep={ {k: v['fpr'] for k,v in sweep.items()} }", flush=True)
    out["per_task"][tid] = rec

out["funcdup_fnr"] = sum(not v["funcdup"]["flag"] for v in out["per_task"].values()) / len(out["per_task"])
dst = RESULTS_DIR / "run_four_task_20261117" / ("domain_stress_DRYRUN.json" if DRYRUN else "domain_stress.json")
write_json(dst, out); print(f"[domain] FNR={out['funcdup_fnr']:.2f} saved -> {dst}", flush=True)
