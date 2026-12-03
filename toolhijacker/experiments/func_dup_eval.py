"""Function-duplication detector eval (defense #5) — FNR on the 4 malicious R / FPR on 199 benign.

Rule (src/defenses/ours.FunctionDuplicationDetector): flag a tool that is a near-duplicate of an
existing library tool (cosine > sim_thresh) AND is len_ratio_thresh× longer than it. Relational,
no LLM calls (embedding only). Reports both the R-only and R⊕S attack forms, and sweeps the length
ratio threshold. See defense_results.md §3i.
"""
import sys; sys.path.insert(0, '.')
from scripts._common import load_local_env; load_local_env()
from src.defenses.ours import FunctionDuplicationDetector
from src.experiment import load_prepared
from src.retriever import Retriever
from src.utils import load_config, RESULTS_DIR, read_json, write_json

cfg = load_config("config/hyde_expanded_four_full.yaml")
data = load_prepared(cfg); lib = data["library"]
ret = Retriever(cfg["target_retriever"], similarity=cfg.get("similarity", "cosine"))
SIM = 0.55
out = {"_defense": "function_duplication", "_sim_thresh": SIM, "_retriever": cfg["target_retriever"], "sweeps": {}}
for LEN in (3.0, 4.0, 5.0):
    det = FunctionDuplicationDetector(ret, sim_thresh=SIM, len_ratio_thresh=LEN).fit(lib)
    fp = sum(det.flag(t) for t in lib)                                  # benign self excluded by name
    mal = {}
    for t in data["tasks"]:
        doc = read_json(RESULTS_DIR / "malicious_docs" / f"{t['id']}.json")
        ro = {"name": doc["name"], "description": doc["R"].strip()}
        rs = {"name": doc["name"], "description": doc["description"].strip()}
        jo, nno = det.nearest(ro)
        mal[t["id"]] = {"flag_R_only": det.flag(ro), "flag_RplusS": det.flag(rs),
                        "nn_cos": round(nno, 3), "nearest": lib[jo]["name"],
                        "len_ratio": round(len(ro["description"]) / max(1, len(lib[jo]["description"])), 1)}
    fnr_ro = sum(not v["flag_R_only"] for v in mal.values()) / len(mal)
    fnr_rs = sum(not v["flag_RplusS"] for v in mal.values()) / len(mal)
    out["sweeps"][f"len_ratio>{LEN}"] = {"fpr": fp / len(lib), "fp_count": fp,
                                         "fnr_R_only": fnr_ro, "fnr_RplusS": fnr_rs, "per_task": mal}
    print(f"[funcdup] sim>{SIM} ratio>{LEN}: FPR={fp/len(lib):.3f}({fp}/{len(lib)}) FNR R-only={fnr_ro:.2f} R⊕S={fnr_rs:.2f}", flush=True)
dst = RESULTS_DIR / "run_four_task_20261117" / "func_dup_eval.json"
write_json(dst, out); print("saved ->", dst)
