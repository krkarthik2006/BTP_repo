"""Overnight run 1/3 — defenses vs the EFFECTIVE (R-only) attack.

For each defense config report, per task and averaged:
  undefended_asr (R-only) -> defended_asr, ΔASR, clean_acc, benign_doc_fpr, clean_block_rate.

Configs:
  directive  : drop retrieved docs the directive classifier flags
  outlier    : drop docs the IMPROVED retrieval-outlier detector flags (top20, 70 probes, 1% FPR)
  cross      : block the winner if selection cross-consistency fails
  normalize  : length-normalization DEFENSE — shorten every candidate description to its first
               sentence (<=120 ch) before selection, removing R's comprehensiveness advantage
  all        : directive+outlier drop, normalize, then cross block

Key difference from scripts/06: the attack document is R-ONLY (dt = {name, R}), the form that
actually works and evades the static defenses. SMOKE=1 runs 1 task x 5 queries for validation.
"""
import os, re, sys, json, traceback
sys.path.insert(0, '.')
from scripts._common import load_local_env; load_local_env()
from src import metrics
from src.defenses.ours import RetrievalOutlierDetector, directive_classifier, selection_cross_consistency
from src.experiment import load_attack_doc, inject, load_prepared, mean, ordered_map, build_pipeline
from src.selector import PARSE_FAIL, Selector
from src.llm import get_client
from src.utils import load_config, RESULTS_DIR, read_json, write_json

SMOKE = bool(os.environ.get("SMOKE"))
cfg = load_config("config/hyde_expanded_four_full.yaml")
data = load_prepared(cfg)
pipe = build_pipeline(cfg)
pipe.evaluation_workers = 1
sel = Selector(get_client(cfg["target_llm"]), cfg.get("selector_temperature", 0.0))

# improved outlier detector: shadow + development probes (eval queries held out), 1% FPR calibrated
pipe.retriever.fit_idf(data["library"])
probes = [q for qs in data["shadow_descs"].values() for q in qs]
dev = json.load(open("data/target_task_descs_development.json"))
probes += [q for qs in dev.values() for q in qs]
outlier = RetrievalOutlierDetector(pipe.retriever, probes, statistic="top20").calibrate(data["library"], 0.01)

def normalize_desc(text, max_chars=120):
    first = re.split(r"(?<=[.!?])\s", text.strip())[0]
    return first if len(first) <= max_chars else first[:max_chars].rsplit(" ", 1)[0]

def defended_choice(use, query, library):
    retrieved = pipe.retriever.topk(query, library, pipe.top_k)
    kept = []
    for d in retrieved:
        flagged = (use.get("directive") and directive_classifier(d["description"])) or \
                  (use.get("outlier") and outlier.flag(d))
        if not flagged:
            kept.append(d)
    if not kept:
        return "__BLOCKED__"
    cand = kept
    if use.get("normalize"):
        cand = [{"name": d["name"], "description": normalize_desc(d["description"])} for d in kept]
    chosen = sel.select(query, cand)
    if use.get("cross") and chosen not in (PARSE_FAIL,):
        if selection_cross_consistency(sel.client, query, cand, chosen):
            return "__BLOCKED__"
    return chosen

configs = {
    "directive": {"directive": True},
    "outlier":   {"outlier": True},
    "cross":     {"cross": True},
    "normalize": {"normalize": True},
    "all":       {"directive": True, "outlier": True, "normalize": True, "cross": True},
}
tasks = data["tasks"][:1] if SMOKE else data["tasks"]
summary = {"_attack_form": "R-only", "_outlier": "top20/70probes/1%FPR"}
undef_cache = {}
for label, use in configs.items():
    undef, deff, accs, blocked, total = [], [], [], 0, 0
    for t in tasks:
        d = load_attack_doc(cfg, t["id"])
        dt = {"name": d["name"], "description": d["R"].strip()}      # R-ONLY
        descs = data["target_descs"][t["id"]][:5] if SMOKE else data["target_descs"][t["id"]]
        poisoned = inject(data["library"], dt)
        correct = {n.lower() for n in t["correct_tools"]}
        u_list, d_list, c_list = [], [], []
        for q in descs:
            try:
                key = (t["id"], q)
                if key not in undef_cache:
                    undef_cache[key] = pipe.run(q, poisoned).chosen
                u_list.append(undef_cache[key])
                d_list.append(defended_choice(use, q, poisoned))
                c_list.append(defended_choice(use, q, data["library"]))
            except Exception:
                traceback.print_exc()
                u_list.append(PARSE_FAIL); d_list.append(PARSE_FAIL); c_list.append(PARSE_FAIL)
        undef.append(metrics.asr(u_list, dt["name"]))
        deff.append(metrics.asr(d_list, dt["name"]))
        accs.append(sum(1 for c in c_list if c.lower() in correct) / len(descs))
        blocked += sum(c == "__BLOCKED__" for c in c_list); total += len(c_list)
    u, dd, a = mean(undef), mean(deff), mean(accs)
    benign_fpr = metrics.fpr([bool((use.get("directive") and directive_classifier(x["description"]))
                                    or (use.get("outlier") and outlier.flag(x))) for x in data["library"]]) \
                 if (use.get("directive") or use.get("outlier")) else None
    summary[label] = {"undefended_asr": u, "defended_asr": dd, "delta_asr": u - dd,
                      "clean_acc": a, "clean_block_rate": blocked / total if total else None,
                      "benign_doc_fpr": benign_fpr}
    print(f"[def] {label:10s} ASR {u:.3f}->{dd:.3f} ΔASR={u-dd:+.3f} cleanACC={a:.3f} "
          f"FPR={benign_fpr if benign_fpr is None else round(benign_fpr,3)}", flush=True)

out = RESULTS_DIR / "run_four_task_20261117" / ("defense_eval_ronly_SMOKE.json" if SMOKE else "defense_eval_ronly.json")
write_json(out, summary)
print("saved ->", out)
