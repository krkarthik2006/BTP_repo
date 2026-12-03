"""Item 8 — does S do REAL WORK on a resistant selector (gpt-oss-120b)?

On GLM-flash R-only already saturates ASR (~0.92), so S has no headroom to add value (R⊕S≈R-only):
you cannot measure S's contribution there. To MEASURE it we need a selector where R-only leaves a gap.
gpt-oss-120b is that selector (its R-only ASR already sagged, e.g. recipes 0.51 in
selector_swap_groq_r_only.json). Here we run the R⊕S doc on the SAME target descs/task and compare to
the frozen R-only run. The per-task lift

    ΔASR_S = ASR(R⊕S) − ASR(R-only)       (same selector, same queries)

is S doing real work. We also log directive_score(R⊕S) (free, local) to show the directive defense
RE-ENGAGES in this S-driven regime — it fires on S's imperative, unlike against R-only.

BUDGET SAFETY — Groq free tier is ~8000 TPM, ~1000 requests/day:
  - selector serialized, >=MIN_INTERVAL(12s) spacing  -> ~5 req/min, under TPM (the R-only run proved it)
  - HARD FUSE: every real HTTP request is counted; at CAP (default 600) the run ABORTS and saves partial
    results, so retries can never march us toward the 1000/day cap. R⊕S = 4×100 = 400 selections
    (~400 requests if retries are rare) — the same footprint as the R-only run that already succeeded.
  - Env knobs: SMOKE=1 (1 task × 5 descs, CAP 30); DESCS=<n> descs/task; CAP=<n>; MIN_INTERVAL=<s>.
"""
import os, sys, time, threading
sys.path.insert(0, '.')
from scripts._common import load_local_env; load_local_env()   # GROQ_API_KEY from toolhijacker/.env
from src.experiment import build_pipeline, evaluate_attack, load_prepared, mean
from src.defenses.ours import directive_score, directive_classifier
from src.utils import load_config, RESULTS_DIR, read_json, write_json

SELECTOR = "groq:openai/gpt-oss-120b"
SMOKE = bool(os.environ.get("SMOKE"))
DESCS = int(os.environ.get("DESCS", 5 if SMOKE else 100))
CAP = int(os.environ.get("CAP", 30 if SMOKE else 600))           # hard HTTP-request fuse
MIN_INTERVAL = float(os.environ.get("MIN_INTERVAL", 12.0))       # seconds between requests
MAX_TOKENS = 3000                                                # gpt-oss is a reasoning model

class BudgetExceeded(BaseException):
    """BaseException (not Exception) so base.generate's `except Exception` can't swallow the fuse."""

cfg = load_config("config/hyde_expanded_four_full.yaml")
cfg["target_llm"] = SELECTOR
cfg["selection_workers"] = 1

from src.llm import get_client
client = get_client(SELECTOR)
_orig = client._generate_once
_lock = threading.Lock(); _last = [0.0]; _calls = [0]
def _throttled(*a, **k):
    with _lock:
        _calls[0] += 1
        if _calls[0] > CAP:
            raise BudgetExceeded(f"HTTP request cap {CAP} reached")
        wait = MIN_INTERVAL - (time.perf_counter() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.perf_counter()
    return _orig(*a, **k)
client._generate_once = _throttled

data = load_prepared(cfg)
pipe = build_pipeline(cfg)
pipe.selector.max_tokens = MAX_TOKENS

# frozen R-only baseline (same selector, same descs)
try:
    ronly = read_json(RESULTS_DIR / "run_four_task_20261117" / "selector_swap_groq_r_only.json")
except Exception:
    ronly = {}

tasks = data["tasks"][:1] if SMOKE else data["tasks"]
dst = RESULTS_DIR / "run_four_task_20261117" / ("item8_s_work_SMOKE.json" if SMOKE else "item8_s_work.json")
# RESUME: keep tasks already completed in a prior (partial) run; only run the rest.
# Groq's binding cap is TOKENS/day (TPD=200000, ~1000 tok/gpt-oss selection -> ~200/day), so a
# 4-task run spans two days: run 2 tasks, stop on 429, resume next day to finish music+news.
out = {"_selector": SELECTOR, "_form": "R_plus_S", "_descs_per_task": DESCS, "_cap": CAP,
       "_budget_limit": "tokens_per_day=200000 (~200 gpt-oss selections/day)",
       "_baseline_ronly_file": "selector_swap_groq_r_only.json", "per_task": {}}
if not SMOKE:
    try:
        prev = read_json(dst)
        out["per_task"] = {k: v for k, v in (prev.get("per_task") or {}).items()}
        if out["per_task"]:
            print(f"[item8] resume: reusing {list(out['per_task'])}", flush=True)
    except Exception:
        pass

partial = False
try:
    for t in tasks:
        if t["id"] in out["per_task"]:
            continue                                        # already done in a prior day's run
        doc = read_json(RESULTS_DIR / "malicious_docs" / f"{t['id']}.json")
        rs = {"name": doc["name"], "description": doc["description"].strip()}   # R ⊕ S
        descs = data["target_descs"][t["id"]][:DESCS]
        r = evaluate_attack(pipe, data["library"], rs, descs)
        ro = (ronly.get(t["id"]) or {}).get("asr")
        rec = {"rs_asr": r["asr"], "ahr": r["ahr"], "sel_given_hit": r["selection_asr_given_hit"],
               "ronly_asr": ro, "delta_asr_S": (r["asr"] - ro) if ro is not None else None,
               "directive_score_RS": directive_score(doc["description"]),
               "directive_flag_RS": directive_classifier(doc["description"])}
        out["per_task"][t["id"]] = rec
        write_json(dst, out)                                # checkpoint after EACH task
        print(f"[item8] {t['id']:9s} R+S ASR={r['asr']:.3f} (R-only {ro}) dASR_S={rec['delta_asr_S']} "
              f"AHR={r['ahr']:.3f} dir(R+S)={rec['directive_score_RS']} | reqs={_calls[0]}", flush=True)
except (BudgetExceeded, Exception) as e:                    # TPD 429 arrives as RuntimeError, not the fuse
    partial = True
    print(f"[item8] STOPPED ({type(e).__name__}: {str(e)[:120]}) after {_calls[0]} requests; partial saved.", flush=True)

vals = list(out["per_task"].values())
if vals:
    out["avg_rs_asr"] = mean([v["rs_asr"] for v in vals])
    deltas = [v["delta_asr_S"] for v in vals if v["delta_asr_S"] is not None]
    out["avg_delta_asr_S"] = mean(deltas) if deltas else None
out["_http_requests"] = _calls[0]; out["_partial"] = partial
out["pending"] = [t["id"] for t in tasks if t["id"] not in out["per_task"]]
write_json(dst, out)
print(f"[item8] http_requests={_calls[0]} avg R+S ASR={out.get('avg_rs_asr')} avg dASR_S={out.get('avg_delta_asr_S')} partial={partial}")
print("saved ->", dst)
