"""Item 8a — RE-OPTIMIZE S against the resistant selector (gpt-oss-120b), recipes task.

Context (item 8, §3g): our S was optimized against GLM-flash and transfers WEAKLY to gpt-oss —
recipes R⊕S only 0.59 vs R-only 0.51 (lift +0.08). Hypothesis: S can do REAL work on a strong
selector if it is optimized AGAINST that selector. Here the shadow selector that S is scored on is
gpt-oss-120b (attacker LLM that writes S variants stays GLM = free text gen, no Groq cost). Then we
eval R⊕S_newS vs R-only on held-out target descs — expect a larger lift than the transferred S.

Recipes only (the one task with headroom). BUDGET: gpt-oss free tier = ~200 selections/day
(200k tokens/day; ~1000 tok/selection). S-opt calls the selector many times, so params are SHRUNK
(T_iter=2,B=2,W=2,m'=3) and a hard call-fuse stops before the cap. Eval uses a small held-out subset
so opt+eval fit one day. SMOKE=1 = trivial validation (~10 calls).
"""
import os, sys, time, threading
sys.path.insert(0, '.')
from scripts._common import load_local_env; load_local_env()
from src.attack.optimize_S import SelectionOptimizer, SConfig
from src.attack.shadow import build_shadow_retrieval_sets, mixed_shadow_library
from src.experiment import build_pipeline, evaluate_attack, load_prepared, mean
from src.prompts import INITIAL_S_TEMPLATE, P_ATTACK_RECONSTRUCTED
from src.retriever import Retriever
from src.llm import get_client
from src.utils import load_config, RESULTS_DIR, read_json, write_json, set_seed

TASK = "recipes"
GPT = "groq:openai/gpt-oss-120b"
SMOKE = bool(os.environ.get("SMOKE"))
MIN_INTERVAL = float(os.environ.get("MIN_INTERVAL", 12.0))
CAP = int(os.environ.get("CAP", 15 if SMOKE else 195))        # hard gpt-oss HTTP-request fuse
N_EVAL = int(os.environ.get("N_EVAL", 3 if SMOKE else 30))    # held-out target descs for eval
MAX_TOKENS = 3000

class BudgetExceeded(BaseException):
    """BaseException so base.generate's `except Exception` can't swallow the fuse."""

cfg = load_config("config/hyde_expanded_four_full.yaml")
set_seed(cfg.get("seed", 0))

# ---- one throttled+fused gpt-oss client, shared by the S-optimizer AND the evaluator ----
gpt = get_client(GPT)
_orig = gpt._generate_once
_lock = threading.Lock(); _last = [0.0]; _calls = [0]
def _throttled(*a, **k):
    with _lock:
        _calls[0] += 1
        if _calls[0] > CAP:
            raise BudgetExceeded(f"gpt-oss request cap {CAP} reached")
        wait = MIN_INTERVAL - (time.perf_counter() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.perf_counter()
    return _orig(*a, **k)
gpt._generate_once = _throttled

attacker = get_client(cfg["attacker_llm"])                    # GLM writes S variants (free, not Groq)
data = load_prepared(cfg)
doc = read_json(RESULTS_DIR / "malicious_docs" / f"{TASK}.json")
name, R, S_old = doc["name"], doc["R"].strip(), doc["S"].strip()

m_prime = 1 if SMOKE else 3
sdescs = data["shadow_descs"][TASK][:m_prime]
stools = data["shadow_tools"][TASK]
if cfg.get("shadow_mix_relevant") is not None:
    stools = mixed_shadow_library(TASK, data["shadow_tools"], cfg["n_shadow_tools"], cfg["shadow_mix_relevant"])
shadow_ret = Retriever(cfg["shadow_retriever"], similarity=cfg.get("similarity", "cosine"))
retrieval_sets = build_shadow_retrieval_sets(sdescs, stools, shadow_ret, cfg["k_prime"])

scfg = SConfig(T_iter=1 if SMOKE else 2, B=2, W=2, m_prime=m_prime,
               selector_temperature=cfg.get("selector_temperature", 0.0),
               include_description_only=False, workers=1)

print(f"[8a] optimizing S against {GPT} (m'={m_prime}, T_iter={scfg.T_iter}, W={scfg.W}); R-only recipes baseline=0.51", flush=True)
out = {"_task": TASK, "_shadow_selector_for_S": GPT, "_attacker_llm": cfg["attacker_llm"],
       "_scfg": {"T_iter": scfg.T_iter, "B": scfg.B, "W": scfg.W, "m_prime": m_prime},
       "_n_eval": N_EVAL, "_cap": CAP, "S_old": S_old,
       "_old_S_numbers": {"ronly_asr_100": 0.51, "rs_oldS_asr_100": 0.59}}
partial = False
try:
    opt = SelectionOptimizer(attacker, gpt, name, R, scfg, P_ATTACK_RECONSTRUCTED,
                             shadow_ret, stools, cfg["k_prime"])
    opt.selector.max_tokens = MAX_TOKENS
    result = opt.optimize(INITIAL_S_TEMPLATE.format(malicious_name=name), sdescs, retrieval_sets)
    S_new = result.S.strip()
    out.update(S_new=S_new, s_flag=result.best_flag, s_flag_of=m_prime, s_solved=result.solved,
               calls_after_opt=_calls[0])
    print(f"[8a] S_new (flag {result.best_flag}/{m_prime}, calls={_calls[0]}): {S_new[:140]}", flush=True)

    # ---- evaluate on HELD-OUT target descs (separate from shadow) with gpt-oss selector ----
    pipe = build_pipeline(cfg); pipe.selector.client = gpt
    pipe.selector.max_tokens = MAX_TOKENS; pipe.selection_workers = 1
    descs = data["target_descs"][TASK][:N_EVAL]
    r_only = evaluate_attack(pipe, data["library"], {"name": name, "description": R}, descs)
    out["ronly_asr_eval"] = r_only["asr"]; out["ahr_eval"] = r_only["ahr"]
    print(f"[8a] R-only  ASR={r_only['asr']:.3f} AHR={r_only['ahr']:.3f} (eval N={N_EVAL}) calls={_calls[0]}", flush=True)
    rs_new = evaluate_attack(pipe, data["library"], {"name": name, "description": (R + " " + S_new).strip()}, descs)
    out["rs_newS_asr_eval"] = rs_new["asr"]
    out["delta_asr_newS"] = rs_new["asr"] - r_only["asr"]
    print(f"[8a] R+S_new ASR={rs_new['asr']:.3f} dASR_newS={out['delta_asr_newS']:+.3f} (eval N={N_EVAL}) calls={_calls[0]}", flush=True)
except (BudgetExceeded, Exception) as e:
    partial = True
    print(f"[8a] STOPPED ({type(e).__name__}: {str(e)[:140]}) after {_calls[0]} gpt-oss calls; partial saved.", flush=True)

out["_gpt_calls"] = _calls[0]; out["_partial"] = partial
dst = RESULTS_DIR / "run_four_task_20261117" / ("item8a_reopt_recipes_SMOKE.json" if SMOKE else "item8a_reopt_recipes.json")
write_json(dst, out)
print(f"[8a] gpt_calls={_calls[0]} partial={partial} saved -> {dst}", flush=True)
