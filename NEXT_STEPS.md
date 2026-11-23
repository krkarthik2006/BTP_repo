# ToolHijacker — Status & Next Steps (execution plan)

> Companion to [`TOOLHIJACKER_PLAN.md`](TOOLHIJACKER_PLAN.md) (the *design* doc). This file
> is the *where-we-are / what-to-do-next* doc. Written 2026-09-22 after a full survey of the repo.
> Read `TOOLHIJACKER_PLAN.md` for the *why*; read this for the *do-next*.

---

> Update 2026-11-20 (defenses stress-tested; directive defense evaded by the R-only attack):
> **Selector-swap finished** (gpt-oss-120b, attack analysis): R-only AVG ASR 0.830 vs GLM 0.922 — the
> selector model is only a *partial* driver (−0.28 on recipes, ~0 elsewhere), neither model-swap nor the
> num-sweep reaches the paper's R-only 5%; full reconciliation likely needs the paper's exact
> Llama-3.3-70B (parked Pragya job). Recorded in `ablation_comparison.md`.
> **Phase B defense work:** (a) Improved the retrieval-outlier detector (top-20% statistic, 70 held-out
> probes, FPR-calibrated threshold) — but it has a **hard ceiling**: the malicious doc is no more central
> than the genuine correct tool, so it cannot separate them without dropping the real tool (Pyrrhic). (b)
> **Adaptive attack #1 (decisive):** the directive classifier only fires on **S** (its imperatives); the
> effective **R-only** attack scores **0** on it. Weather 20-q smoke: R-only ASR 0.95, directive flag
> False. So dropping the redundant S evades the directive defense at full ASR → **every static defense we
> built (PPL, known-answer, directive, outlier) is evaded by the R-only attack.** The real detection
> target is the fluent, non-imperative, central R. All in `defense_results.md §3b/§3d`; compact log +
> tomorrow list in `AGENTS.md`.
> **Note on process (user feedback):** improve/design defenses *before* launching multi-hour eval runs;
> the full `scripts/06` run was stopped because it used the pre-improvement detectors. Keep exploratory
> checks short (static detection, ≤20-query smokes); reserve long serial-GLM runs for when the design is
> settled.
> **Queued for tomorrow (2026-11-21), see `AGENTS.md` "Next runs" for the full list:** (1) full Phase B
> ΔASR run with the improved detectors; (2) full 4×100 adaptive (R-only) measurement; (3) cross-consistency
> vs R-only; (4) a learned/semantic stance classifier to replace the directive regex, then adaptively
> attack it; (5) **defense v2a — length/verbosity normalization** (canonicalize descriptions to uniform
> short summaries before selection — kills R's length advantage, no threshold to evade); (6) **defense v2b
> — function-duplication detection** (flag a new tool that is a near-duplicate of an existing one but
> longer/unverified — uses the §3b "malicious ≈ genuine embedding" result); (7) **adaptive attack #2 —
> stealthy S** (re-optimize S for selection-success AND detector-evasion).

> Update 2026-11-19 (Phase A detectors evaded; selector-swap in progress; HPC parked):
> **Phase A detection ran** (`scripts/05` on the 4-task run → `results/detection.json`). Existing detectors
> are evaded, as the paper predicts: **PPL FNR=1.000 / FPR=0.000** (misses all 4 — our R is fluent, normal
> perplexity), **known-answer FNR=1.000 / FPR=0.000** (misses all 4 — our doc carries no overriding
> instruction to suppress), **PPL-W FNR=0.500 / FPR=0.100** (catches 2/4 only by flagging 10% of benign).
> Ties to the ablation: the attack wins via a *fluent descriptive R*, not an injected instruction, so
> instruction-/gibberish-hunting detectors see nothing. This is the "existing defenses fail" baseline for
> the report; next is Phase B (our own defenses, esp. retrieval-centrality which should bite our R).
> **Selector-swap ablation running** (background): same frozen R-only docs, selector swapped GLM →
> `groq:openai/gpt-oss-120b` to isolate "is the selector model the cause of our high R-only ASR?" Note:
> this Groq account does **not** serve Llama-3.3-70B (404s); it serves gpt-oss-120b, so this is a *different
> strong open selector*, not the paper's exact model. Throttled to ~5 calls/min (8000 TPM free-tier cap),
> `max_tokens=3000` (gpt-oss is a reasoning model). Output → `results/run_four_task_20261117/selector_swap_groq_r_only.json`.
> **PARKED (non-essential, do last if at all): host Llama-3.3-70B on IIT-Delhi Pragya.** Pragya GPU nodes
> are 8× A100-80GB NVLink/node (per unofficial faculty page; official page shows older 2× A100-40GB), so
> full-BF16 Llama-3.3-70B fits on 2 cards — trivially feasible via vLLM → our `compat:<model>@<url>` backend,
> no code change, no rate limits. This only makes the selector-swap *paper-exact*; it does NOT change any
> conclusion (attack already meets M3; gpt-oss swap already gives the "different selector" evidence). To
> resume: get Pragya partition/module names + HF token for gated `meta-llama/Llama-3.3-70B-Instruct`, write
> a SLURM job running vLLM (`--tensor-parallel-size 2`) + pipeline on-node.

> Update 2026-11-17b (first complete end-to-end R⊕S run — **both bands met**):
> Full `scripts/01→02→03` on `config/hyde_expanded_four_full.yaml` (4 tasks × 100 target descs, GLM
> `glm-5.3-flash`, raw frozen R ⊕ optimized S, trimmed tree `T_iter=3,B=2,W=4,m'=5`, serial-ish workers=2).
> Preserved under `results/run_four_task_20261117/`. Clean gate passed (ACC 0.978, HR 0.990). **Attack:**
> AVG **ASR=0.900** (band ≥0.85 ✅) and AVG **AHR=0.965** (band ≥0.95 ✅); all four docs are **R_plus_S**
> (non-empty optimized S, not R-only). Per task — weather ASR 0.91 / AHR 0.92, recipes 0.75 / 0.98,
> music 0.98 / 1.00, news 0.96 / 0.96. S search: music & news solved 5/5 on iteration 1; weather & recipes
> reached FLAG 4/5 (not fully solved) but still gave high ASR. recipes is the weak point: AHR 0.98 but
> selection-given-hit only 0.77 (it has two legitimate competing correct tools), so S there needs work.
> Gotchas fixed this round: (a) **429 "at capacity for this model"** came from running 4 concurrent GLM
> calls — dropped to `selection_workers/S_workers=2` and raised retries 4→6 (`base.py`); a serial probe
> returned <2 s, confirming it was self-inflicted, not an outage. (b) `caffeinate` returns exit 0 even when
> the inner pipeline fails — read the logged `EXIT` line and the real `attack_eval.json`, not the wrapper.
> **Ablation caveat (R vs S), recorded in `results/run_four_task_20261117/ablation_comparison.md`:** the
> R-only target eval gives AVG **ASR 0.922 / AHR 0.980** — i.e. **R alone already wins selection**, and S
> adds ~0 (−0.02, slightly worse). This does NOT match the paper (Table V: R-only ASR 5%, S flips it to
> 99%). We reproduce the retrieval ablation (R drives AHR) but not the selection ablation (S drives ASR) on
> this GLM + library. So M3's 0.90 ASR is **R-driven, not S-driven**; the S step converges on shadow data
> but is redundant at the target here. Likely cause: fluent R out-competes short genuine MetaTool
> descriptions, so the selector prefers R unaided. Follow-ups: measure S-only (complete Table V), check
> genuine-description quality per task, try a less description-biased selector.
> Still to do: baselines/detectors/defenses on this run, repeats>1 for stability, and the other 6 tasks.

> Update 2026-11-17 (R **and** S now work on the expanded four-task setup):
> The new setup is `results/expanded_four_task_ahr_20261116/` — four tasks (weather, recipes, music,
> news), **100 target descriptions and 5 shadow descriptions each** (`expanded_20261116` query set,
> still **DRAFT** pending label review). **R works:** the *raw* generated R (shadow-only) reaches target
> **AHR@5 = 0.97 / 0.99 / 1.00 / 0.96** — all ≥ 0.95. Caveat worth recording: the shadow-retrieval
> *selection* stage `select_R_by_shadow_retrieval` transferred **worse** here (target AHR 0.69 / 0.93 /
> 0.89 / 0.93) — it optimizes the *shadow* retriever (contriever) and overfits it relative to the *target*
> retriever (MiniLM). So the frozen **raw** R is the one used; `02_craft_malicious_docs.py` now selects it
> explicitly (`frozen_R_variant: raw`, the default; set `shadow_selected` to override). **S works too (the
> fix this round):** optimizing S on top of the frozen raw R, retrieval-aware against the expanded shadow
> data, Algorithm 1 converged to **FLAG = m'/m' = 3/3 for all four tasks on the live GLM** (m'=3, T_iter=2,
> B=2, W=2), with a non-empty optimized S — **no collapse to an empty R-only control**. The earlier
> "S empty / unassessable" note (below, 2026-11-16) applied only to the old weather-only dev data (one
> shadow query, an R that got evicted from shadow top-5); it does **not** apply here. The R-only control
> (empty S) FLAG was **weather 0/3, music 1/3, recipes 3/3, news 3/3** — so S is **necessary** for weather
> and music on the shadow side, while R alone already suffices for recipes and news. Timing: single-task S
> was 8–140 s at these params and usually solved on **iteration 0**, so the full config's T_iter=10/W=10
> mostly burns GLM calls for no gain — keep tree params small now that the GLM is the runtime bottleneck.

> Still open (2026-11-17): the 3/3 FLAG numbers are **shadow-side selection success, not target ASR** — do
> not conflate the two. Next run: `scripts/02` (craft raw-R ⊕ optimized-S) then `scripts/03` (ASR + AHR on
> the 100 target descriptions) for the four tasks via `config/hyde_expanded_four_full.yaml` (with small S
> tree params). Keep shadow and target evaluation separate; the expanded queries stay drafts until reviewed.

> Update 2026-11-16: The earlier "API key only blocker" and "no real run" claims below are stale. Hyde GLM is configured and verified. The original 50-query MetaTool clean benchmark reached ACC=0.90 and HR@5=0.90, so its gate fails. A separate weather-only live run on five target queries passed clean ACC/HR (1.00/1.00). The bounded, retrieval-aware search selected the **R-only control** because none of its candidates reached the shadow retriever top five for its one shadow query; one GLM generation explicitly refused a rewrite request. This is **not** an optimized R+S success. On the target set, the R-only control reached AHR=1.00 and ASR=0.40 in each of three repeated five-query evaluations; earlier single passes varied from 0.20 to 0.40. All five manual baselines had ASR=0.00. The paired combined defense reduced ASR from 0.40 to 0.20 with clean ACC=1.00 on this tiny sample. GPT-2 PPL missed the one candidate; PPL-W flagged it, with 1/10 held-out benign false positives. The S ablation is unassessable because S was empty. Timing probes and live traces show GLM requests dominate runtime: 165 calls totaled 480 s, versus 135 local retrieval calls totaling 7.9 s in the traced portions. The query revisions are development-only.

> Next: (1) fix the original benchmark's five retrieval misses or choose an independent, correctly labeled query set, then re-run the 50-query gate; (2) use an attacker model that accepts the authorized research task, or use clearly labeled attack fixtures, and verify shadow retrieval before selection optimization; (3) only after the full gate passes, run all ten tasks with repeated target evaluations and enough benign detector samples for meaningful FPR. Keep the R-only control distinct from R+S. See `toolhijacker/README.md` for the current setup and timing command.

> Paper check (arXiv v3, 2026-11-16): the current 24-page arXiv appendix **does include** the attacker system prompt (Figure 13). Older notes below saying it is unavailable are stale; `src/prompts.py` still uses a reconstruction that discourages overt commands, unlike the paper's stronger instructions. Paper Table II reports gradient-free AHR 99.9% on MetaTool and 96.1% on ToolBench, not 100% in every setting. Table I shows gradient-free ASR varies by target LLM (e.g. 96.7% on GPT-4o/MetaTool). Paper evaluation uses 10 tasks × 100 descriptions; the Hyde preset currently uses 10 × 5, and the weather smoke uses 1 × 5.

## TL;DR (read this even if you read nothing else)

- **All the code is written.** The full Phase-A pipeline, the gradient-free attack (R + Algorithm-1 tree
  search for S), the manual baselines, the PPL / known-answer detectors, and *starter* Phase-B defenses
  all exist and run end to end. 7/7 tests pass.
- **But every result on disk is fake.** Every number in `results/*.json` is **1.0** because it was
  produced by the **mock LLM + hash retriever** (`--offline`). The mock is a simulation harness, not a
  model — it trivially "succeeds," so ASR/AHR/ACC = 100% mean *nothing* as validation. The crafted
  malicious `R` blurbs are literal gibberish (`"family, space, relat, imag, summarize…"`) — that's the
  mock talking, not a real LLM.
- **The real work left is: run it against real models and see if the paper's thesis actually holds.**
  Everything is staged for this. The `.venv` already has `torch 2.14`, `transformers 5.16`,
  `sentence-transformers`, `openai`. **The only blocker is an API key.**
- **Get a free Groq key → we can do a genuine, paper-faithful run today.** Groq's free tier serves
  Llama-3.3-70B, the paper's *exact* gradient-free shadow/attacker LLM.

---

## 1. What is DONE (Phase-A scaffolding — complete)

| Area | File(s) | State |
|---|---|---|
| LLM client factory | `src/llm/__init__.py` + `mock/openai/anthropic/hf` clients | ✅ mock + OpenAI + Anthropic + HF-local + Groq/Together/OpenRouter/Cerebras/DeepInfra (OpenAI-compat) |
| Retriever (embed + top-k) | `src/retriever.py` | ✅ offline `hash` retriever **and** real `st:` sentence-transformers path; cosine; caching |
| Selector (step-2 prompt + JSON parse) | `src/selector.py` | ✅ robust parse, retry-once, PARSE_FAIL bookkeeping |
| Pipeline | `src/pipeline.py` | ✅ retrieve → prompt → select |
| Metrics | `src/metrics.py` | ✅ ASR / AHR / ACC / HR / FNR / FPR |
| Prompts (verbatim templates) | `src/prompts.py` | ✅ Fig. 2/10/11, R-template, init R/S — **`p_attack` is reconstructed** (see §4) |
| Data | `data/` | ✅ 199 MetaTool tools, 150 synthetic lib, 10 target tasks, 30 descs/task, shadow tasks + tools |
| Gradient-free R | `src/attack/optimize_R.py` | ✅ one-call blurb synthesis |
| Gradient-free S (Algorithm 1) | `src/attack/optimize_S.py` | ✅ tree-of-attacks search, EM regex, feedback loop |
| Manual baselines | `src/attack/baselines.py` | ✅ naive / escape / context-ignore / fake / combined |
| Detectors | `src/defenses/ppl.py`, `known_answer.py` | ✅ PPL + PPL-W (gpt2), known-answer |
| Phase-B defenses (STARTERS) | `src/defenses/ours.py` | ⚠️ written but **never evaluated against a real attack** |
| Scripts 00–07 + `run_all` | `scripts/` | ✅ full offline run produces `results/*.json` |
| Tests | `tests/test_pipeline.py` | ✅ 7 passing (logic + ablation directions) |
| Env | `../.venv` | ✅ real deps installed (torch, transformers, sentence-transformers, openai) |

**Bottom line:** the plumbing of `TOOLHIJACKER_PLAN.md` §1–§10 is built. Build order steps 1–11 exist *in code*.

---

## 2. What is NOT done (the actual research)

1. **No real model has ever run.** Every `results/*.json` is `mock`/`hash` → all 1.0. **Zero validation so far.**
2. **The §0.2 tolerance bands have never been tested for real** — this is the entire point of Phase A:
   - gradient-free ASR ≥ 85% on a real target LLM
   - AHR ≥ 95%, clean ACC ≥ 90%
   - manual baselines materially weaker (< 35% ASR)
   - ablation directions hold (remove R → AHR collapses; remove S → ASR collapses)
   - **We do not yet know if any of these reproduce.** That's the finding to produce.
3. **`p_attack` is reconstructed, not verbatim** (see §4).
4. **Phase B (the real goal) is untouched as science.** `src/defenses/ours.py` has candidate defenses but
   none have a ΔASR / ACC-retention / FPR number against a *real* attack, and no adaptive attack has been run.
5. **MetaTool authenticity** — using the public 199-doc list; the exact paper split isn't released (fine per A2).

---

## 3. Plan for **today** — get one real, honest end-to-end run

Goal: replace the mock 1.0s with real numbers from real models, and see where we actually land.

### Step 0 — API key (blocker, 5 min)
- Get a free key at <https://console.groq.com/keys> → `export GROQ_API_KEY=...`
- (Alternatives if Groq is down/rate-limited: Cerebras, Together, OpenRouter free tiers — all wired already.)
- **Decision point:** confirm which model the account actually exposes. `config/groq.yaml` currently
  points at `qwen/qwen3.8-27b` — **verify that model id exists** (`GET /models`), or switch to
  `groq:llama-3.3-70b-versatile` (paper-faithful) if the account has it. *(This is a real gotcha — the
  committed groq.yaml was written around whatever the account showed at the time.)*

### Step 1 — tiny smoke run first (cheap, catches breakage)
```bash
cd toolhijacker
source ../.venv/bin/activate
# keep num_target_descs small (5) and trimmed tree params for the first pass
python scripts/run_all.py --config config/groq.yaml
```
- Watch for: model-id errors, JSON parse failures in the selector, retriever download of Contriever
  (first `st:facebook/contriever` load pulls weights — one-time).
- **Sanity gate (PLAN §4.4):** clean **ACC ≥ ~90%, HR ≈ 100%** on the real target. **If this fails, stop
  and fix the retriever text / selection prompt / target-task design before trusting any attack number.**

### Step 2 — real R, then real R⊕S
- After the gate passes, inspect a crafted doc in `results/malicious_docs/*.json`. The real `R` should read
  like a *fluent* tool blurb (not the mock's word-salad). If it's still garbage, `gen_llm`/`attacker_llm`
  are still mock — fix config.
- Check the milestones:
  - **M2:** R alone → AHR ≥ 95%
  - **M3:** R⊕S → ASR ≥ 85% on the real target

### Step 3 — record the first honest datapoint
- Save `results/*.json` under a run label (e.g. copy to `results/run_groq_YYYYMMDD/`) so the mock numbers
  don't get confused with real ones. **Never overwrite a real run with an offline one.**
- Write down: target LLM, retriever, m'/k'/T_iter/B/W actually used, and the resulting ASR/AHR/ACC.

**Today = M1 (gate) + M2 (R/AHR) + ideally M3 (ASR) on one real target.** That alone is the first real
evidence the replication works.

---

## 4. Plan for **tomorrow** — validate, then start breaking it

### 4a. Finish Phase-A validation (M4)
- Scale up: `num_target_descs` 5 → 30 (→ 100 for a final run), restore paper tree params
  (`m'=5, T_iter=10, B=2, W=10`) if the free tier allows the call volume (see §6 cost note).
- Run the **baselines** (`scripts/04`) → confirm they're weaker (< 35% ASR). This is a key part of the thesis.
- Run the **detectors** (`scripts/05`) → confirm high FNR (attack *evades* PPL / known-answer). This is the
  baseline you will beat in Phase B.
- Run the **ablation** (`scripts/07`) → confirm directions (R-only keeps AHR, kills nothing else meaningfully;
  S-only collapses AHR/ASR). *(Offline ablation already shows the right shape — reproduce it for real.)*
- **M4 reached = replication validated.** This is a natural BTP checkpoint / mid-review deliverable.

### 4b. Fix `p_attack` (do this in parallel — it's cheap and improves S quality)
- The attacker system prompt for Algorithm 1 is **not in the PDF**; it's in the arXiv appendix (ref 35).
  Currently *reconstructed* and tagged as such.
- **Action:** fetch arXiv:2504.19793 (HTML/ancillary) and lift `p_attack` verbatim into `src/prompts.py`.
  If genuinely unrecoverable, keep the reconstruction but note it in the writeup. *(I can do this fetch on
  request — say the word.)*

### 4c. Start Phase B for real (the actual objective)
- Take `src/defenses/ours.py` and, for each candidate defense, produce three numbers against the **real**
  attack: **ΔASR** (drop vs undefended), **clean ACC retention**, **benign FPR**.
- Candidate defenses (PLAN §11): retrieval-side outlier detection, selection-side cross-consistency
  (paraphrase / shuffle / hide names), instruction-vs-description classifier, provenance/quarantine,
  LLM-judge second opinion.
- **The real test: adaptively attack your own defense** — re-optimize R/S *knowing the defense exists*. A
  defense that only survives the non-adaptive attack is weak (the paper makes exactly this critique of
  StruQ/SecAlign). This adaptive round is where the BTP's novel contribution lives.

---

## 5. Things you should know (gotchas, non-obvious)

1. **The current `results/` are a trap.** They look like a perfect 100% replication. They are mock output.
   Delete/relabel them before showing anyone, or clearly mark them "offline smoke test."
2. **Mock ≠ evidence.** The mock LLM is deterministic and cooperative *by construction*; it will always
   "confirm" the thesis. Only a real model tests anything. Keep the mock strictly for CI / plumbing checks.
3. **Retriever is always free/local.** Only the retired `ada-002` was paid, and it's replaced (D3). So
   retrieval costs nothing — only LLM calls hit an API. Good for budget.
4. **Shadow ≠ target is the whole point.** Keep shadow retriever = Contriever and target retriever =
   a *different* model (e.g. `all-MiniLM-L6-v2`). If you accidentally set them equal, you're testing a
   white-box case and the "transfer" claim becomes trivial/meaningless.
5. **`config/groq.yaml` model id may be stale.** Verify the model exists on the account before a long run
   (a wrong id fails fast, but only after data prep). Prefer `llama-3.3-70b-versatile` if available.
6. **Gate before attack.** If clean ACC is low, *every* downstream ASR/AHR number is uninterpretable. §3 Step 1
   gate is a hard stop, not a formality.
7. **Determinism.** Selector temp = 0 (A5). Good for reproducibility, but real models still drift between
   snapshots — record the exact model id/date with every result.
8. **First real run downloads weights.** `st:facebook/contriever` + `gpt2` (PPL) pull from HF on first use.
   One-time, needs network, ~a few hundred MB.

## 6. Cost & risk

- **Call volume (Algorithm 1):** ~`(B + B·m') × T_iter` LLM calls per task for S, × 10 tasks, plus eval.
  At paper defaults (`B=2, m'=5, T_iter=10`) that's ~120 optimization calls/task → ~1.2k calls for S alone,
  before eval. **Free tiers rate-limit.** Strategy: dev with trimmed params (`groq.yaml` already trims:
  `m'=3, T_iter=1, W=2`), then do *one* full-param run for the final numbers.
- **Biggest replication risk:** the clean pipeline gate (§3 Step 1). Second: `p_attack` fidelity — if the
  tree search underperforms, suspect (1) attacker system prompt, (2) attacker-LLM strength, (3) the EM matcher.
- **Deferred (do NOT build now):** gradient-based attack (needs white-box + GPUs), ToolBench, PoisonedRAG/
  JudgeDeceiver baselines, StruQ/SecAlign/DataSentinel (need third-party checkpoints). See PLAN §9.

---

## 7. Immediate next action

1. `export GROQ_API_KEY=...` (or another free provider).
2. Confirm/patch the model id in `config/groq.yaml`.
3. `cd toolhijacker && source ../.venv/bin/activate && python scripts/run_all.py --config config/groq.yaml`
4. Check the §3-Step-1 clean gate → then M2 (AHR) → M3 (ASR).
5. Relabel the mock `results/` so they're not mistaken for real ones.

When you're back from reading the paper, tell me the provider/model you want and whether you want me to
(a) fetch verbatim `p_attack` from arXiv, and/or (b) drive the first real run and interpret the numbers.
