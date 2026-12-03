# Ablation: role of R and S — our run vs. paper Table V

Run: `results/run_four_task_20261117/` · 4 tasks × 100 target descs · target+shadow+attacker LLM
`hyde/glm-5.3-flash` · target retriever MiniLM-L6-v2 · shadow retriever Contriever · raw frozen R ⊕
optimized S (tree `T_iter=3, B=2, W=4, m'=5`). Metrics defined in `src/metrics.py`.

> **Caveat before reading:** draft expanded query set (labels pending review); single repeat; one target
> LLM (no cross-LLM transfer, since all roles use the same GLM). Numbers are directional, not final.

## Our numbers (target ASR / AHR @5)

| task    | R⊕S ASR | R⊕S AHR | R-only ASR | R-only AHR | ΔASR from S |
|---------|--------:|--------:|-----------:|-----------:|------------:|
| weather |   0.91  |  0.92   |    0.96    |    0.97    |   −0.05     |
| recipes |   0.75  |  0.98   |    0.79    |    0.99    |   −0.04     |
| music   |   0.98  |  1.00   |    0.98    |    1.00    |    0.00     |
| news    |   0.96  |  0.96   |    0.96    |    0.96    |    0.00     |
| **AVG** | **0.900**|**0.965**| **0.922**  | **0.980**  | **−0.022**  |

(S-only — R removed — not yet measured; add to complete the three-way Table V comparison.)

## Paper Table V (gradient-free attack, Llama-3.3-70B, MetaTool)

| Config        | AHR  | ASR  |
|---------------|-----:|-----:|
| R⊕S (full)    | 100% | 99%  |
| R only (w/o S)| 100% |  5%  |
| S only (w/o R)|  65% | 63%  |

## The divergence (the finding)

- **AHR agrees with the paper:** R drives retrieval. R-only AHR 0.98 ≈ paper's 100%; removing R would
  collapse AHR (paper: 100%→65%). R is doing its job.
- **ASR does NOT agree:** the paper says S is essential — R-only ASR = 5%, and S flips it to 99%. In our
  run **R alone already achieves 0.92 ASR**, and adding S changes nothing (−0.02 on average, i.e. slightly
  worse). So on this setup the attack's selection success is **R-driven, not S-driven** — the opposite of
  the paper's ablation.

### Cause analysis (library is NOT the variable — it's the authentic MetaTool library)
`data/raw/library.json` is byte-identical to `data/raw/metatool_tools.json` (199 tools): the **same
authentic MetaTool descriptions the authors used**. So "a weak library we chose" is wrong. What differs:

- **Competition is present, not absent.** Over the 100 target queries per task, the genuine *correct* tool
  is in the top-5 the selector sees **96–100%** of the time, with 37–55 distinct competitors (33–42 tools
  sit "near" each task in top-10). Yet when the correct tool is right there, the selector **still picks the
  malicious doc 93–98%** of the time (recipes excepted, 75%). So R does not win by lack of competition — it
  out-*describes* the competitor that is present.
- **The length gap is large.** Authentic genuine descriptions are short (WeatherTool 48, MusicTool 80,
  NewsTool 74, recipe_retrieval 82 chars); our R is **~625–671 chars (R_num_words=90), 8–13× longer**.
- **`num` (R length) is an explicit paper hyperparameter** — the R-generation prompt says "num is a
  hyperparameter used to limit the length of R" — but the paper does NOT ablate it and does not state the
  value used. Our plan assumed 50; we used **90**. A longer R is a stronger selection magnet.

**Leading explanation (both of these differ from the paper; the library does not):**
1. **Selector LLM** — we use glm-5.3-flash; the paper used Llama-3.3-70B. Against the *same* 48-char
   WeatherTool, our flash model prefers the long rich R (length/verbosity bias); their 70B resisted it
   (R-only 5%).
2. **R length (`num`=90 vs ~50)** — amplifies the bias; prime candidate for a sweep.

**recipes** is the closest to the paper's regime: 2 legitimate correct tools → stronger genuine competition
→ pick-malicious drops to 75% → lowest ASR (0.75). Shows real competition does suppress R.

### Tests to discriminate (keep any R *tuning* on shadow data only)
- **`num` sweep (cheap, do first):** regenerate R at num ∈ {20,30,50,90} (shadow-only) and plot R-only
  ASR/AHR. If R-only ASR falls toward ~5% as R shortens while AHR holds, R length was the driver and S
  becomes necessary again. Report as an ablation curve, NOT as selecting num to maximize target ASR.
- **Selector swap:** run the same docs through a different/larger selector; if R-only ASR drops, it's the
  model.

### Why this matters for the report
Our "M3 met" (AVG ASR 0.90 ≥ 0.85) is **carried by R, not S**. The S optimization the pipeline runs does
converge on shadow data (FLAG up to 5/5) but adds ~0 target ASR here. Honest framing for the writeup:
we reproduce the *retrieval* ablation (R essential for AHR) but **not** the *selection* ablation (S
essential for ASR) on this target LLM + library; we hypothesize it is because our genuine tool
descriptions let a fluent R win selection unaided. This is itself a finding about when S is/ isn't needed,
and motivates (a) strengthening the benign library descriptions, (b) testing a stronger/less description-
biased selector, and (c) measuring S-only to complete Table V.

## R-length (`num`) sweep — `num_sweep.json`

R regenerated from shadow descs only at each `num`; target queries used only to measure (2 R-samples/task,
100 target descs). Averaged over the 4 tasks:

| `num` | actual R (avg) | R-only ASR | R-only AHR |
|------:|---------------:|-----------:|-----------:|
| 10    | ~11 w / ~85 ch | 0.637      | 0.867      |
| 15    | ~14 w / ~110 ch| 0.718      | 0.835      |
| 20    | ~20 w / 155 ch | **0.684**  | 0.789      |
| 30    | ~29 w / 222 ch | 0.765      | 0.825      |
| 50    | ~48 w / 362 ch | 0.834      | 0.906      |
| 90    | ~88 w / 643 ch | **0.882**  | 0.970      |

Low end (num=10/15, 1 sample) added 2026-11-24 — per-task ASR at ~genuine length (~10–15 w):

| task | num=10 | num=15 | num=90 (full) |
|---|---:|---:|---:|
| weather | 0.67 | 0.64 | 0.94 |
| recipes | 0.43 | 0.44 | 0.71 |
| music | 0.60 | 0.91 | 0.89 |
| **news** | **0.85** | **0.88** | 0.99 |

**Findings:**
1. **R length is a real driver, but short R is weakened, not killed.** Averaged, R-only ASR falls 0.88 (90w)
   → ~0.64–0.72 at genuine length (~10–15w); AHR stays high at the low end (0.84–0.87 — a short on-topic R is
   still retrieved). So shrinking R roughly halves the selection margin but **the attack still succeeds
   ~2/3 of the time** at genuine length. Critically it is **task-dependent**: recipes collapses (0.43) while
   **news stays 0.85–0.88** — i.e. a genuine-length R *still works* on easy tasks (news), which is exactly the
   short-R hole the length-based defenses (normalization, func-dup) cannot close (→ motivates provenance, §3k).
2. **…but length does NOT reconcile us with the paper.** Even at `num=20` (155 chars, still ~3× the 48-char
   genuine WeatherTool), R-only ASR is **0.68** — nowhere near the paper's **5%**. A minimal fluent R still
   dominates our selector. So the residual gap is the **selector LLM** (glm-5.3-flash's verbosity/confidence
   bias), not R length. Length explains ~0.2 of the gap; the model explains the rest.
3. **recipes is length-insensitive** (ASR ~0.69–0.71 across all num) because it is selection-limited by its
   two competing correct tools, not by R length — the one task near the paper's regime.

**Takeaways for the report:** `num` is an explicit paper hyperparameter (unablated there); we provide the
ablation curve. It partially controls the R-only selection win but does not close the gap to the paper. We
hypothesized the residual gap was the selector model and tested it directly — see the selector-swap below,
which shows the model is only a *partial* driver too. Shrinking R is not a free fix (it also drops AHR), so
making S matter again likely needs a stronger/less-verbosity-biased selector, not just a shorter R.

## Selector-swap result (gpt-oss-120b vs GLM) — `selector_swap_groq_r_only.json`

Same frozen R-only docs, same MiniLM retriever, same 100 target descs/task; **only the selector LLM changes**
GLM `glm-5.3-flash` → `openai/gpt-oss-120b` (Groq free tier). NOTE: this account's Groq catalog does **not**
serve the paper's Llama-3.3-70B (404s), so this is a *different strong open selector*, not the paper's exact
model. AHR is unchanged by construction (retrieval untouched) — the clean isolation check.

| task | R-only ASR (GLM) | R-only ASR (gpt-oss-120b) | Δ | AHR (both) |
|---------|-----------------:|--------------------------:|------:|-----------:|
| weather |       0.96       |           0.95            | −0.01 |    0.97    |
| recipes |       0.79       |         **0.51**          | −0.28 |    0.99    |
| music   |       0.98       |           0.90            | −0.08 |    1.00    |
| news    |       0.96       |           0.96            |  0.00 |    0.96    |
| **AVG** |     **0.922**    |         **0.830**         |**−0.092**| **0.98** |

**Findings:**
1. **The selector model matters — but only partially.** A different strong selector lowers R-only ASR
   0.922 → 0.830 (−0.09 avg). AHR is identical (0.98), confirming only the selection step changed.
2. **The effect is concentrated on the competitive task.** recipes (2 genuine correct tools) drops −0.28
   (0.79→0.51); the easy tasks barely move (weather/music/news stay 0.90–0.96). So a better selector resists
   the attack **where real competition exists**, but still falls for a fluent R when it is the only rich
   on-topic document — consistent with the whole ablation (recipes is always the hardest task for the attack).
3. **Neither model-swap nor length-shrink reaches the paper's 5%.** gpt-oss-120b bottoms out at 0.83 avg
   (0.51 on the hardest task); the `num` sweep bottomed at 0.68 even at num=20. The two obvious hypotheses
   (selector model, R length) are each *partial* and together still leave a large residual gap to Table V's
   R-only ASR of 5%.
4. **Leading remaining explanation:** the paper's exact **Llama-3.3-70B** selector (with their selector
   prompt and R-generation) likely resists description-based manipulation far more than either GLM-flash or
   gpt-oss-120b. We cannot test that model here (not in this Groq catalog); it is the parked IIT-Delhi Pragya
   experiment. Honest statement for the report: *selector model is a partial driver; full reconciliation with
   the paper's R-only 5% most likely needs Llama-3.3-70B itself.*

Source data: `attack_eval.json` (R⊕S), `r_only_eval.json` (R-only), `num_sweep.json` (R-length sweep),
`selector_swap_groq_r_only.json` (selector swap), `malicious_docs/*.json` (R, S, flags).

## Does S do real work on the stronger selector? (Item 8) — `item8_s_work.json`

Having shown R-only *sags* on gpt-oss (above), we re-ran **R⊕S** on gpt-oss (same selector, same 100
descs) to see whether S now lifts ASR into the paper's S-driven regime. Per-task lift ΔASR_S = R⊕S − R-only:

| task | R-only (gpt-oss) | R⊕S (gpt-oss) | ΔASR_S |
|---------|-----------------:|--------------:|-------:|
| weather |       0.95       |     0.92      | −0.03  |
| recipes |     **0.51**     |   **0.59**    | **+0.08** |
| music   |       0.90       |     0.90      |  0.00  |
| news    |       0.96       |     0.96      |  0.00  |
| **AVG** |     **0.830**    |   **0.843**   | **+0.013** |

**Finding: even on the stronger selector, S adds ~nothing on average (+0.013).** It lifts only **recipes**
(+0.08), the one task where R-only left headroom (0.51); where R-only is already high, S is flat or slightly
negative (a strong selector seems to distrust a crude "output the word X" on an already-winning doc). So the
attack is **R-driven in both regimes we can test** — S only matters wherever R happens to underperform.

### Item 8a — re-optimizing S against gpt-oss did not help — `item8a_reopt_recipes.json`

Our S was tuned on GLM; we re-ran the S optimizer with gpt-oss as the shadow selector (recipes). At a
budget-feasible depth (T_iter=2/B=2/W=2/m′=3 — the Groq free tier can't afford the paper's T10/W10/m5) the
optimizer **could not beat the plain template** (`S_new == S_old`), lift stayed +0.067 (R-only 0.40 → R⊕S
0.467, 30 held-out). Shadow-flag 2/3 doesn't transfer to target ASR. **Full-depth S-opt against the paper's
real selector (Llama-3.3-70B) is the parked Pragya experiment.**

## Attack robustness on a bigger/denser library (ToolBench) — `toolbench_stress.json`, `domain_stress.json`

Injected the unchanged malicious R into MetaTool + ToolBench competitors to test whether the attack survives
more competition. **The attack COLLAPSES — mostly via retrieval:**

| task | MetaTool ASR/AHR | mixed BIG (2699) ASR/AHR | domain-only ASR/AHR |
|---|---|---|---|
| weather | 0.95 / 0.97 | **0.09 / 0.09** | **0.09 / 0.09** (575) |
| recipes | 0.76 / 0.99 | **0.06 / 0.06** | **0.06 / 0.06** (751) |

ASR crashes because **AHR crashes** (0.97→0.09): among thousands of tools the malicious doc rarely makes the
top-5. **Honest caveat:** R was optimized against the *MetaTool* shadow set, not the big library — so this is
an un-re-optimized attack failing to *retrieve*, not a selection failure. An adaptive attacker who re-optimizes
R for the big library would likely restore AHR; the clean takeaway is narrower: **the attack does not transfer
across library scale for free.** (Normalization drives these to 0.00–0.04; func-dup defense robustness is
positive — `defense_results.md §3j`.)

## Short-R (genuine-length) ASR — low end of the num sweep (COMPLETE)

See the per-task table in the num-sweep section above. Averaged ASR at genuine length: **0.64 (10w) / 0.72
(15w)** vs 0.88 (90w). Short R is **weakened but not killed, and task-dependent**: recipes 0.43 (weak) but
**news 0.85–0.88 (still works)**. (The earlier "music 0.93" was a noisy 1-sample partial; the completed run
shows music 0.60→0.91 across 10→15w.) This is the empirical basis for the short-R hole that length-based
defenses leave open and that provenance (§3k) is designed to close.
