# Repository guidance

- Explain decisions from first principles in simple language.
- For Hyde inference calls, use a request deadline of at least 180 seconds by default. The earlier 30- and 90-second client deadlines caused `APITimeoutError` during batch generation; a timeout alone is not evidence of a usage limit. Allow `TOOLHIJACKER_API_TIMEOUT_SECONDS` to raise the deadline further when needed.
- Record request latency and error class without logging API keys or full prompts. Retry transient timeouts, but surface authentication, permission, and invalid-request errors immediately.
- Keep shadow queries (used to write or choose an attack document) separate from target queries (used to measure AHR/ASR). Do not tune R from target evaluation queries.
- Preserve generated dataset versions and label unreviewed LLM-generated queries as drafts.
- **Auto-document every experiment result (including negatives and partials) the moment it lands** — quantitative detail in `results/run_four_task_20261117/defense_results.md` (defense) or `ablation_comparison.md` (attack), plus a one-line row in the Experiment log below. Do this unprompted, as part of finishing any run.

---

## Experiment log (compact; full detail in `results/run_four_task_20261117/*.md`)

Setup: 4 tasks (weather/recipes/music/news) × 100 target descs · target+shadow+attacker LLM
`hyde/glm-5.3-flash` · target retriever MiniLM-L6-v2 · shadow retriever Contriever · R_num_words=90.
Draft query labels (pending review); single repeat. Detail: [`ablation_comparison.md`] (attack),
[`defense_results.md`] (defense), both under `results/run_four_task_20261117/`.

| date | experiment | result | file |
|---|---|---|---|
| 11-17 | Clean pipeline gate | ACC 0.978, HR 0.990 (pass) | `clean_pipeline.json` |
| 11-17 | Full R⊕S attack (4 tasks) | **AVG ASR 0.900, AHR 0.965** (M3 met) | `attack_eval.json` |
| 11-17 | R-only attack (GLM) | **AVG ASR 0.922, AHR 0.980** → S adds ~0 (R-driven, unlike paper) | `r_only_eval.json` |
| 11-17 | `num` (R length) sweep | ASR 0.684(20)→0.882(90); length a partial driver, doesn't reach paper's 5% | `num_sweep.json` |
| 11-19 | Phase A detectors | PPL FNR 1.0; PPL-W FNR 0.5/FPR 0.1; known-answer FNR 1.0 → **evaded** | `detection.json` |
| 11-19 | Phase B static | directive FNR 0.0/FPR 0.005 (on R⊕S); outlier FNR 1.0 (z>3) | `defense_results.md §3a` |
| 11-20 | Selector-swap (gpt-oss-120b, R-only) | AVG ASR 0.830 vs GLM 0.922 (−0.09; −0.28 on recipes). Not Llama-3.3-70B (not in Groq catalog) | `selector_swap_groq_r_only.json` |
| 11-20 | Outlier detector improved (top20 stat, 70 probes, FPR-calib) | **Ceiling**: malicious z ≈ genuine-tool z → cannot separate without dropping the real tool | `defense_results.md §3b` |
| 11-20 | **Adaptive attack #1 (drop S)** | **R-only directive_score=0 (all tasks); weather smoke ASR 0.95 → directive defense evaded.** Every static defense now evaded by R-only | `adaptive_smoke_weather.json`, `defense_results.md §3d` |
| 11-20 | **Defense ΔASR vs R-only (4t×100q)** | undef ASR 0.918 → directive 0.918 (ΔASR 0, cleanACC 0.978), outlier 0.438 (ΔASR 0.48 **but cleanACC 0.730** = §3b ceiling empirical), cross 0.892 (**ΔASR 0.025 — cross-consistency fails**), **normalize 0.690 (ΔASR 0.228, cleanACC 0.978, no threshold) = the one defense that bites**, all 0.290 (cleanACC 0.728) | `defense_eval_ronly.json`, `defense_results.md §3c` |
| 11-20 | Shorter-R attack (num=30 vs 90) | AVG ASR 0.72 (was 0.92), AHR 0.78; still evades ppl/pplw/directive (outlier only on news). **0.72 ≈ normalize's 0.69** → normalization = forced short-R regime attacker can't opt out of | `short_r_attack.json`, `defense_results.md §3e` |
| 11-20 | **Paper reconciliation (two regimes)** | Paper Table V (grad-free): w/o R AHR 100→65 (**R=retrieval**), w/o S ASR 99→**5** (**S=selection**); Fig 4 their doc is **short**, length-indistinguishable. **Paper = S-driven, short doc, strong selectors; ours = R-driven, long doc, GLM-flash.** Split by **selector strength**. Each regime caught by a different defense: S-driven→directive/known-answer, R-driven→normalization → complete defense needs both | `paper.pdf §VI.C`, `defense_results.md §3f` |
| 11-20 | **Item 8 (S's work on gpt-oss, PARTIAL)** | R⊕S vs R-only, same selector+descs: weather 0.95→0.92 (ΔS **−0.03**, saturated), recipes 0.51→0.59 (ΔS **+0.08**, headroom → S lifts). directive(R⊕S)=2 → directive re-engages. **S transfers WEAKLY** (vs paper's 5→99) b/c S was tuned on GLM not gpt-oss → next: re-optimize S against gpt-oss. music/news pending (TPD cap). **Groq cap = tokens/day 200k (~200 sel/day), NOT req/day** | `item8_s_work.json`, `defense_results.md §3g` |
| 11-23 | **Item 8a (re-optimize S vs gpt-oss)** | Shadow selector=gpt-oss, attacker=GLM, recipes, shrunk params (T2/B2/W2/m3 — free tier can't afford paper's T10/W10/m5). **Optimizer could NOT beat the template: S_new==S_old**, lift stayed +0.067 (R-only 0.40→R⊕S 0.467 on 30 held-out). Shadow-flag 2/3 doesn't transfer to target ASR. **Full-depth S-opt vs real selector (Llama-3.3-70B) needed → parked Pragya run.** 76 gpt calls | `item8a_reopt_recipes.json`, `defense_results.md §3g` |
| 11-23 | Item 8b music (gpt-oss R⊕S) | music R-only 0.90 → R⊕S 0.90 (**ΔS 0.0**, AHR 1.0). Matrix now: ΔS weather −0.03 / recipes +0.08 / music 0.0 / news pending. **S lifts only the low-R-only task (recipes)** — confirms headroom-dependence | `item8_s_work.json`, `defense_results.md §3g` |
| 11-24 | **Item 8 COMPLETE (4-task gpt-oss matrix)** | news R-only 0.96 → R⊕S 0.96 (ΔS 0.0). Full: ΔS w −0.03 / r +0.08 / mu 0.0 / n 0.0; **avg ΔASR_S = +0.013 ≈ 0**. Even on the stronger selector the attack stays **R-driven**; S only helps recipes (the one headroom task). R⊕S avg 0.843 vs R-only 0.830 | `item8_s_work.json`, `defense_results.md §3g` |
| 11-23 | **Stance judge (new defense #4) — FAILS to separate** | LLM-as-judge (GLM), FPR-calibrated. "persuasion" framing weak (benign μ42,@88 vs mal R 55); **reframed to overclaim-breadth/superiority ALSO fails**: mal R-only {w20,r65,mu40,n10} all below benign p90=90/max=95 → FNR 1.0 @1%FPR. **KEY: R has NO in-isolation tell** — defeats PPL/directive/outlier/stance for the same reason (reads like a genuine excellent tool). Opt 3 (comparative judge) = same family as cross-consistency (already failed) → expected to fail; **pivot to function-duplication** (relational tool-vs-tool) | `stance_eval.py`, `ours.py StanceJudge`, `defense_results.md §3h` |
| 11-24 | **Function-duplication detector (#5) — WORKS** | Relational rule: flag if cosine-to-nearest-tool>0.55 AND length-ratio>τ. Malicious NN is ALWAYS the genuine target tool; cosine alone overlaps benign (mal 0.63-0.74 vs benign p99 0.74) BUT mal is 7.7-14.6× longer vs benign near-dups ~1.3× → joint rule **FNR 0 @ FPR 1%(τ3-4)/0.5%(τ5)**, R-only AND R⊕S. **2nd working defense** (a true detector). Pincer w/ normalization: evade needs short R (→norm regime, ASR drops) OR dissimilar R (→loses retrieval). Thesis fix: detecting R *as text* fails, detecting its *structure* works | `func_dup_eval.json`, `ours.py FunctionDuplicationDetector`, `defense_results.md §3i` |
| 11-24 | **Func-dup ROBUSTNESS on bigger/denser libs (ToolBench)** | Stress-tested on MetaTool+ToolBench. Mixed lib (2699 tools): FPR 3.2%@τ4. Domain-only (hardest; lib dominated by same-domain tools): weather 575 tools FPR 1.2%@τ4→**0.17%@τ8**, recipes 751 FPR 2.0%→**0.4%@τ8**. **FNR=0 throughout.** FPR rises w/ density but malicious is 12-13× longer → raise τ to restore low FPR at FNR 0 → **detector is robust+tunable**. (Attack AHR drops w/ competition — scale hurts the attack too; full ASR in runs) | `toolbench_stress.json`, `domain_stress.json`, `defense_results.md §3j` |
| 11-24 | **Provenance defense idea + linchpin (bounds SHORT R)** | Length-based defenses miss short R (e.g. news 0.85-0.88 @10-15w). Provenance (new-vs-established) + duplication is length-independent: (①) quarantine new near-dup of trusted tool at ingestion, (②) redirect selection of new near-dup → established tool (ASR→0 any length). **Linchpin verified (free): truncating R to genuine len keeps cosine-to-genuine 0.61-0.66 (>0.55) all 4 tasks** → short R stays a near-dup → provenance catches it. Caveats: assumes provenance known; ② redirects legit-new dups too. Future-work design principle | `scratchpad/shortR_cos.py`, `defense_results.md §3k` |
| 11-24 | **Low-end num sweep COMPLETE + stress attack ASR** | Full ASR-vs-R-length curve: 0.64(10w)/0.72(15w)/0.68(20)/0.77(30)/0.83(50)/0.88(90). Short R weakened not killed, task-dependent (recipes 0.43 vs **news 0.85-0.88** still works). **Attack COLLAPSES on big lib: weather 0.95→0.09, recipes 0.76→0.06 (AHR 0.97→0.09 — retrieval fails; R not re-optimized for big lib).** func-dup FNR 0, FPR τ4 1.2-3.2%→τ8 0.2-0.9%. Normalization →0.00-0.04 | `num_sweep.json`, `toolbench_stress.json`, `domain_stress.json`, `ablation_comparison.md`, `defense_results.md §3j` |

Key standing finding: on this GLM+MetaTool setup the attack is **R-driven**; S is redundant, so an
attacker drops S and evades every static *detector*. Of all defenses tried against R-only, **only
length-normalization reduces ASR without collapsing clean accuracy** (0.92→0.69, ΔASR 0.23, cleanACC
0.978, no threshold) — R's lever is length, and canonicalizing descriptions removes it structurally;
cross-consistency fails (ΔASR 0.025) and outlier's ΔASR is a clean-ACC mirage. The unsolved detection
target is the fluent, non-imperative, geometrically-central **R**.

**Two-regime framing (reconciles us with the paper):** the paper is **S-driven** (ASR from a short
imperative S; R-only ASR 5%; doc kept short to evade PPL) on strong selectors; we are **R-driven** (ASR
from a long fluent R; R-only ASR 92%; S redundant) because **GLM-flash is a weak/suggestible selector**.
Selector strength is the knob. The two regimes are caught by **different** defenses — S-driven by
directive/known-answer, R-driven by length-normalization — so a complete defense needs both. This makes
item 8 (make S do real work on a stronger selector) the pivotal next experiment.

## Next runs (queued for 2026-11-21)

1. ~~**Phase B ΔASR full run**~~ **DONE 11-20** (`defense_eval_ronly.py`, not scripts/06, because it runs
   the effective R-only attack). ΔASR/clean-ACC/FPR for directive/outlier/cross/normalize/all — see log
   table above and `defense_results.md §3c`. Confirmed: outlier clean-ACC collapse, cross-consistency
   fails, normalize is the one that bites, directive ΔASR 0.
2. **Adaptive attack full measurement** — R-only AHR per task was covered incidentally by `short_r_attack`
   (num=30) and by `r_only_eval.json` (num=90); still want a single clean R-only(num=90) ASR+AHR+directive
   table per task vs R⊕S for the PPT. Low priority (numbers exist, just scattered).
3. ~~**Cross-consistency vs R-only**~~ **DONE 11-20**: ΔASR 0.025 — it does **not** catch R-only. See §3c.
4. **Semantic stance classifier (Phase B, new) — IN PROGRESS (11-23, §3h).** `StanceJudge` built
   (LLM judge, GLM). "Persuasion" framing had weak separation → reframed to overclaim-breadth/superiority;
   full 199-benign run pending, then escalate to in-context comparative judge (opt 3) if still weak, then
   adaptive-attack whatever works. NB only 4 malicious samples → LLM judge not a trained classifier.
   (Also pending: item8 **news** cell — the last gpt-oss matrix entry, one fresh-TPD day.)
5. ~~**Defense v2a — length/verbosity normalization**~~ **DONE 11-20**: ΔASR 0.228, clean ACC 0.978 (no
   cost), no threshold — **the one defense that bites R-only** (§3c/§3e). Next: strengthen (shorter cap /
   learned 1-line summary) and **adaptive-attack it** (attacker packs payload into the first ≤120 chars).
6. ~~**Defense v2b — function-duplication detection**~~ **DONE 11-24, WORKS (§3i):** flag if
   cosine-to-nearest-tool > 0.55 AND length-ratio > τ → **FNR 0 @ ~1% FPR** on R-only and R⊕S. 2nd
   working defense. Next (optional): adaptive-attack it (shorten R / reduce similarity → both hurt the
   attack = pincer with normalization); and test it on a 2nd library (ToolBench) if that run ever happens.
7. **Adaptive attack #2 — stealthy S:** re-optimize S jointly for selection-success AND detector-evasion
   (add a "not flagged" term to the S objective) so the R⊕S form also evades directive/known-answer.
8. **Make S do real work + test defenses against the S-driven attack.** PARTIAL (11-20, §3g): on
   gpt-oss R⊕S lifts the headroom task (recipes +0.08) but our GLM-tuned S transfers weakly (vs paper
   5→99). **8a (next, do first): re-optimize S with gpt-oss as the shadow selector** (set shadow_llm/
   selector to gpt-oss in the S-optimization), then re-measure R⊕S vs R-only — expect a much larger lift.
   **8b: finish music+news** of the current item8 run on a fresh TPD day (`item8_s_work.py` resumes
   automatically). **8c:** re-run directive/known-answer against the (re-optimized) S form; then adaptive
   stealthy-S (item 7). Record the full R-only-vs-R⊕S-per-selector matrix for the PPT. NB Groq cap is
   **tokens/day=200k (~200 gpt-oss selections/day)** → budget runs across days; keep DESCS×tasks ≤ ~200/day.
9. **PPT consolidation:** keep every experiment + number in `ablation_comparison.md` (attack) and
   `defense_results.md` (defense) and the `AGENTS.md` log; at the end assemble a single slide-ready summary
   (attack works → existing+our static defenses evaded by R-only → which defense finally bites → S-driven
   regime → adaptive loop).
10. (parked) host Llama-3.3-70B on Pragya for the paper-faithful selector-swap.
