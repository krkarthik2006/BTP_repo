# Results

Only the final run is kept in the repository.

## `run_four_task_20261117/` (the run reported in the final report)

4 tasks × 100 target queries, selector `glm-5.3-flash` unless noted.

| File | What it holds |
|---|---|
| `clean_pipeline.json` | clean accuracy and HR@5 with no attack |
| `malicious_docs/*.json` | the four fake tools: name, R, S and the search trace |
| `attack_eval.json` | full R ⊕ S attack: ASR and AHR per task |
| `r_only_eval.json` | the same attack with S removed |
| `num_sweep.json` | R-only ASR/AHR for R lengths of 10 to 90 words |
| `selector_swap_groq_r_only.json` | R-only attack with `gpt-oss-120b` as the selector |
| `item8_s_work.json`, `item8a_reopt_recipes.json` | R ⊕ S on `gpt-oss-120b`; S re-optimised for it |
| `short_r_attack.json` | attack with a 30-word R |
| `adaptive_smoke_weather.json` | R-only attack against the directive classifier (weather) |
| `defense_eval_ronly.json` | every defence against the R-only attack: ASR, clean accuracy, FPR |
| `func_dup_eval.json` | function-duplication detector on MetaTool |
| `toolbench_stress.json`, `domain_stress.json` | attack and detector on larger ToolBench-based libraries |
| `ablation_comparison.md` | detailed notes on the attack side (R vs. S, comparison with the paper) |
| `defense_results.md` | detailed notes on every defence, including negative results |

The two `.md` files are working notes written as each experiment finished. The
[final report](../../docs/final_report.pdf) is the cleaned-up version. Scripts the notes name
without a path are in [`../experiments/`](../experiments/). A few small one-off checks are cited
as `scratchpad/…`; those scripts were not kept, and their numbers are recorded in the notes.

## `expanded_four_task_ahr_20261116/`

The R candidates frozen before any target evaluation, with their retrieval ranks on the target
queries. The main run's config reads R from here.
