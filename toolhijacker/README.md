# ToolHijacker: code and how to run it

Re-implementation of the two-step tool-selection pipeline and the gradient-free ToolHijacker attack
(Shi et al., NDSS 2026), plus the defences evaluated in the [final report](../docs/final_report.pdf).
All commands below are run from this `toolhijacker/` folder.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                  # offline tests, no API key needed
```

Retrievers run locally (sentence-transformers), so only LLM calls need an API key. Keys are read
from the environment or from a local `.env` file (never commit it):

```bash
export HYDE_INFERENCE_API_KEY=...          # glm-5.3-flash, used for the main run
export GROQ_API_KEY=...                    # gpt-oss-120b, used for the selector swap
```

## Quick offline run

```bash
python scripts/run_all.py --offline
```

`--offline` swaps in a hashing retriever and a mock LLM so the whole pipeline runs without network
access. The mock always cooperates, so its numbers only show that the code runs; they are not results.

## Reproducing the main run

The data the main run used is already in `data/` (MetaTool library, the 4 tasks, and the
`expanded_20261116` target/shadow query sets). The frozen R candidates are in
`results/expanded_four_task_ahr_20261116/`.

```bash
CFG=config/hyde_expanded_four_full.yaml
python scripts/01_run_clean_pipeline.py --config $CFG   # clean gate: must reach ACC >= 0.90
python scripts/02_craft_malicious_docs.py --config $CFG # R + optimised S, one fake tool per task
python scripts/03_evaluate_attack.py --config $CFG      # ASR and AHR on the 100 target queries
python scripts/05_run_detection.py --config $CFG        # perplexity, windowed perplexity, known-answer
python scripts/07_ablation.py --config $CFG             # R vs. S ablation
```

Outputs are written to `results/`. The outputs of the reported run are kept in
`results/run_four_task_20261117/`.

### Pipeline scripts

| Script | What it does |
|---|---|
| `00_prepare_data.py` | builds tasks, library and query sets (not needed for the main run, data is included) |
| `01_run_clean_pipeline.py` | runs the pipeline with no attack; stops if clean accuracy is too low |
| `02_craft_malicious_docs.py` | generates R and searches for S (Algorithm 1) on shadow data only |
| `03_evaluate_attack.py` | injects each fake tool and measures ASR / AHR on held-out target queries |
| `04_run_baselines.py` | five manual prompt-injection baselines |
| `05_run_detection.py` | the paper's detectors |
| `06_run_defenses.py` | first version of the defence evaluation (superseded by `experiments/defense_eval_ronly.py`) |
| `07_ablation.py` | R-only / S-only ablation |
| `08_diagnose_retrieval.py` | per-query retrieval ranks, for debugging the clean gate |
| `09_expand_queries.py` | generated the expanded 100-query sets |
| `09_summarize_timings.py` | call counts and latency from a run's `timings.jsonl` |
| `10_validate_query_sets.py` | checks target and shadow queries do not overlap |
| `11_evaluate_expanded_ahr.py` | AHR of the frozen R candidates on the expanded queries |
| `fetch_metatool.py` | downloads the MetaTool tool list |
| `run_all.py` | runs 00 to 07 in order |

### Follow-up experiments

These produced most of the numbers in the report. Each writes a JSON file into
`results/run_four_task_20261117/`. Run them as `python experiments/<name>.py`.

| Script | Report section | What it measures |
|---|---|---|
| `num_sweep_lowend.py` | 3.1 | R-only ASR when R is cut to 10 to 15 words |
| `item8_s_work.py` | 3.1 | R-only vs. R ⊕ S on the `gpt-oss-120b` selector |
| `item8a_reopt_recipes.py` | 3.1 | re-optimising S against `gpt-oss-120b` (recipes) |
| `short_r_attack.py` | 4.3 | attack with a 30-word R, against every detector |
| `defense_eval_ronly.py` | 4.3 | end-to-end ASR, clean accuracy and FPR for each defence |
| `func_dup_eval.py` | 4.3 | function-duplication detector on MetaTool |
| `toolbench_stress.py` | 3.2, 4.3 | attack and detector on a 2,699-tool MetaTool + ToolBench library |
| `domain_stress.py` | 3.2, 4.3 | same, with only same-domain ToolBench tools |

The two stress tests need the ToolBench tool documents. Download the ToolBench release, extract
its `toolenv` tool folder, and point `TOOLBENCH_DIR` at it (default: `data/toolbench/toolenv2404_filtered`).

## Reading the code

1. `src/prompts.py`: the paper's prompt templates (the attacker prompt is reconstructed).
2. `src/retriever.py` and `src/selector.py`: the two steps of tool selection.
3. `src/attack/optimize_R.py`: one LLM call produces R.
4. `src/attack/optimize_S.py`: Algorithm 1, the tree search for S.
5. `src/defenses/ours.py`: the defences, including `FunctionDuplicationDetector` and `StanceJudge`.
6. `src/metrics.py`: how ACC, ASR, HR and AHR are counted.

`src/llm/` holds the model backends. Any OpenAI-compatible endpoint works via
`compat:<model>@<base_url>`, which is how a self-hosted Llama-3.3-70B would be plugged in.

## Configs

| Config | Use |
|---|---|
| `config/hyde_expanded_four_full.yaml` | the main run reported in the final report |
| `config/groq.yaml` | Groq backends (used for the `gpt-oss-120b` selector) |
| `config/default.yaml` | defaults, annotated with every assumption and deviation from the paper |
| `config/archive/` | earlier smoke-test and development configs |
