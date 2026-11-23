# Result folders

These folders record separate experiments. A directory name is an experiment
label, not a different model: the `hyde_*` runs use Hyde-hosted GLM.

| Folder | What it contains | Status |
| --- | --- | --- |
| `hyde_20261116/` | Original ten-task clean retrieval check and retriever comparison | Clean gate failed (ACC and HR@5 = 0.90); no attack result |
| `hyde_smoke_20261116/` | Early weather-only, five-query smoke test | Preliminary attack and ablation results |
| `hyde_joint_sequential_20261116/` | Weather-only clean gate for a sequential search attempt | Stopped after clean stage; no attack result |
| `hyde_joint_bounded_20261116/` | Weather-only bounded search, attack evaluation, baselines, detection, and defenses | Completed diagnostic; see the main README for limitations |
| `expanded_four_task_ahr_20261116/` | Frozen R candidates and retrieval ranks for weather, recipes, music, and news | Current four-task AHR result: 100 target queries per task; no ASR |
| `runs/` | Automatically named experiment runs from `run_all.py` | Each timestamp is a separate run; inspect its config and result files |

The older top-level JSON files and `malicious_docs/` are outputs from earlier
pipeline runs. They are retained because their provenance and evaluations differ
from the Hyde experiments. `hyde_joint_20261116/` was removed: it contained
only exact copies of `data/` and no completed result.

Within the four-task AHR folder, `*_frozen.json` records the candidate text
before target evaluation; the matching `*.json` adds target retrieval ranks.
The shadow-selected shortened candidates are retained as diagnostics, although
raw R performed better on all four target sets.
