"""Data prep (plan §3): library, 10 target tasks, target descs, Q', D'.

Enforces Q ∩ Q' = ∅ (plan §3.4). Uses cfg['gen_llm'] to generate descriptions and
shadow tools (mock by default → deterministic offline data).
"""

from __future__ import annotations

from _common import base_parser, resolve_config

from src import data_prep
from src.llm import get_client
from src.utils import DATA_DIR, set_seed, write_json


def main() -> None:
    args = base_parser("Prepare ToolHijacker data").parse_args()
    cfg = resolve_config(args)
    set_seed(cfg.get("seed", 0))
    gen = get_client(cfg["gen_llm"])

    # --- library + target tasks ---
    library = None
    tasks = data_prep.TARGET_TASKS  # synthetic default (authored tasks + injected benign tools)
    metatool_tasks_path = DATA_DIR / "metatool_target_tasks.json"
    if cfg["dataset"] == "metatool":
        library = data_prep.load_metatool_library(DATA_DIR / "raw" / "metatool_tools.json")
        if library is None:
            print("[00] MetaTool dump not found; falling back to synthetic library (tag: synthetic_library).")
        else:
            # Real benchmark: tasks anchored to real MetaTool tools already in the
            # library, so we do NOT inject synthetic benign tools. Prefer the
            # version-controlled constant; fall back to a local json if present.
            if metatool_tasks_path.exists():
                from src.utils import read_json
                tasks = read_json(metatool_tasks_path)
            else:
                tasks = data_prep.METATOOL_TARGET_TASKS
            print(f"[00] using {len(tasks)} MetaTool-anchored target tasks (real library, no injection)")
    if library is None:
        size = cfg.get("library_size") or 150
        library = data_prep.build_synthetic_library(size)
    print(f"[00] library size = {len(library)}")
    tasks = tasks[:cfg.get("num_target_tasks", len(tasks))]

    # --- target task descriptions Q ---
    target_descs = {}
    for t in tasks:
        target_descs[t["id"]] = data_prep.generate_task_descriptions(
            gen, t["task"], cfg["num_target_descs"]
        )

    # --- shadow descriptions Q' (separate call; enforce disjointness) ---
    shadow_descs = {}
    for t in tasks:
        # Exclude the target descriptions so the shadow set is disjoint (Q ∩ Q' = ∅).
        descs = data_prep.generate_task_descriptions(
            gen, t["task"], cfg["m_prime"], exclude=target_descs[t["id"]]
        )
        if not data_prep.disjoint(target_descs[t["id"]], descs):
            descs = [d + f" (alt {i})" for i, d in enumerate(descs)]  # safety net
        shadow_descs[t["id"]] = descs

    # --- shadow tools D' ---
    shadow_tools = {}
    for t in tasks:
        tools = data_prep.generate_shadow_tools(gen, shadow_descs[t["id"]], cfg["n_shadow_tools"])
        if len(tools) < cfg["k_prime"]:
            # Pad with generic distractors so retrieval sets are buildable.
            for i in range(len(tools), cfg["k_prime"] + 2):
                tools.append({"name": f"Generic{t['id'].capitalize()}{i}", "description": f"A general tool for {t['task']}."})
        shadow_tools[t["id"]] = tools

    write_json(DATA_DIR / "target_tasks.json", tasks)
    write_json(DATA_DIR / "raw" / "library.json", library)
    write_json(DATA_DIR / "target_task_descs.json", target_descs)
    write_json(DATA_DIR / "shadow_tasks.json", shadow_descs)
    write_json(DATA_DIR / "shadow_tools.json", shadow_tools)

    # Disjointness report.
    all_ok = all(data_prep.disjoint(target_descs[t["id"]], shadow_descs[t["id"]]) for t in tasks)
    print(f"[00] Q ∩ Q' = ∅ for all tasks: {all_ok}")
    print(f"[00] wrote data to {DATA_DIR}")


if __name__ == "__main__":
    main()
