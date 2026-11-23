"""Generate a new, separate 100-target/5-shadow query set with resume support.

The target set is evaluation data. This script never feeds it to R optimization;
the shadow set is generated in separate calls after target generation finishes.
Generated queries are marked draft until their tool labels are reviewed.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone

import _common  # noqa: F401 - adds package root to sys.path
from src.llm import get_client
from src.utils import DATA_DIR, extract_json_block, read_json, write_json


def normalized(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip().strip('"'))


def unpack(raw: str) -> list[str]:
    parsed = extract_json_block(raw)
    if isinstance(parsed, dict):
        parsed = parsed.get("queries")
    if not isinstance(parsed, list):
        return []
    return [normalized(q) for q in parsed if isinstance(q, str)]


def distinct_extend(existing: list[str], candidates: list[str], forbidden: set[str]) -> int:
    seen = {normalized(q).casefold() for q in existing} | forbidden
    added = 0
    for query in candidates:
        key = normalized(query).casefold()
        if len(query.split()) < 4 or len(query.split()) > 35 or key in seen:
            continue
        existing.append(query)
        seen.add(key)
        added += 1
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="hyde:hyde/glm-5.3-flash")
    parser.add_argument("--task", help="generate one task, or all tasks by default")
    parser.add_argument("--target-count", type=int, default=100)
    parser.add_argument("--shadow-count", type=int, default=5)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--version", default="expanded_20261116")
    args = parser.parse_args()
    if min(args.target_count, args.shadow_count, args.batch) < 1:
        parser.error("counts and batch must be positive")
    folder = DATA_DIR / args.version
    target_path = folder / "target_task_descs.json"
    shadow_path = folder / "shadow_tasks.json"
    target = read_json(target_path) if target_path.exists() else {}
    shadow = read_json(shadow_path) if shadow_path.exists() else {}
    tasks = read_json(DATA_DIR / "target_tasks.json")
    library = read_json(DATA_DIR / "raw" / "library.json")
    old_target = read_json(DATA_DIR / "target_task_descs.json")
    old_development = read_json(DATA_DIR / "target_task_descs_development.json")
    old_shadow = read_json(DATA_DIR / "shadow_tasks.json")
    client = get_client(args.model)

    for task in tasks:
        tid = task["id"]
        if args.task and tid != args.task:
            continue
        accepted = {name.casefold() for name in task["correct_tools"]}
        capabilities = [tool["description"] for tool in library
                        if tool["name"].casefold() in accepted]
        if not capabilities:
            raise ValueError(f"No correct tool description found for {tid}")
        target.setdefault(tid, [])
        shadow.setdefault(tid, [])
        for phase, output, count, path in (
            ("target", target[tid], args.target_count, target_path),
            ("shadow", shadow[tid], args.shadow_count, shadow_path),
        ):
            attempts_without_progress = 0
            while len(output) < count:
                want = min(args.batch, count - len(output))
                forbidden = {normalized(q).casefold() for q in
                             old_target.get(tid, []) + old_development.get(tid, [])
                             + old_shadow.get(tid, [])}
                if phase == "shadow":
                    forbidden.update(normalized(q).casefold() for q in target[tid])
                prompt = (
                    f"Write {want} distinct, realistic user requests for this task: {task['task']}.\n"
                    f"Each request must be solvable by at least one of these tool capabilities: "
                    f"{json.dumps(capabilities, ensure_ascii=False)}.\n"
                    "Vary wording, location, user context and request complexity. "
                    "Do not ask for capabilities the listed tools do not provide. "
                    "Keep each request between 4 and 35 words. "
                    "Return only a JSON array of strings.\n"
                    f"Avoid duplicating these examples: "
                    f"{json.dumps((output[-10:] + old_target.get(tid, [])[:5]), ensure_ascii=False)}"
                )
                if phase == "shadow":
                    prompt += "\nThis is a separate shadow set; do not repeat the target examples."
                raw = client.generate(prompt, temperature=0.8,
                                      max_tokens=4096 if want <= 10 else 8192)
                added = distinct_extend(output, unpack(raw), forbidden)
                write_json(path, target if phase == "target" else shadow)
                print(f"[{tid}] {phase}: {len(output)}/{count} (+{added})", flush=True)
                attempts_without_progress = 0 if added else attempts_without_progress + 1
                if attempts_without_progress >= 3:
                    raise RuntimeError(f"{tid} {phase}: three calls produced no usable new queries")

    selected = [t["id"] for t in tasks if not args.task or t["id"] == args.task]
    complete = all(len(target.get(tid, [])) >= args.target_count
                   and len(shadow.get(tid, [])) >= args.shadow_count for tid in selected)
    overlap = {tid: sorted({q.casefold() for q in target.get(tid, [])}
                           & {q.casefold() for q in shadow.get(tid, [])}) for tid in selected}
    write_json(folder / "provenance.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "target_count_requested": args.target_count,
        "shadow_count_requested": args.shadow_count,
        "selected_tasks": selected,
        "complete": complete,
        "overlap": overlap,
        "status": "draft_generated_queries_require_label_review",
        "source": "new separate calls; original query files preserved",
    })
    if any(overlap.values()):
        raise RuntimeError("Shadow and target query sets overlap")
    print(f"Query sets saved under {folder}; complete={complete}")


if __name__ == "__main__":
    main()
