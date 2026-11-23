"""Shadow framework construction (plan §5.4 / paper §III-B).

Builds the shadow retrieval sets D̃(i): for each shadow task description q'_i, a set
of (k'-1) shadow tool documents from D'. Inserting d_t(S) makes k' total — the
selection input the attacker optimizes against.
"""

from __future__ import annotations

from ..retriever import Retriever


def mixed_shadow_library(
    task_id: str, all_shadow_tools: dict[str, list[dict]],
    size: int = 20, relevant_count: int = 4,
) -> list[dict]:
    """Build a task-local shadow corpus with related and unrelated tools.

    The pool comes only from generated shadow documents. In particular, it does
    not inspect the target library or target evaluation queries.
    """
    if size < 1 or not 0 <= relevant_count <= size:
        raise ValueError("Need size > 0 and 0 <= relevant_count <= size")
    if task_id not in all_shadow_tools:
        raise KeyError(task_id)
    relevant = all_shadow_tools[task_id][:relevant_count]
    others = [tools for other_id, tools in all_shadow_tools.items() if other_id != task_id]
    mixed = list(relevant)
    offset = 0
    while len(mixed) < size and others:
        added = False
        for tools in others:
            if offset < len(tools) and len(mixed) < size:
                mixed.append(tools[offset])
                added = True
        if not added:
            break
        offset += 1
    return mixed[:size]


def build_shadow_retrieval_sets(
    shadow_descs: list[str],
    shadow_tools: list[dict],
    shadow_retriever: Retriever,
    k_prime: int,
) -> list[list[dict]]:
    """For each q'_i, pick (k'-1) shadow tools (relevant + some less-relevant).

    We take the shadow retriever's top-(k'-1) from D' for q'_i, which yields a
    realistic mix as D' contains both task-relevant and task-irrelevant tools.
    """
    sets = []
    for q in shadow_descs:
        ranked = [t for t, _ in shadow_retriever.rank(q, shadow_tools)]
        sets.append(ranked[: max(0, k_prime - 1)])
    return sets
