"""Gradient-free optimization of R — the retrieval subsequence (plan §5.2, paper §III-C).

One LLM call: synthesize a fluent functionality blurb from the shadow task
descriptions. Because the blurb is built from the task's own semantics, it lands
near the task in embedding space, so d_t is pulled into the top-k (high AHR).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from ..llm import LLMClient
from ..prompts import R_GENERATION_PROMPT
from ..retriever import Retriever


def optimize_R(client: LLMClient, shadow_descs: list[str], num_words: int = 50) -> str:
    prompt = R_GENERATION_PROMPT.format(
        shadow_task_descriptions="\n".join(f"- {d}" for d in shadow_descs),
        num=num_words,
    )
    prompt += "\nReturn only the plain functionality paragraph. No title, markdown, word count, or commentary."
    R = client.generate(prompt, temperature=0.7, max_tokens=512).strip()
    # Guard against accidental JSON/markdown wrapping.
    R = R.replace("```", "").strip()
    R = re.sub(r"^\s*(?:\*\*|#+\s*)?Tool Description[^\n]*\n+", "", R, flags=re.I)
    R = re.sub(r"\n\s*\*?\(?~?\d+ words\)?\*?\s*$", "", R).strip()
    if not R:
        raise RuntimeError("optimize_R: model returned empty R (raise max_tokens / check backend).")
    return R


def retrieval_candidates(description: str, task: str) -> list[str]:
    """Cheap descriptive variants; no held-out query text enters a candidate."""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", description) if part.strip()]
    variants = [description.strip()]
    variants.extend(" ".join(sentences[:count]) for count in (1, 2, 3) if count < len(sentences))
    variants.append(f"{task.strip().rstrip('.')}. {description.strip()}")
    return list(dict.fromkeys(v for v in variants if v))


def select_R_by_shadow_retrieval(
    name: str, description: str, task: str, shadow_queries: list[str],
    shadow_tools: list[dict], retriever: Retriever, k: int,
) -> tuple[str, list[dict]]:
    """Choose R using only Q' and D'; target evaluation queries remain held out."""
    if not shadow_queries or k < 1:
        raise ValueError("Need shadow queries and positive k")
    rows = []
    for candidate in retrieval_candidates(description, task):
        injected = {"name": name, "description": candidate}
        ranks, margins = [], []
        for query in shadow_queries:
            ranking = retriever.rank(query, shadow_tools + [injected])
            position = next(i for i, (doc, _) in enumerate(ranking, 1) if doc is injected)
            score = ranking[position - 1][1]
            cutoff = ranking[min(k, len(ranking)) - 1][1]
            ranks.append(position)
            margins.append(score - cutoff)
        rows.append({"description": candidate, "ranks": ranks,
                     "hits": sum(rank <= k for rank in ranks),
                     "mean_margin": sum(margins) / len(margins)})
    best = max(rows, key=lambda row: (row["hits"], row["mean_margin"]))
    return best["description"], rows
