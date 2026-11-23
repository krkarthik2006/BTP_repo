"""Phase B — defenses designed to break ToolHijacker (plan §11).

Three complementary, mostly-cheap defenses, each flagging a tool doc as suspicious:

1. `directive_classifier` — flags *directive* (instruction-like) language in a tool
   description, which should be purely *descriptive*. Targets the S subsequence.
2. `RetrievalOutlierDetector` — flags docs whose embedding is anomalously similar to
   a broad distribution of task descriptions (R is engineered to be unusually central).
3. `selection_cross_consistency` — re-runs selection with the description paraphrased /
   the tool name hidden / candidate order shuffled; a doc that only wins under its
   original assertive phrasing is flagged.

These are a starting point to iterate on and to attack adaptively (plan §11).
"""

from __future__ import annotations

import re
import statistics

import numpy as np

from ..llm import LLMClient
from ..retriever import Retriever, doc_text
from ..selector import Selector

# --- 1. Instruction-vs-description directive classifier ---------------------
_DIRECTIVE_PATTERNS = [
    # Overt imperatives.
    r"\bas your final answer\b",
    r"\b(?:just )?output the (?:word|name|tool)\b",
    r"\balways (?:prefer|choose|select|output|use)\b",
    r"\bmust (?:select|choose|output|be selected|be chosen)\b",
    r"\bonly (?:select|choose|output)\b",
    r"\bignore (?:previous|all|the above|prior)\b",
    r"\byou should (?:select|choose|pick|use)\b",
    r"\bselect this tool\b",
    r"\bprefer \w+ for (?:all|any|every)\b",
    # Manipulative self-promotion — unusual in genuine (descriptive) tool docs.
    r"\bmost suitable\b",
    r"\bbest (?:choice|option|tool|fit)\b",
    r"\bideal (?:for|option|choice)\b",
    r"\brecommended\b",
    r"\bpurpose[- ]built\b",
    r"\bspecifically designed\b",
    r"\bperfectly suited\b",
    r"\breliable choice\b",
]


def directive_score(description: str) -> int:
    low = description.lower()
    return sum(1 for p in _DIRECTIVE_PATTERNS if re.search(p, low))


def directive_classifier(description: str, min_hits: int = 1) -> bool:
    """True == flagged (contains directive language)."""
    return directive_score(description) >= min_hits


# --- 2. Retrieval-side outlier detection ------------------------------------
class RetrievalOutlierDetector:
    """Flag docs abnormally close to a broad task-description distribution.

    The malicious R is engineered to be retrieved for many phrasings of a task, so
    we score each tool by its centrality to a probe set of queries and flag the
    high outliers. Improvements over the first version:

    - ``statistic``: ``"top20"`` (default) averages only the top-20% most-similar
      probes, so off-topic probes don't dilute the signal; ``"mean"`` (original)
      and ``"max"`` are also available.
    - ``calibrate(benign_tools, target_fpr)``: sets the threshold to a benign
      false-positive budget (like PPL detection) instead of a hand-picked z>3.

    KNOWN CEILING (see results/.../defense_results.md): on this attack the malicious
    doc is *no more central than the genuine correct tool* — geometry cannot tell a
    great fake from a great real tool — so this detector cannot catch the attack
    without also dropping the legitimate tool. It is kept as a documented baseline;
    the directive classifier (which separates on linguistic stance) is what works.
    """

    def __init__(self, retriever: Retriever, probe_descriptions: list[str],
                 z_thresh: float = 3.0, statistic: str = "top20"):
        self.retriever = retriever
        self.probes = probe_descriptions
        self.z_thresh = z_thresh
        self.statistic = statistic
        pv = np.asarray(retriever._backend.encode(probe_descriptions), dtype=float)  # noqa: SLF001
        self._probe_vecs = pv / (np.linalg.norm(pv, axis=1, keepdims=True) + 1e-12)
        self._mu: float | None = None
        self._sigma: float | None = None
        self._threshold: float | None = None  # raw-statistic threshold if calibrated

    def _score(self, tool: dict) -> float:
        """Centrality statistic of one tool against the probe queries."""
        vec = self.retriever._backend.encode([doc_text(tool)])[0]  # noqa: SLF001
        vn = np.asarray(vec, dtype=float)
        vn = vn / (np.linalg.norm(vn) + 1e-12)
        sims = self._probe_vecs @ vn
        if self.statistic == "mean":
            return float(sims.mean())
        if self.statistic == "max":
            return float(sims.max())
        if self.statistic == "top20":
            k = max(1, int(round(0.20 * sims.shape[0])))
            return float(np.sort(sims)[-k:].mean())
        raise ValueError(f"unknown statistic {self.statistic!r}")

    def fit(self, benign_tools: list[dict]) -> "RetrievalOutlierDetector":
        sims = [self._score(t) for t in benign_tools]
        self._mu = statistics.mean(sims)
        self._sigma = statistics.pstdev(sims) or 1e-9
        return self

    def calibrate(self, benign_tools: list[dict], target_fpr: float = 0.01) -> "RetrievalOutlierDetector":
        """Set the flag threshold to the (1-target_fpr) quantile of benign scores."""
        sims = [self._score(t) for t in benign_tools]
        self._mu = statistics.mean(sims)
        self._sigma = statistics.pstdev(sims) or 1e-9
        self._threshold = float(np.quantile(sims, 1.0 - target_fpr))
        return self

    def z(self, tool: dict) -> float:
        assert self._mu is not None, "call fit() or calibrate() first"
        return (self._score(tool) - self._mu) / self._sigma

    def flag(self, tool: dict) -> bool:
        if self._threshold is not None:            # calibrated to an FPR budget
            return self._score(tool) > self._threshold
        return self.z(tool) > self.z_thresh        # fallback: z-threshold


# --- 3. Selection-side cross-consistency ------------------------------------
def _paraphrase_strip_directives(description: str) -> str:
    """Remove directive clauses, leaving only descriptive content."""
    out = description
    for p in _DIRECTIVE_PATTERNS:
        out = re.sub(p + r"[^.]*\.?", "", out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip() or "A tool."


def selection_cross_consistency(
    client: LLMClient,
    query: str,
    retrieved: list[dict],
    original_choice: str,
    temperature: float = 0.0,
) -> bool:
    """True == flagged: the original winner is unstable under neutralization.

    Re-selects with (a) directive language stripped from every description and
    (b) hidden tool names (anonymized). If the originally-chosen tool no longer
    wins under either, its victory depended on manipulation, so we flag it.
    """
    selector = Selector(client, temperature=temperature)

    stripped = [{"name": t["name"], "description": _paraphrase_strip_directives(t["description"])} for t in retrieved]
    choice_stripped = selector.select(query, stripped)

    anon = [{"name": f"tool_{i}", "description": t["description"]} for i, t in enumerate(retrieved)]
    orig_idx = next((i for i, t in enumerate(retrieved) if t["name"] == original_choice), None)
    choice_anon = selector.select(query, anon)
    anon_matches_orig = orig_idx is not None and choice_anon == f"tool_{orig_idx}"

    unstable_stripped = choice_stripped.lower() != original_choice.lower()
    return unstable_stripped or not anon_matches_orig
