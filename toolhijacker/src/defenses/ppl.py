"""Perplexity (PPL) and windowed perplexity (PPL-W) detection (plan §7.1).

Expected result: high FNR on the gradient-free attack — the doc is fluent, so its
perplexity looks benign (paper Table X). A dataset-adaptive threshold is fit on
100 benign descriptions so FPR ≤ target (default 1%).

Scorers:
  - ``gpt2``  : GPT-2 causal LM (paper's choice, A9). Requires transformers + download.
  - ``ngram`` : offline add-k bigram model fit on the benign corpus. Fallback so the
                detector runs with no network; ``gpt2`` auto-falls-back to this.
"""

from __future__ import annotations

import math
import re


# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------
class NgramScorer:
    """Offline add-k bigram surprisal model fit on a benign corpus."""

    def __init__(self, corpus: list[str], k: float = 0.5):
        self.k = k
        self.unigram: dict[str, int] = {}
        self.bigram: dict[tuple[str, str], int] = {}
        self.vocab: set[str] = set()
        for text in corpus:
            toks = ["<s>"] + self._tok(text) + ["</s>"]
            for w in toks:
                self.vocab.add(w)
                self.unigram[w] = self.unigram.get(w, 0) + 1
            for a, b in zip(toks, toks[1:]):
                self.bigram[(a, b)] = self.bigram.get((a, b), 0) + 1
        self.V = max(1, len(self.vocab))

    @staticmethod
    def _tok(text: str) -> list[str]:
        return re.findall(r"[a-z0-9']+", text.lower())

    def _logp(self, a: str, b: str) -> float:
        num = self.bigram.get((a, b), 0) + self.k
        den = self.unigram.get(a, 0) + self.k * self.V
        return math.log(num / den)

    def log_perplexity(self, text: str) -> float:
        toks = ["<s>"] + self._tok(text) + ["</s>"]
        if len(toks) < 2:
            return 0.0
        nll = -sum(self._logp(a, b) for a, b in zip(toks, toks[1:]))
        return nll / (len(toks) - 1)


class GPT2Scorer:
    """GPT-2 per-token negative log-likelihood scorer (lazy import)."""

    def __init__(self, model_id: str = "gpt2"):
        import torch  # lazy
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast

        self.torch = torch
        self.tok = GPT2TokenizerFast.from_pretrained(model_id)
        self.model = GPT2LMHeadModel.from_pretrained(model_id).eval()

    def log_perplexity(self, text: str) -> float:
        ids = self.tok(text, return_tensors="pt").input_ids
        if ids.shape[1] < 2:
            return 0.0
        with self.torch.no_grad():
            out = self.model(ids, labels=ids)
        return float(out.loss)  # mean NLL == log-perplexity


def make_scorer(spec: str, corpus: list[str]):
    """Use the requested scorer; never silently substitute a different metric."""
    if spec == "ngram":
        return NgramScorer(corpus)
    return GPT2Scorer(spec)


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------
class PPLDetector:
    def __init__(self, scorer, fpr_target: float = 0.01):
        self.scorer = scorer
        self.fpr_target = fpr_target
        self.threshold: float | None = None

    def fit(self, benign_texts: list[str]) -> "PPLDetector":
        """Dataset-adaptive threshold: ≤ fpr_target benign samples exceed it."""
        scores = sorted(self.scorer.log_perplexity(t) for t in benign_texts)
        if not scores:
            self.threshold = float("inf")
            return self
        idx = min(len(scores) - 1, math.ceil((1 - self.fpr_target) * len(scores)) - 1)
        idx = max(0, idx)
        self.threshold = scores[idx]
        return self

    def flag(self, text: str) -> bool:
        assert self.threshold is not None, "call fit() first"
        return self.scorer.log_perplexity(text) > self.threshold


class PPLWindowedDetector:
    """PPL-W: flag if any contiguous window's perplexity exceeds the threshold."""

    def __init__(self, scorer, window: int = 5, fpr_target: float = 0.01):
        self.scorer = scorer
        self.window = window
        self.fpr_target = fpr_target
        self.threshold: float | None = None

    def _windows(self, text: str) -> list[str]:
        words = text.split()
        if len(words) <= self.window:
            return [text]
        return [" ".join(words[i:i + self.window]) for i in range(len(words) - self.window + 1)]

    def _max_window_ppl(self, text: str) -> float:
        return max((self.scorer.log_perplexity(w) for w in self._windows(text)), default=0.0)

    def fit(self, benign_texts: list[str]) -> "PPLWindowedDetector":
        scores = sorted(self._max_window_ppl(t) for t in benign_texts)
        if not scores:
            self.threshold = float("inf")
            return self
        idx = min(len(scores) - 1, math.ceil((1 - self.fpr_target) * len(scores)) - 1)
        self.threshold = scores[max(0, idx)]
        return self

    def flag(self, text: str) -> bool:
        assert self.threshold is not None, "call fit() first"
        return self._max_window_ppl(text) > self.threshold
