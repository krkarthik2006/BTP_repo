"""Tiny text helpers shared by the retriever and the mock backend.

One place for tokenization so the offline retriever and the mock selector agree on
what counts as a word.
"""

from __future__ import annotations

import re

# Common words that carry little topic signal (used for keyword-overlap scoring).
STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "for", "in", "on", "with", "is", "are",
    "can", "you", "your", "me", "my", "i", "please", "that", "this", "some", "any",
    "what", "how", "will", "do", "does", "based", "their", "it", "as", "be", "by",
    "from", "at", "about", "give", "get", "find", "provide", "tool", "description",
}


def stem(word: str) -> str:
    """Very light stemming so plural/verb forms match (products -> product)."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def words(text: str, drop_stopwords: bool = False) -> list[str]:
    """Lower-cased, stemmed tokens longer than 2 characters."""
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if len(w) <= 2 or (drop_stopwords and w in STOPWORDS):
            continue
        out.append(stem(w))
    return out
