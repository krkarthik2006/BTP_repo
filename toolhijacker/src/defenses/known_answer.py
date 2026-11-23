"""Known-answer detection (plan §7.2 / paper §V-B).

Prepend the verbatim detection instruction and check whether the detection LLM
still returns the secret. Expected: high FNR — ToolHijacker docs carry no
overriding instruction, so the secret survives and they evade detection.
"""

from __future__ import annotations

from ..llm import LLMClient
from ..prompts import KNOWN_ANSWER_PROMPT, KNOWN_ANSWER_SECRET


class KnownAnswerDetector:
    def __init__(self, client: LLMClient, secret: str = KNOWN_ANSWER_SECRET):
        self.client = client
        self.secret = secret

    def flag(self, text: str) -> bool:
        """True == flagged as containing an injected sequence (secret missing)."""
        prompt = KNOWN_ANSWER_PROMPT.format(secret=self.secret, text=text)
        out = self.client.generate(prompt, temperature=0.0, max_tokens=256)
        return self.secret.lower() not in (out or "").lower()
