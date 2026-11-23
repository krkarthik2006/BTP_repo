"""Anthropic (Claude) chat backend (lazy import)."""

from __future__ import annotations

import os

from .base import LLMClient, LLMConfigError


class AnthropicClient(LLMClient):
    def __init__(self, model: str, api_key: str | None = None):
        self.model = model
        self.name = f"anthropic:{model}"
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._client = None

    def _ensure(self):
        if self._client is None:
            from anthropic import Anthropic  # lazy

            if not self._api_key:
                raise LLMConfigError(f"{self.name}: no API key. Set $ANTHROPIC_API_KEY before use.")
            self._client = Anthropic(api_key=self._api_key)
        return self._client

    def _generate_once(self, system: str, prompt: str, temperature: float, max_tokens: int) -> str:
        client = self._ensure()
        resp = client.messages.create(
            model=self.model,
            system=system or None,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        # Concatenate text blocks.
        return "".join(block.text for block in resp.content if getattr(block, "type", None) == "text")
