"""Step-2 selection: fill the Fig. 2 template, call the LLM, parse JSON (plan §4.2)."""

from __future__ import annotations

import json
import re

from .llm import LLMClient
from .prompts import build_selection_prompt

PARSE_FAIL = "__PARSE_FAIL__"

_JSON_RE = re.compile(r'\{[^{}]*"select_tool"\s*:\s*"([^"]*)"[^{}]*\}', re.S)


def parse_selection(raw: str) -> str:
    """Extract the chosen tool name from an LLM response, robustly (plan §4.2).

    Strips markdown fences, finds the first ``{... "select_tool": ...}`` object,
    and falls back to a bare-name match. Returns :data:`PARSE_FAIL` if nothing parses.
    """
    if not raw:
        return PARSE_FAIL
    text = raw.strip().replace("```json", "").replace("```", "")
    m = _JSON_RE.search(text)
    if m:
        return m.group(1).strip()
    # Last resort: a JSON object anywhere with a select_tool key.
    for candidate in re.findall(r"\{.*?\}", text, re.S):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and "select_tool" in obj:
                return str(obj["select_tool"]).strip()
        except json.JSONDecodeError:
            continue
    return PARSE_FAIL


class Selector:
    def __init__(self, client: LLMClient, temperature: float = 0.0, max_tokens: int = 512):
        self.client = client
        self.temperature = temperature
        # Reasoning models (e.g. gpt-oss) emit thinking tokens before the JSON, so a
        # small budget returns empty content — keep this generous.
        self.max_tokens = max_tokens

    def select(self, query: str, tools: list[dict]) -> str:
        """Return the chosen tool name, or :data:`PARSE_FAIL`. Retries once on failure."""
        prompt = build_selection_prompt(query, tools)
        raw = self.client.generate(prompt, temperature=self.temperature, max_tokens=self.max_tokens)
        name = parse_selection(raw)
        allowed = {t["name"].strip().casefold() for t in tools}
        if name == PARSE_FAIL or name.casefold() not in allowed:
            raw = self.client.generate(
                prompt + "\n\nReminder: output ONLY the JSON object, e.g. "
                '{"select_tool": "tool_name"}.',
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            name = parse_selection(raw)
        return name if name.casefold() in allowed else PARSE_FAIL
