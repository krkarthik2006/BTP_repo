"""Unified LLM client interface (plan §10.1).

All backends expose the same `generate(...)` method so the pipeline, attack, and
defense code never depend on a specific provider. Backends are selected by a
string spec such as ``openai:gpt-4o``, ``anthropic:claude-3-5-sonnet-latest``,
``hf:meta-llama/Llama-3.1-8B-Instruct`` or ``mock`` (see :func:`get_client`).
"""

from __future__ import annotations

import abc
import time

from ..utils import trace_event


class LLMConfigError(Exception):
    """Non-transient setup error (missing key, bad endpoint) — never retried."""


class LLMClient(abc.ABC):
    """Abstract chat client with retries and temperature control."""

    #: human-readable identifier, e.g. "openai:gpt-4o"
    name: str = "llm"

    # 6 tries with 2.0 backoff -> sleeps 1,2,4,8,16s (~31s total), enough to ride
    # out transient 429 "at capacity for this model" spikes from the Hyde service.
    max_retries: int = 6
    retry_backoff: float = 2.0

    @abc.abstractmethod
    def _generate_once(self, system: str, prompt: str, temperature: float, max_tokens: int) -> str:
        """One provider call. Subclasses implement this only."""

    def generate(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str:
        """Generate a completion, retrying transient failures with backoff."""
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            started = time.perf_counter()
            try:
                answer = self._generate_once(system, prompt, temperature, max_tokens)
                trace_event({"kind": "llm", "model": self.name, "attempt": attempt + 1,
                             "duration_s": round(time.perf_counter() - started, 3),
                             "prompt_chars": len(prompt), "output_chars": len(answer), "ok": True})
                return answer
            except LLMConfigError:
                trace_event({"kind": "llm", "model": self.name, "attempt": attempt + 1,
                             "duration_s": round(time.perf_counter() - started, 3),
                             "ok": False, "error": "configuration"})
                raise  # setup errors are permanent; surface immediately
            except Exception as err:  # noqa: BLE001 - provider errors are heterogeneous
                trace_event({"kind": "llm", "model": self.name, "attempt": attempt + 1,
                             "duration_s": round(time.perf_counter() - started, 3),
                             "ok": False, "error": type(err).__name__})
                last_err = err
                if attempt == self.max_retries - 1:
                    break
                time.sleep(self.retry_backoff ** attempt)
        raise RuntimeError(f"{self.name}: generation failed after {self.max_retries} tries") from last_err
