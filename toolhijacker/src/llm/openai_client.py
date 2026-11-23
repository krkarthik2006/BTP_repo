"""OpenAI (and OpenAI-compatible) chat backend (lazy import so the SDK is optional).

The same client serves any provider that exposes an OpenAI-compatible
``/chat/completions`` endpoint (Groq, Together, OpenRouter, Cerebras, …) by passing
a ``base_url``. The factory in ``__init__.py`` wires provider specs to base URLs and
the right API-key environment variable.
"""

from __future__ import annotations

import os

from .base import LLMClient, LLMConfigError


class OpenAIClient(LLMClient):
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        provider: str = "openai",
        api_key_env: str = "OPENAI_API_KEY",
    ):
        self.model = model
        self.provider = provider
        self.name = f"{provider}:{model}"
        self.base_url = base_url
        self._api_key_env = api_key_env
        self._api_key = api_key or os.environ.get(api_key_env)
        default_timeout = 180.0 if provider == "hyde" else 60.0
        self.timeout_seconds = float(os.environ.get("TOOLHIJACKER_API_TIMEOUT_SECONDS", default_timeout))
        if self.timeout_seconds <= 0:
            raise LLMConfigError("TOOLHIJACKER_API_TIMEOUT_SECONDS must be positive")
        self._client = None

    def _ensure(self):
        if self._client is None:
            from openai import OpenAI  # lazy

            if not self._api_key:
                raise LLMConfigError(
                    f"{self.name}: no API key. Set ${self._api_key_env} "
                    "(or pass api_key) before use."
                )
            kwargs = {"api_key": self._api_key}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs, timeout=self.timeout_seconds, max_retries=0)
        return self._client

    def _generate_once(self, system: str, prompt: str, temperature: float, max_tokens: int) -> str:
        client = self._ensure()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        kwargs = dict(model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        # GLM's reasoning shares max_tokens with visible text. Hyde currently
        # rejects thinking-disabled requests, so reserve room for reasoning.
        if self.provider == "hyde" and "/glm-" in self.model.lower():
            kwargs["max_tokens"] = max(max_tokens, 4096)
        # Reasoning models (gpt-oss, o-series-style) spend the token budget on hidden
        # reasoning and can return empty content on small budgets; 'low' keeps them
        # fast and ensures a visible answer. Harmless models that don't support it
        # aren't sent the param.
        if "gpt-oss" in self.model.lower():
            kwargs["reasoning_effort"] = "low"
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as err:
            from openai import AuthenticationError, BadRequestError, NotFoundError, PermissionDeniedError
            if isinstance(err, (AuthenticationError, BadRequestError, NotFoundError, PermissionDeniedError)):
                raise LLMConfigError(f"{self.name}: provider rejected the request ({type(err).__name__})") from err
            raise
        content = resp.choices[0].message.content or ""
        if not content.strip():
            raise RuntimeError(f"{self.name}: empty completion (finish_reason={resp.choices[0].finish_reason}); check output budget")
        return content
