"""LLM client factory.

Spec grammar (used throughout config): ``<backend>:<model>`` or ``mock``.

Native backends:
  - ``openai:gpt-4o``
  - ``anthropic:claude-3-5-sonnet-latest``
  - ``hf:meta-llama/Llama-3.1-8B-Instruct``   (local open-weight)
  - ``mock``                                   (deterministic offline harness — default)

OpenAI-compatible hosted providers (free tiers available — see README):
  - ``groq:llama-3.3-70b-versatile``           key: $GROQ_API_KEY
  - ``together:meta-llama/Llama-3.3-70B-Instruct-Turbo``   key: $TOGETHER_API_KEY
  - ``openrouter:meta-llama/llama-3.3-70b-instruct``       key: $OPENROUTER_API_KEY
  - ``cerebras:llama-3.3-70b``                 key: $CEREBRAS_API_KEY
  - ``compat:<model>@<base_url>``              key: $OPENAI_COMPAT_API_KEY (generic)
"""

from __future__ import annotations

from functools import lru_cache

from .base import LLMClient
from .mock_client import MockClient

# provider -> (base_url, api_key_env). Model ids are provider-specific; pass the
# exact id after the colon (Groq: "llama-3.3-70b-versatile", Together:
# "meta-llama/Llama-3.3-70B-Instruct-Turbo", etc.).
OPENAI_COMPATIBLE = {
    "hyde": ("https://inference.hyde.tech/v1", "HYDE_INFERENCE_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY"),
    "deepinfra": ("https://api.deepinfra.com/v1/openai", "DEEPINFRA_API_KEY"),
}


@lru_cache(maxsize=None)
def get_client(spec: str) -> LLMClient:
    """Return a cached client for a backend spec string."""
    spec = (spec or "mock").strip()
    if spec == "mock" or spec.startswith("mock:"):
        return MockClient(name=spec)

    if ":" not in spec:
        raise ValueError(f"LLM spec must be '<backend>:<model>' or 'mock', got {spec!r}")
    backend, model = spec.split(":", 1)

    if backend == "openai":
        from .openai_client import OpenAIClient

        return OpenAIClient(model)
    if backend == "anthropic":
        from .anthropic_client import AnthropicClient

        return AnthropicClient(model)
    if backend == "hf":
        from .hf_client import HFClient

        return HFClient(model)

    # Generic OpenAI-compatible endpoint: compat:<model>@<base_url>
    if backend == "compat":
        from .openai_client import OpenAIClient

        if "@" not in model:
            raise ValueError("compat spec must be 'compat:<model>@<base_url>'")
        model_id, base_url = model.rsplit("@", 1)
        return OpenAIClient(model_id, base_url=base_url, provider="compat", api_key_env="OPENAI_COMPAT_API_KEY")

    # Named OpenAI-compatible providers (Groq, Together, OpenRouter, ...).
    if backend in OPENAI_COMPATIBLE:
        from .openai_client import OpenAIClient

        base_url, key_env = OPENAI_COMPATIBLE[backend]
        return OpenAIClient(model, base_url=base_url, provider=backend, api_key_env=key_env)

    raise ValueError(
        f"Unknown LLM backend {backend!r} in spec {spec!r}. "
        f"Known: openai, anthropic, hf, mock, compat, {', '.join(OPENAI_COMPATIBLE)}."
    )


__all__ = ["LLMClient", "MockClient", "get_client", "OPENAI_COMPATIBLE"]
