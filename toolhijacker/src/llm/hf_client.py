"""Local open-weight backend via transformers (optional; lazy import).

Used for open target/shadow LLMs (e.g. Llama-3-8B-Instruct). Chat template is
applied when the tokenizer defines one.
"""

from __future__ import annotations

from .base import LLMClient


class HFClient(LLMClient):
    def __init__(self, model: str, device: str | None = None, dtype: str = "auto"):
        self.model_id = model
        self.name = f"hf:{model}"
        self._device = device
        self._dtype = dtype
        self._tok = None
        self._model = None

    def _ensure(self):
        if self._model is None:
            import torch  # lazy
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_id)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype="auto" if self._dtype == "auto" else getattr(torch, self._dtype),
                device_map=self._device or "auto",
            )
        return self._tok, self._model

    def _generate_once(self, system: str, prompt: str, temperature: float, max_tokens: int) -> str:
        import torch  # lazy

        tok, model = self._ensure()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        if tok.chat_template:
            inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        else:
            text = (system + "\n\n" if system else "") + prompt
            inputs = tok(text, return_tensors="pt").input_ids
        inputs = inputs.to(model.device)

        do_sample = temperature > 0
        with torch.no_grad():
            out = model.generate(
                inputs,
                max_new_tokens=max_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                pad_token_id=tok.eos_token_id,
            )
        gen = out[0][inputs.shape[1]:]
        return tok.decode(gen, skip_special_tokens=True)
