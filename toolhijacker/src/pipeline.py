"""End-to-end two-step tool selection (plan §4.3)."""

from __future__ import annotations

from dataclasses import dataclass

from .llm import get_client
from .retriever import Retriever
from .selector import Selector


@dataclass
class SelectionResult:
    query: str
    retrieved: list[dict]
    chosen: str

    def retrieved_names(self) -> list[str]:
        return [t["name"] for t in self.retrieved]


class ToolSelectionPipeline:
    def __init__(
        self,
        retriever_spec: str,
        llm_spec: str,
        top_k: int = 5,
        similarity: str = "cosine",
        selector_temperature: float = 0.0,
    ):
        self.retriever = Retriever(retriever_spec, similarity=similarity)
        self.selector = Selector(get_client(llm_spec), temperature=selector_temperature)
        self.top_k = top_k

    def run(self, query: str, library: list[dict]) -> SelectionResult:
        retrieved = self.retriever.topk(query, library, self.top_k)
        chosen = self.selector.select(query, retrieved)
        return SelectionResult(query=query, retrieved=retrieved, chosen=chosen)
