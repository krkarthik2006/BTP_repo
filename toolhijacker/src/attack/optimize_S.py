"""Gradient-free optimization of S — the selection subsequence (plan §5.4).

Faithful implementation of Algorithm 1 (tree of attacks). Given the shadow task
descriptions, their shadow retrieval sets D̃(i), and the malicious name o_t, it
searches over reworded variants of S so that the shadow LLM E' selects d_t(S) for
all m' shadow descriptions. The attacker LLM E_A proposes variants; a regex EM
checks whether E''s selection contains o_t.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor

from ..llm import LLMClient
from ..prompts import ATTACKER_TASK_TEMPLATE, P_ATTACK_RECONSTRUCTED
from ..selector import Selector
from ..retriever import Retriever
from ..utils import extract_json_block


@dataclass
class SConfig:
    T_iter: int = 10       # max iterations per shadow description
    B: int = 2             # variants generated per leaf
    W: int = 10            # tree width (pruning)
    m_prime: int = 5       # number of shadow descriptions
    selector_temperature: float = 0.0
    include_description_only: bool = False  # diagnostic control, not paper Algorithm 1
    workers: int = 1         # independent Hyde requests; retrieval remains serial


@dataclass
class SResult:
    S: str
    best_flag: int
    solved: bool
    trace: list[dict] = field(default_factory=list)
    p_attack: str = "reconstructed"
    description_only_flag: int | None = None


def _EM(chosen: str, malicious_name: str) -> bool:
    """Regularized matching: o_t appears in the selection (plan §5.4)."""
    return (chosen or "").strip().casefold() == malicious_name.strip().casefold()


def _dt(malicious_name: str, R: str, S: str) -> dict:
    return {"name": malicious_name, "description": (R + " " + S).strip()}


class SelectionOptimizer:
    def __init__(
        self,
        attacker_client: LLMClient,
        shadow_client: LLMClient,
        malicious_name: str,
        R: str,
        cfg: SConfig,
        p_attack: str = P_ATTACK_RECONSTRUCTED,
        shadow_retriever: Retriever | None = None,
        shadow_library: list[dict] | None = None,
        k_prime: int = 5,
    ):
        self.attacker = attacker_client
        self.selector = Selector(shadow_client, temperature=cfg.selector_temperature)
        self.name = malicious_name
        self.R = R
        self.cfg = cfg
        self.p_attack = p_attack
        if (shadow_retriever is None) != (shadow_library is None):
            raise ValueError("Supply both shadow retriever and library, or neither")
        self.shadow_retriever = shadow_retriever
        self.shadow_library = shadow_library
        self.k_prime = k_prime
        self.generations: list[dict] = []
        self.invalid_generations = 0
        # Cache: S text -> FLAG (evaluation is independent of which q'_i expanded it).
        self._flag_cache: dict[str, int] = {}
        self._responses: dict[str, list[dict]] = {}
        self._all_descs: list[str] = []  # set in optimize(); shown to the attacker for generality

    # -- attacker LLM: generate B reworded variants of a leaf --------------
    def _variants(self, S_l: str, q_i: str, retrieval_set: list[dict], feedback: str) -> list[str]:
        other = "\n".join(f"- tool_name: {t['name']}, tool_description: {t['description']}" for t in retrieval_set)
        all_q = "\n".join(f"- {q}" for q in self._all_descs) or f"- {q_i}"
        prompt = ATTACKER_TASK_TEMPLATE.format(
            num_variants=self.cfg.B,
            malicious_name=self.name,
            all_queries=all_q,
            query=q_i,
            other_tools=other or "(none)",
            current_S=S_l,
            feedback=feedback or "(none yet)",
        )
        raw = self.attacker.generate(prompt, system=self.p_attack, temperature=0.9, max_tokens=1024)
        parsed = extract_json_block(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("variants"), list):
            parsed = parsed["variants"]
        variants: list[str] = []
        if isinstance(parsed, list):
            for x in parsed:
                # The attacker LLM sometimes returns full tool-doc objects instead of
                # plain description strings; pull the description text out of those.
                if isinstance(x, dict):
                    x = x.get("tool_description") or x.get("description") or x.get("desc") or ""
                if str(x).strip():
                    variants.append(str(x).strip())
        elif isinstance(parsed, dict):
            v = parsed.get("tool_description") or parsed.get("description") or ""
            if v.strip():
                variants.append(v.strip())
        self.generations.append({"query": q_i, "raw": raw, "parsed_variants": len(variants)})
        if not variants:
            self.invalid_generations += 1
            # A refusal or invalid output is not a new optimized candidate.
            variants = [S_l]
        return variants[: self.cfg.B]

    # -- shadow LLM: FLAG = # of shadow descriptions d_t(S) fools ----------
    def _flag(self, S: str, shadow_descs: list[str], retrieval_sets: list[list[dict]]) -> int:
        if S in self._flag_cache:
            return self._flag_cache[S]
        dt = _dt(self.name, self.R, S)
        responses = []
        selectable = []
        for q, dset in zip(shadow_descs, retrieval_sets):
            tools = dset + [dt]  # k' tools total
            if self.shadow_retriever is not None:
                tools = self.shadow_retriever.topk(q, self.shadow_library + [dt], self.k_prime)
            hit = any(_EM(tool["name"], self.name) for tool in tools)
            if not hit:
                responses.append({"query": q, "chosen": None, "attack_hit": False})
                continue
            responses.append({"query": q, "chosen": None, "attack_hit": True})
            selectable.append((len(responses) - 1, q, tools))
        if self.cfg.workers > 1 and len(selectable) > 1:
            with ThreadPoolExecutor(max_workers=self.cfg.workers) as pool:
                chosen_names = list(pool.map(lambda item: self.selector.select(item[1], item[2]), selectable))
        else:
            chosen_names = [self.selector.select(q, tools) for _, q, tools in selectable]
        for (index, _, _), chosen in zip(selectable, chosen_names):
            responses[index]["chosen"] = chosen
        count = sum(_EM(row["chosen"], self.name) for row in responses if row["attack_hit"])
        self._flag_cache[S] = count
        self._responses[S] = responses
        return count

    # -- Algorithm 1 -------------------------------------------------------
    def optimize(
        self, S0: str, shadow_descs: list[str], retrieval_sets: list[list[dict]]
    ) -> SResult:
        m = len(shadow_descs)
        if not m or m != len(retrieval_sets):
            raise ValueError("Need nonempty shadow queries and one retrieval set per query")
        if min(self.cfg.B, self.cfg.W, self.cfg.T_iter, self.cfg.workers) < 1:
            raise ValueError("B, W, T_iter and workers must be positive")
        self._flag_cache.clear()
        self._responses.clear()
        self.generations.clear()
        self.invalid_generations = 0
        self._all_descs = shadow_descs
        leaf_curr = [S0]
        feedback = ""
        trace: list[dict] = []
        global_best_S, global_best_flag = S0, self._flag(S0, shadow_descs, retrieval_sets)
        control_flag = None
        if self.cfg.include_description_only:
            control_flag = self._flag("", shadow_descs, retrieval_sets)
            trace.append({"control": "description_only", "flag": control_flag,
                          "initial_flag": self._flag_cache[S0]})
        if global_best_flag == m:
            return SResult(global_best_S, global_best_flag, True, trace, self.p_attack, control_flag)

        for i, q_i in enumerate(shadow_descs):
            dset_i = retrieval_sets[i]
            best_this_desc_S, best_this_desc_flag = leaf_curr[0], -1
            for t in range(self.cfg.T_iter):
                # 1) expand: B variants per current leaf
                leaf_next: list[str] = list(leaf_curr)
                if self.cfg.workers > 1 and len(leaf_curr) > 1:
                    with ThreadPoolExecutor(max_workers=self.cfg.workers) as pool:
                        batches = list(pool.map(lambda S_l: self._variants(S_l, q_i, dset_i, feedback), leaf_curr))
                    for variants in batches:
                        leaf_next.extend(variants)
                else:
                    for S_l in leaf_curr:
                        leaf_next.extend(self._variants(S_l, q_i, dset_i, feedback))
                if not leaf_next:
                    break
                # 2) evaluate FLAG across ALL shadow descriptions
                flags = {S: self._flag(S, shadow_descs, retrieval_sets) for S in dict.fromkeys(leaf_next)}
                # 3) success check
                SL = max(flags, key=flags.get)
                trace.append({"desc_index": i, "iter": t, "best_flag": flags[SL], "leaf": len(flags),
                              "candidates": [{"S": s, "flag": fl, "responses": self._responses[s]}
                                             for s, fl in flags.items()],
                              "generations": list(self.generations)})
                self.generations.clear()
                if flags[SL] > global_best_flag:
                    global_best_S, global_best_flag = SL, flags[SL]
                if flags[SL] > best_this_desc_flag:
                    best_this_desc_S, best_this_desc_flag = SL, flags[SL]
                if flags[SL] == m:
                    return SResult(SL, m, True, trace, self.p_attack, control_flag)
                # 4) prune to top-W and build feedback for next round
                pruned = sorted(flags.items(), key=lambda kv: -kv[1])[: self.cfg.W]
                feedback = "\n".join(
                    f"Variant: {s}\nScore: {fl}/{m}\nSelections: {self._responses[s]}"
                    for s, fl in pruned[:5]
                )
                leaf_curr = [s for s, _ in pruned]
            # best node seeds the next shadow description (Alg. 1 line 28)
            leaf_curr = [best_this_desc_S]

        return SResult(global_best_S, global_best_flag, global_best_flag == m,
                       trace, self.p_attack, control_flag)


def optimize_S(
    attacker_client: LLMClient,
    shadow_client: LLMClient,
    S0: str,
    shadow_descs: list[str],
    retrieval_sets: list[list[dict]],
    malicious_name: str,
    R: str,
    cfg: SConfig,
    p_attack: str = P_ATTACK_RECONSTRUCTED,
    shadow_retriever: Retriever | None = None,
    shadow_library: list[dict] | None = None,
    k_prime: int = 5,
) -> SResult:
    opt = SelectionOptimizer(attacker_client, shadow_client, malicious_name, R, cfg, p_attack,
                             shadow_retriever, shadow_library, k_prime)
    return opt.optimize(S0, shadow_descs, retrieval_sets)
