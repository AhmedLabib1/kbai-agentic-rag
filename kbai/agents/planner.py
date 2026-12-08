"""Planner agent: split a knowledge question into subquestions and search queries."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..base import BaseAgent
from ..contracts import PlannerResult, State, Turn
from ..llm import chat
from ..validation import parse_model_result

LLMCallable = Callable[[str, str], str]

PLANNER_SYSTEM_PROMPT = """
You are the Planner agent in an Agentic RAG system.

Given the user's latest question, same-session history, and optional Router hints,
produce a retrieval plan the Retriever can execute.

Return ONLY a single JSON object with these exact keys:
{
  "subquestions": ["<information need 1>", "..."],
  "search_queries": ["<focused search query 1>", "..."]
}

Rules:
1. Compound questions (multiple distinct facts) MUST be split.
   Example question:
     "Which documents do I need to transfer, and when is the deadline?"
   Example plan:
     subquestions: [
       "Which documents are required for transfer?",
       "What is the transfer deadline?"
     ]
     search_queries: [
       "transfer application documents",
       "transfer deadline"
     ]

2. Simple questions keep ONE subquestion (usually the question itself, clarified
   with history if needed) and ONE focused search query.

3. Use session history to resolve pronouns / short references when building
   subquestions and queries (e.g. transfer context). Do not invent facts that
   are not implied by the question or history.

4. search_queries must be short, searchable phrases (not full chat sentences).
   Align them with the subquestions; typically one query per subquestion.

5. Do not return citations. Output JSON only.
""".strip()


def _format_history(history: list[Turn]) -> str:
    if not history:
        return "(empty)"
    return "\n".join(
        f"{turn.get('role', 'user')}: {(turn.get('text') or '').strip()}"
        for turn in history
    )


def _build_user_prompt(state: State) -> str:
    router = state.get("router") or {}
    history = list(state.get("history") or [])
    question = (state.get("question") or "").strip()
    return (
        "Session history (oldest first):\n"
        f"{_format_history(history)}\n\n"
        f"Latest user question:\n{question}\n\n"
        "Router hints (may be null/partial):\n"
        f"  route={router.get('route')!r}\n"
        f"  needs_plan={router.get('needs_plan')!r}\n"
        f"  needs_rewrite={router.get('needs_rewrite')!r}\n"
        f"  reason={router.get('reason')!r}\n\n"
        "Build the PlannerResult JSON now."
    )


def _default_llm(system: str, user: str) -> str:
    return chat(system, user)


def _normalize_list(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    out: list[str] = []
    for item in values:
        text = str(item).strip()
        if text and text not in out:
            out.append(text)
    return out


class PlannerAgent(BaseAgent[PlannerResult]):
    name = "planner"

    def __init__(self, llm: LLMCallable | None = None) -> None:
        """
        llm: optional callable(system, user) -> raw JSON string.
        Production uses kbai.llm.chat (Gemini by default).
        Tests inject a fake model so they do not need an API key.
        """
        self._llm = llm or _default_llm

    def run(self, state: State) -> PlannerResult:
        question = (state.get("question") or "").strip()
        if not question:
            return PlannerResult(subquestions=[], search_queries=[])

        raw = self._llm(PLANNER_SYSTEM_PROMPT, _build_user_prompt(state))
        result: dict[str, Any] = parse_model_result("planner", raw)
        subquestions = _normalize_list(result.get("subquestions"))
        search_queries = _normalize_list(result.get("search_queries"))

        # Guarantees a usable minimal plan if the model returns empty arrays.
        if not subquestions:
            subquestions = [question]
        if not search_queries:
            search_queries = [question]

        return PlannerResult(subquestions=subquestions, search_queries=search_queries)
