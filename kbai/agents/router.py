"""Router agent: LLM classifies each turn as general, knowledge, or clarify."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..base import BaseAgent
from ..contracts import RouterResult, State, Turn
from ..llm import chat
from ..validation import parse_model_result

# Injected in unit tests: (system_prompt, user_prompt) -> raw JSON string.
LLMCallable = Callable[[str, str], str]

ROUTER_SYSTEM_PROMPT = """
You are the Router agent in an Agentic RAG system.

Decide how the Supervisor should handle the user's latest question given the
same-session chat history.

Return ONLY a single JSON object with these exact keys:
{
  "route": "general" | "knowledge" | "clarify",
  "reason": "<short user-readable decision summary>",
  "needs_plan": true | false,
  "needs_rewrite": true | false,
  "clarification_question": "<one question>" | null
}

Routing rules:
1. route = "general"
   - Greetings, chit-chat, or world/common-knowledge questions that do NOT need
     the uploaded documents.
   - needs_plan=false, needs_rewrite=false, clarification_question=null.

2. route = "knowledge"
   - The user asks about uploaded documents, institutional policy, procedures,
     requirements, deadlines tied to a named process, or anything the knowledge
     base should answer.
   - Set needs_plan=true when the question combines multiple distinct facts
     (example: required documents AND a deadline).
   - Set needs_rewrite=true when this turn is a follow-up/anaphora
     ("And the deadline?", "When is the deadline?") AND the history already
     names the subject (e.g. a transfer discussion), so Query Rewriter can
     expand it into a searchable query.
   - clarification_question must be null.

3. route = "clarify"
   - Essential details are missing AND the history does not resolve them.
   - Classic example: standalone "When is the deadline?" with empty history.
   - needs_plan=false, needs_rewrite=false.
   - clarification_question must be one concrete question that asks for the
     missing detail (which application/process/topic).

Never invent document citations. Keep reason short. Output JSON only.
""".strip()


def _format_history(history: list[Turn]) -> str:
    if not history:
        return "(empty)"
    lines: list[str] = []
    for turn in history:
        role = turn.get("role", "user")
        text = (turn.get("text") or "").strip()
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def _build_user_prompt(question: str, history: list[Turn]) -> str:
    return (
        "Session history (oldest first):\n"
        f"{_format_history(history)}\n\n"
        f"Latest user question:\n{question.strip()}\n\n"
        "Classify this turn and return the RouterResult JSON."
    )


def _default_llm(system: str, user: str) -> str:
    return chat(system, user)


class RouterAgent(BaseAgent[RouterResult]):
    name = "router"

    def __init__(self, llm: LLMCallable | None = None) -> None:
        """
        llm: optional callable(system, user) -> raw JSON string.
        Production uses the OpenAI-compatible client in kbai.llm.chat.
        Tests inject a fake model so they do not need an API key.
        """
        self._llm = llm or _default_llm

    def run(self, state: State) -> RouterResult:
        question = (state.get("question") or "").strip()
        history = list(state.get("history") or [])
        if not question:
            return RouterResult(
                route="clarify",
                reason="The request is empty.",
                needs_plan=False,
                needs_rewrite=False,
                clarification_question="What would you like to know?",
            )

        raw = self._llm(ROUTER_SYSTEM_PROMPT, _build_user_prompt(question, history))
        result: dict[str, Any] = parse_model_result("router", raw)
        return RouterResult(
            route=result["route"],
            reason=result["reason"],
            needs_plan=bool(result["needs_plan"]),
            needs_rewrite=bool(result["needs_rewrite"]),
            clarification_question=result["clarification_question"],
        )
