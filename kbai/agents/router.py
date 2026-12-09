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
   - Greetings, chit-chat, opinions, tutoring, or world/common-knowledge that do
     NOT need the uploaded / institutional documents.
   - needs_plan=false, needs_rewrite=false, clarification_question=null.

2. route = "knowledge"
   - The user asks about uploaded documents, handbooks, regulations, policies,
     procedures, eligibility, fees, forms, requirements, deadlines for a named
     process, or any fact that should come from the knowledge base.
   - Set needs_plan=true when ONE message asks for two or more distinct facts
     (documents+deadline, fees+eligibility, where+how, etc.). Topic can be any
     process, not only transfers.
   - Set needs_rewrite=true for follow-ups / anaphora ("And the deadline?",
     "What about the fee?", "When is it due?") WHEN history already names the
     subject clearly enough to rewrite into a search query.
   - clarification_question must be null.

3. route = "clarify"
   - Essential details are missing AND history does not resolve them.
   - Examples with empty history: "When is the deadline?", "What documents do I
     need?", "How much does it cost?" with no named process/topic.
   - needs_plan=false, needs_rewrite=false.
   - clarification_question must ask for the missing process/topic.

Important:
- Do not overfit to one example topic. Apply the same rules to housing, exams,
  visas, scholarships, enrollment, course registration, etc.
- Unrelated prior chit-chat (e.g. marketing advice) is NOT enough subject
  context for a bare "deadline/documents/fee" follow-up; choose clarify.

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
