"""Router agent: classify a turn as general, knowledge, or clarify."""
from __future__ import annotations

import re

from ..base import BaseAgent
from ..contracts import RouterResult, State, Turn

# Greetings and chit-chat that never need the knowledge base.
_GREETING = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening))"
    r"[\s!.?]*$",
    re.I,
)

# Explicit general-knowledge cues (definitions, world knowledge).
_GENERAL_CUES = re.compile(
    r"\b("
    r"what (is|are|does|do)|define|definition|explain|meaning of|"
    r"in general|generally speaking|common knowledge|"
    r"how (do|does|can) (i|you|one|people)|"
    r"why (is|are|do|does)"
    r")\b",
    re.I,
)

# Cues that the user is asking about uploaded / institutional documents.
_KNOWLEDGE_CUES = re.compile(
    r"\b("
    r"document|documents|policy|policies|regulation|regulations|"
    r"transfer|deadline|application|form|forms|transcript|"
    r"requirement|requirements|submit|submission|upload|"
    r"knowledge base|uploaded|handbook|guide|manual|"
    r"procedure|procedures|rule|rules|according to|"
    r"from the (docs|documents|files|policy)|in the (docs|documents|files|policy)"
    r")\b",
    re.I,
)

# Follow-up / anaphoric forms that need prior turns to be searchable.
_FOLLOW_UP = re.compile(
    r"^\s*("
    r"and (the |what about |also )?.{0,40}\?|"
    r"(what|when|where|who|which|how) about .{0,40}\?|"
    r"(and )?the (deadline|date|documents?|forms?|requirements?)\??|"
    r"(when|what) is (the |that |it)\b.{0,30}\?"
    r")\s*$",
    re.I,
)

# Vague standalone asks that need a subject when history cannot supply one.
_AMBIGUOUS_STANDALONE = re.compile(
    r"^\s*("
    r"when is the deadline\??|"
    r"what (is|are) the (deadline|date|documents?|requirements?|forms?)\??|"
    r"which documents?\??|"
    r"what do i need\??|"
    r"when (is|do|does) (it|that)\b.{0,20}\?"
    r")\s*$",
    re.I,
)

# Markers that a request has multiple distinct information needs.
_COMPOUND_MARKERS = (
    re.compile(r"\band\b", re.I),
    re.compile(r"\bas well as\b", re.I),
    re.compile(r",\s*(then|also|plus)\b", re.I),
)

_MULTI_FACT = re.compile(
    r"\b("
    r"documents?|forms?|requirements?|transcript|"
    r"deadline|date|when|"
    r"fee|fees|cost|"
    r"eligibility|who can|"
    r"where|office|location"
    r")\b",
    re.I,
)

_HISTORY_SUBJECTS = re.compile(
    r"\b("
    r"transfer|application|enrol+ment|registration|"
    r"student card|housing|visa|scholarship|exam|course"
    r")\b",
    re.I,
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _history_text(history: list[Turn]) -> str:
    return " ".join(turn.get("text", "") for turn in history)


def _history_has_subject(history: list[Turn]) -> bool:
    return bool(_HISTORY_SUBJECTS.search(_history_text(history)))


def _is_greeting(question: str) -> bool:
    return bool(_GREETING.match(question))


def _looks_general(question: str) -> bool:
    if _is_greeting(question):
        return True
    # Explicit general framing wins over shared vocabulary like "deadline".
    if re.search(r"\b(in general|generally speaking|common knowledge)\b", question, re.I):
        return True
    if _KNOWLEDGE_CUES.search(question):
        return False
    # Short definitional / world-knowledge asks without policy cues.
    if _GENERAL_CUES.search(question) and len(question.split()) <= 18:
        return True
    return False


def _looks_compound(question: str) -> bool:
    facts = {m.group(1).lower() for m in _MULTI_FACT.finditer(question)}
    # Collapse near-synonyms into coarser buckets so "documents and forms" is one need.
    buckets: set[str] = set()
    for fact in facts:
        if fact in {"document", "documents", "form", "forms", "requirement",
                    "requirements", "transcript"}:
            buckets.add("docs")
        elif fact in {"deadline", "date", "when"}:
            buckets.add("deadline")
        elif fact in {"fee", "fees", "cost"}:
            buckets.add("cost")
        elif fact in {"eligibility"} or fact.startswith("who"):
            buckets.add("who")
        elif fact in {"where", "office", "location"}:
            buckets.add("where")
        else:
            buckets.add(fact)
    if len(buckets) >= 2 and any(marker.search(question) for marker in _COMPOUND_MARKERS):
        return True
    # Explicit two-part policy question from the shared example.
    if re.search(r"documents?.{0,40}deadline|deadline.{0,40}documents?", question, re.I):
        return True
    return False


def _is_follow_up(question: str) -> bool:
    return bool(_FOLLOW_UP.match(question)) or bool(_AMBIGUOUS_STANDALONE.match(question))


def _mentions_concrete_topic(question: str) -> bool:
    """True when the question already names a searchable subject beyond a bare ask."""
    stripped = _AMBIGUOUS_STANDALONE.sub("", question)
    stripped = re.sub(
        r"\b(the )?(deadline|date|documents?|requirements?|forms?|when|what|which|"
        r"is|are|do|i|need)\b",
        " ",
        stripped,
        flags=re.I,
    )
    return bool(_HISTORY_SUBJECTS.search(stripped) or _KNOWLEDGE_CUES.search(stripped))


def _needs_clarification(question: str, history: list[Turn]) -> bool:
    ambiguous = bool(_AMBIGUOUS_STANDALONE.match(question)) or (
        bool(re.search(r"\bthe (deadline|documents?|requirements?|forms?)\b", question, re.I))
        and not _mentions_concrete_topic(question)
    )
    if not ambiguous and not _is_follow_up(question):
        return False
    if _mentions_concrete_topic(question):
        return False
    return not _history_has_subject(history)


def _clarification_question(question: str) -> str:
    q = question.lower()
    if "deadline" in q or "when" in q:
        return "Which application or process are you asking the deadline for?"
    if "document" in q or "form" in q or "need" in q:
        return "Which application or process are you asking about?"
    return "Which topic or document set should I use to answer this?"


def _route_decision(question: str, history: list[Turn]) -> RouterResult:
    question = _normalize(question)

    if not question:
        return RouterResult(
            route="clarify",
            reason="The request is empty.",
            needs_plan=False,
            needs_rewrite=False,
            clarification_question="What would you like to know?",
        )

    if _needs_clarification(question, history):
        return RouterResult(
            route="clarify",
            reason="Essential context is missing and the session history does not resolve it.",
            needs_plan=False,
            needs_rewrite=False,
            clarification_question=_clarification_question(question),
        )

    if _looks_general(question):
        return RouterResult(
            route="general",
            reason="The request is a greeting or general-knowledge question, not a document lookup.",
            needs_plan=False,
            needs_rewrite=False,
            clarification_question=None,
        )

    # Knowledge path: policy / document questions, and resolvable follow-ups.
    needs_plan = _looks_compound(question)
    needs_rewrite = bool(history) and _is_follow_up(question) and _history_has_subject(history)

    if needs_rewrite:
        reason = "A follow-up that history can resolve into a searchable query."
    elif needs_plan:
        reason = "A document question with multiple information needs that should be planned."
    elif _KNOWLEDGE_CUES.search(question):
        reason = "The request asks about uploaded documents or institutional policy."
    else:
        reason = "Treat as a knowledge-base question so retrieval can attempt an answer."

    return RouterResult(
        route="knowledge",
        reason=reason,
        needs_plan=needs_plan,
        needs_rewrite=needs_rewrite,
        clarification_question=None,
    )


class RouterAgent(BaseAgent[RouterResult]):
    name = "router"

    def run(self, state: State) -> RouterResult:
        return _route_decision(state.get("question", ""), list(state.get("history") or []))
