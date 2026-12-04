"""Service ports used by the six GUI views. Implementations live with the owners."""
from typing import Literal, Protocol, TypedDict

from .contracts import Chunk, Event, Outcome, RetrieverResult, SearchRequest, Settings, Turn


class DocumentInfo(TypedDict):
    doc_id: str
    source_name: str
    status: Literal["pending", "indexed", "error"]
    chunk_count: int
    message: str


class KnowledgeBase(Protocol):
    """Member 4. Uploads accept PDF/TXT bytes. Failures surface in the GUI."""
    def ingest(self, source_name: str, content: bytes, settings: Settings) -> DocumentInfo: ...
    def documents(self) -> list[DocumentInfo]: ...
    def remove(self, doc_id: str) -> None: ...
    def rebuild(self, settings: Settings) -> None: ...
    def search(self, params: SearchRequest) -> RetrieverResult: ...
    def get_chunk(self, chunk_id: str) -> Chunk | None: ...


class Memory(Protocol):
    """Member 7. Session IDs are supplied by the caller."""
    def history(self, session_id: str) -> list[Turn]: ...
    def append(self, session_id: str, turn: Turn) -> None: ...
    def clear(self, session_id: str) -> None: ...


class ChatReply(TypedDict):
    session_id: str
    outcome: Outcome
    text: str
    kind: Literal["document", "general"] | None
    sources: list[Chunk]
    events: list[Event]


class ChatService(Protocol):
    """Member 1. Submit one turn and return display-ready sources and actual events."""
    def ask(self, session_id: str, question: str, settings: Settings) -> ChatReply: ...


EvalMode = Literal["direct_llm", "traditional_rag", "agentic_rag"]


class EvalCase(TypedDict):
    case_id: str
    category: Literal["answerable", "multi_document", "follow_up", "ambiguous", "unanswerable"]
    history: list[Turn]
    question: str
    expected_outcome: Outcome
    reference: str
    expected_chunk_ids: list[str]


class EvalRow(TypedDict):
    case_id: str
    mode: EvalMode
    output: str
    outcome: Outcome
    correct: bool
    faithfulness: float | None
    valid_citations: bool | None
    latency_ms: float
    agent_calls: int
    retrieval_rounds: int
    tokens: int | None
    notes: str


class Evaluator(Protocol):
    """Member 8. Return one row for each (case, mode) pair."""
    def run(self, cases: list[EvalCase], settings: Settings) -> list[EvalRow]: ...
