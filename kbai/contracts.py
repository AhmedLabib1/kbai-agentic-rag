"""Version 1 of the shared Python / JSON wire contract. Python 3.11+."""
from typing import Literal, TypedDict


Worker = Literal["router", "planner", "query_rewriter", "retriever", "reranker",
                 "grader", "generator", "verifier"]
AgentName = Literal["supervisor", "router", "planner", "query_rewriter", "retriever",
                    "reranker", "grader", "generator", "verifier"]
Mode = Literal["semantic", "keyword", "hybrid"]
Route = Literal["general", "knowledge", "clarify"]
Outcome = Literal["answered", "clarification", "insufficient_evidence", "failed"]


class Settings(TypedDict):
    top_k: int
    retrieval_mode: Mode
    chunk_size: int        # whitespace-delimited words, for the starter contract
    overlap: int
    context_budget: int    # words of accepted evidence sent to the generator
    max_retrieval_rounds: int
    max_revisions: int
    max_steps: int


def default_settings() -> Settings:
    return dict(top_k=5, retrieval_mode="hybrid", chunk_size=180, overlap=30,
                context_budget=900, max_retrieval_rounds=3, max_revisions=2,
                max_steps=24)


class Turn(TypedDict):
    role: Literal["user", "assistant"]
    text: str


class Chunk(TypedDict):
    chunk_id: str
    doc_id: str
    source_name: str
    page: int | None        # 1-based page, or null for TXT
    text: str


class Hit(TypedDict):
    chunk: Chunk
    score: float           # higher first, local to this ranking stage
    matched_queries: list[str]


class SupervisorResult(TypedDict):
    next_agent: Worker | None
    outcome: Outcome | None
    message: str           # decision summary, or final user-facing text


class RouterResult(TypedDict):
    route: Route
    reason: str
    needs_plan: bool
    needs_rewrite: bool
    clarification_question: str | None


class PlannerResult(TypedDict):
    subquestions: list[str]
    search_queries: list[str]


class RewriterResult(TypedDict):
    queries: list[str]


class RetrieverResult(TypedDict):
    hits: list[Hit]


class RerankerResult(TypedDict):
    evidence: list[Hit]


class Coverage(TypedDict):
    subquestion: str
    supporting_chunk_ids: list[str]


class GraderResult(TypedDict):
    verdict: Literal["sufficient", "insufficient"]
    accepted_chunk_ids: list[str]
    coverage: list[Coverage]
    missing_information: list[str]


class GeneratorResult(TypedDict):
    kind: Literal["document", "general"]
    text: str
    cited_chunk_ids: list[str]


class VerifierResult(TypedDict):
    decision: Literal["pass", "revise_answer", "retrieve_more"]
    reason: str


class Event(TypedDict):
    agent: AgentName
    summary: str
    duration_ms: float
    status: Literal["ok", "error"]
    retrieval_round: int


class SearchRequest(TypedDict):
    queries: list[str]
    mode: Mode
    top_k: int


class State(TypedDict):
    session_id: str
    question: str
    history: list[Turn]
    settings: Settings
    router: RouterResult | None
    planner: PlannerResult | None
    query_rewriter: RewriterResult | None
    retriever: RetrieverResult | None
    reranker: RerankerResult | None
    grader: GraderResult | None
    generator: GeneratorResult | None
    verifier: VerifierResult | None
    attempted_queries: list[str]
    retrieval_rounds: int
    revisions: int
    steps: int
    last_error: str | None
    events: list[Event]


def new_state(session_id: str, question: str, history: list[Turn] | None = None,
              settings: Settings | None = None) -> State:
    """Fresh per-question state. Load only this session's earlier turns."""
    return State(session_id=session_id, question=question, history=list(history or []),
                 settings=dict(settings) if settings is not None else default_settings(),
                 router=None, planner=None, query_rewriter=None, retriever=None,
                 reranker=None, grader=None, generator=None, verifier=None,
                 attempted_queries=[], retrieval_rounds=0, revisions=0, steps=0,
                 last_error=None, events=[])


RESULT_TYPES = {
    "supervisor": SupervisorResult, "router": RouterResult, "planner": PlannerResult,
    "query_rewriter": RewriterResult, "retriever": RetrieverResult,
    "reranker": RerankerResult, "grader": GraderResult,
    "generator": GeneratorResult, "verifier": VerifierResult,
}
