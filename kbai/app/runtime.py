"""Application composition. Inject team services at this boundary."""
from dataclasses import dataclass
from pathlib import Path

from kbai.agents.generator import GeneratorAgent
from kbai.agents.grader import GraderAgent
from kbai.agents.planner import PlannerAgent
from kbai.agents.query_rewriter import QueryRewriterAgent
from kbai.agents.reranker import RerankerAgent
from kbai.agents.router import RouterAgent
from kbai.agents.verifier import VerifierAgent
from kbai.contracts import Settings
from kbai.services import EvalCase, EvalRow
from kbai.tools import ToolRegistry
from kbai.validation import validate
from .chat import Conversation


class SessionMemory:
    """Browser-session memory adapter until a persistent Memory provider is supplied."""
    def __init__(self):
        self.turns = {}

    def history(self, session_id):
        return list(self.turns.get(session_id, []))

    def append(self, session_id, turn):
        self.turns.setdefault(session_id, []).append(turn)

    def clear(self, session_id):
        self.turns.pop(session_id, None)


@dataclass
class Application:
    index: object
    memory: object
    chat: Conversation
    evaluator: object = None

    def evaluate(self, cases, settings):
        validate(list[EvalCase], cases)
        if not cases or len({case["case_id"] for case in cases}) != len(cases):
            raise ValueError("Provide cases with unique IDs.")
        if self.evaluator is None:
            raise ValueError("Connect the Member 8 evaluator to run a comparison.")
        rows = self.evaluator.run(cases, settings)
        validate(list[EvalRow], rows)
        expected = {(case["case_id"], mode) for case in cases for mode in
                    ("direct_llm", "traditional_rag", "agentic_rag")}
        if len(rows) != len(expected) or {(r["case_id"], r["mode"]) for r in rows} != expected:
            raise ValueError("Expected one result per case and comparison mode.")
        return rows

    def change_settings(self, previous, **changes):
        updated = dict(previous, **changes)
        validate(Settings, updated)
        if any(updated[k] != previous[k] for k in ("chunk_size", "overlap")):
            self.index.rebuild(updated)
        return updated


def create_application(index=None, memory=None, evaluator=None, workers=None):
    from kbai.agents.retriever import RetrieverAgent, register_search
    from kbai.indexing.store import LocalKnowledgeBase

    if index is None:
        index = LocalKnowledgeBase(Path(".local/index.sqlite3"))
    tools = ToolRegistry()
    register_search(tools, index)
    if workers is None:
        from kbai.agents import grader
        if hasattr(grader, "LLMBatchEvidenceEvaluator"):
            from kbai.llm import chat
            grading = GraderAgent(batch_evaluator=grader.LLMBatchEvidenceEvaluator(chat))
        else:
            grading = GraderAgent()
        agents = [RouterAgent(), PlannerAgent(), QueryRewriterAgent(), RerankerAgent(),
                  grading, GeneratorAgent(), VerifierAgent()]
        workers = {agent.name: agent for agent in agents}
    workers = {**workers, "retriever": RetrieverAgent(tools)}
    if memory is None:
        memory = SessionMemory()
    return Application(index, memory, Conversation(workers, memory, index), evaluator)
