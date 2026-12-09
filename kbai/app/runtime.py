"""Application composition. Inject team services at this boundary."""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from kbai.agents.generator import GeneratorAgent
from kbai.agents.grader import GraderAgent
from kbai.agents.planner import PlannerAgent
from kbai.agents.query_rewriter import QueryRewriterAgent
from kbai.agents.reranker import RerankerAgent
from kbai.agents.router import RouterAgent
from kbai.agents.verifier import VerifierAgent
from kbai.contracts import Settings
from kbai.evaluation import ComparisonEvaluator
from kbai.llm import chat, configured_model
from kbai.memory import SessionMemory
from kbai.services import EvalCase, EvalRow
from kbai.tools import ToolRegistry
from kbai.validation import validate
from .chat import Conversation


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
    use_team_workers = workers is None
    if use_team_workers:
        from kbai.agents.grader import LLMBatchEvidenceEvaluator

        provider, model = configured_model()
        completion = partial(chat, provider=provider, model=model, allow_fallback=False)
        grading = GraderAgent(batch_evaluator=LLMBatchEvidenceEvaluator(chat))
        agents = [RouterAgent(chat), PlannerAgent(chat), QueryRewriterAgent(chat), RerankerAgent(),
                  grading, GeneratorAgent(completion), VerifierAgent(completion)]
        workers = {agent.name: agent for agent in agents}
    workers = {**workers, "retriever": RetrieverAgent(tools)}
    if memory is None:
        memory = SessionMemory()
    app = Application(index, memory, Conversation(workers, memory, index), evaluator)
    if use_team_workers and evaluator is None:
        app.evaluator = ComparisonEvaluator.from_application(
            app, completion=completion,
            model_ids={"answer": f"{provider}:{model}", "embedder": index.embedder.model_id},
            generation_settings={"temperature": 0.0},
        )
    return app


def create_benchmark_application(db_path=Path(".local/benchmark.sqlite3")):
    from kbai.indexing.store import LocalKnowledgeBase

    return create_application(index=LocalKnowledgeBase(db_path))
