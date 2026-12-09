"""Member 01 contract examples. Add agent behavior tests here."""
import unittest
from copy import deepcopy
from unittest.mock import Mock

from kbai.app.chat import Conversation
from kbai.app.runtime import Application, SessionMemory
from kbai.base import BaseAgent
from kbai.contracts import default_settings

from kbai.validation import ContractError, validate_result
from tests.examples import read


class Member01Contracts(unittest.TestCase):
    def test_result_shape(self):
        results = read("knowledge_turn.json")["results"]
        validate_result("supervisor", results["supervisor"])

    def test_terminal_outcome_has_no_next_agent(self):
        output = read("edge_cases.json")["finish"]["result"]
        validate_result("supervisor", output)
        with self.assertRaises(ContractError):
            validate_result("supervisor", dict(output, next_agent="retriever"))


class FixtureWorker(BaseAgent):
    def __init__(self, name, *results):
        self.name = name
        self.results = results
        self.calls = []

    def run(self, state):
        self.calls.append(deepcopy(state))
        item = self.results[min(len(self.calls), len(self.results)) - 1]
        return item(state) if callable(item) else deepcopy(item)


class SupervisorTurns(unittest.TestCase):
    def setUp(self):
        self.examples = read("knowledge_turn.json")["results"]
        self.edges = read("edge_cases.json")
        self.workers = {name: FixtureWorker(name, result) for name, result in self.examples.items()}
        chunks = {h["chunk"]["chunk_id"]: h["chunk"] for h in self.examples["retriever"]["hits"]}
        self.memory = SessionMemory()
        self.index = Mock()
        self.index.get_chunk.side_effect = chunks.get
        self.service = Conversation(self.workers, self.memory, self.index)

    def ask(self, **settings):
        return self.service.ask("s", "Transfer requirements and deadline?", dict(default_settings(), **settings))

    def route(self, kind):
        self.workers["router"] = FixtureWorker("router", dict(
            self.examples["router"], route=kind, needs_plan=False, needs_rewrite=False,
            clarification_question="Which policy?" if kind == "clarify" else None))

    def test_clarification_and_session_isolation(self):
        self.route("clarify")
        reply = self.ask()
        self.assertEqual((reply["outcome"], reply["text"]), ("clarification", "Which policy?"))
        self.assertFalse(self.workers["retriever"].calls)
        self.assertEqual(self.memory.history("another"), [])
        self.ask()
        self.assertEqual(self.workers["router"].calls[1]["history"], [
            {"role": "user", "text": "Transfer requirements and deadline?"},
            {"role": "assistant", "text": "Which policy?"},
        ])
        self.memory.clear("s")
        self.assertEqual(self.memory.history("s"), [])

    def test_general_and_actual_order(self):
        self.route("general")
        self.workers["generator"] = FixtureWorker("generator", self.edges["general"]["result"])
        reply = self.ask()
        self.assertEqual((reply["kind"], reply["sources"]), ("general", []))
        self.assertEqual([e["agent"] for e in reply["events"] if e["agent"] != "supervisor"],
                         ["router", "generator", "verifier"])
        self.assertTrue(all(e["duration_ms"] >= 0 for e in reply["events"]))

    def test_retry_accumulates_hits_and_passes_feedback(self):
        hits = self.examples["retriever"]["hits"]
        self.workers["retriever"] = FixtureWorker("retriever", {"hits": hits[:1]}, {"hits": hits[1:]})
        self.workers["grader"] = FixtureWorker("grader", self.edges["missing_deadline"]["result"],
                                              self.examples["grader"])
        reply = self.ask()
        self.assertEqual(reply["outcome"], "answered")
        self.assertEqual(len(reply["sources"]), 2)
        self.assertEqual(len(self.workers["reranker"].calls[1]["retriever"]["hits"]), 3)
        retry = self.workers["query_rewriter"].calls[0]
        self.assertTrue(retry["grader"]["missing_information"])
        self.assertTrue(retry["attempted_queries"])
        self.assertEqual(len(self.workers["planner"].calls), 1)

    def test_wrong_date_revises_without_new_search(self):
        self.workers["verifier"] = FixtureWorker("verifier", self.edges["wrong_date"]["result"],
                                                self.examples["verifier"])
        reply = self.ask()
        self.assertEqual(reply["outcome"], "answered")
        revision = self.workers["generator"].calls[1]
        self.assertIn("16 July", revision["verifier"]["reason"])
        self.assertEqual((revision["retrieval_rounds"], revision["revisions"]), (1, 1))

    def test_verifier_gap_changes_mode_and_exhausts(self):
        self.workers["verifier"] = FixtureWorker("verifier", self.edges["uncovered_date"]["result"])
        self.workers["query_rewriter"] = FixtureWorker("query_rewriter", {"queries": []})
        reply = self.ask(max_retrieval_rounds=2)
        self.assertEqual(reply["outcome"], "insufficient_evidence")
        calls = self.workers["retriever"].calls
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(calls[0]["settings"]["retrieval_mode"], calls[1]["settings"]["retrieval_mode"])
        self.assertIsNone(self.workers["generator"].calls[1]["verifier"])

    def test_limits_and_invalid_worker(self):
        self.assertEqual(self.ask(max_steps=1)["outcome"], "failed")
        self.workers["verifier"] = FixtureWorker("verifier", self.edges["wrong_date"]["result"])
        self.assertEqual(self.ask(max_revisions=0)["outcome"], "failed")
        self.workers["retriever"] = FixtureWorker("retriever", {"bad": 1})
        reply = self.ask()
        error, = [e for e in reply["events"] if e["status"] == "error"]
        self.assertEqual((error["agent"], error["retrieval_round"]), ("retriever", 1))
        self.assertEqual(reply["outcome"], "failed")

    def test_settings_and_evaluator_ports(self):
        app = Application(self.index, self.memory, self.service, Mock())
        settings = default_settings()
        app.change_settings(settings, top_k=2)
        self.index.rebuild.assert_not_called()
        changed = app.change_settings(settings, chunk_size=80)
        self.index.rebuild.assert_called_once_with(changed)
        with self.assertRaises(ValueError):
            app.change_settings(settings, overlap=settings["chunk_size"])
        case = dict(case_id="1", category="answerable", question="q", history=[], reference="a",
                    expected_outcome="answered", expected_chunk_ids=[])
        rows = [dict(case_id="1", mode=mode, output="a", outcome="answered", correct=True,
                     faithfulness=None, valid_citations=None, latency_ms=1.0, agent_calls=1,
                     retrieval_rounds=0, tokens=None, notes="") for mode in
                ("direct_llm", "traditional_rag", "agentic_rag")]
        app.evaluator.run.return_value = rows
        self.assertEqual(app.evaluate([case], settings), rows)
        app.evaluator.run.return_value = rows[:1]
        with self.assertRaises(ValueError):
            app.evaluate([case], settings)
