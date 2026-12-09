"""Offline tests for Member 08; semantic model decisions use injected test doubles."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

from kbai.agents.verifier import VerifierAgent, citation_issue
from kbai.contracts import default_settings, new_state
from kbai.evaluation import ComparisonEvaluator, export_report, summarize
from kbai.evaluation.benchmark import benchmark_cases, documents, prepare_benchmark, reference_id
from kbai.evaluation.runner import budget_chunks
from kbai.services import EvalRow
from kbai.validation import ContractError, validate, validate_result
from tests.examples import example_state, read


class Member08Contracts(unittest.TestCase):
    def test_result_shape(self):
        validate_result("verifier", read("knowledge_turn.json")["results"]["verifier"])

    def test_verification_examples_distinguish_failures(self):
        cases = read("edge_cases.json")
        self.assertEqual(cases["wrong_date"]["result"]["decision"], "revise_answer")
        self.assertEqual(cases["uncovered_date"]["result"]["decision"], "retrieve_more")


class VerifierBehavior(unittest.TestCase):
    def setUp(self):
        self.state = example_state("router", "planner", "reranker", "grader", "generator")

    def model(self, decision, reason):
        return Mock(return_value=json.dumps(dict(decision=decision, reason=reason)))

    def test_supported_answer_passes_and_only_accepted_evidence_is_sent(self):
        model = self.model("pass", "Both facts are supported.")
        self.state["reranker"]["evidence"].append(read("knowledge_turn.json")["results"]["retriever"]["hits"][1])
        before = deepcopy(self.state)
        self.assertEqual(VerifierAgent(model).execute(self.state)["decision"], "pass")
        payload = json.loads(model.call_args.args[1])
        self.assertEqual({c["chunk_id"] for c in payload["accepted_evidence"]}, {"sample-1-c1", "sample-2-c1"})
        self.assertEqual(self.state, before)

    def test_wrong_date_revise_with_existing_evidence(self):
        self.state["generator"]["text"] = self.state["generator"]["text"].replace("15 July", "16 July")
        model = self.model("revise_answer", "Use 15 July from sample-2-c1.")
        result = VerifierAgent(model).execute(self.state)
        self.assertEqual(result["decision"], "revise_answer")
        self.assertIn("16 July", json.loads(model.call_args.args[1])["draft"]["text"])

    def test_missing_deadline_retrieves_without_model(self):
        self.state["grader"] = read("edge_cases.json")["missing_deadline"]["result"]
        model = Mock(side_effect=AssertionError("No model needed"))
        result = VerifierAgent(model).execute(self.state)
        self.assertEqual(result["decision"], "retrieve_more")
        self.assertIn("deadline", result["reason"])
        model.assert_not_called()

    def test_model_can_find_missing_fact_even_if_grader_says_sufficient(self):
        self.assertEqual(VerifierAgent(self.model("retrieve_more", "Missing exception policy.")).execute(self.state)["decision"], "retrieve_more")

    def test_omitted_planned_coverage_requires_more_evidence(self):
        self.state["grader"]["coverage"].pop()
        model = Mock()
        self.assertEqual(VerifierAgent(model).execute(self.state)["decision"], "retrieve_more")
        model.assert_not_called()

    def test_unknown_citation_rejected_without_model(self):
        draft = self.state["generator"]
        draft["text"] = draft["text"].replace("sample-2-c1", "invented")
        draft["cited_chunk_ids"][1] = "invented"
        model = Mock()
        self.assertEqual(VerifierAgent(model).execute(self.state)["decision"], "revise_answer")
        model.assert_not_called()

    def test_missing_inline_marker_rejected(self):
        self.state["generator"]["text"] = "Correct facts but no citation markers."
        self.assertEqual(VerifierAgent(Mock()).execute(self.state)["decision"], "revise_answer")

    def test_empty_draft_and_duplicate_citations_rejected(self):
        self.state["generator"]["text"] = " "
        self.assertEqual(VerifierAgent(Mock()).execute(self.state)["decision"], "revise_answer")
        self.state["generator"]["text"] = "Fact [sample-1-c1]"
        self.state["generator"]["cited_chunk_ids"] = ["sample-1-c1", "sample-1-c1"]
        self.assertEqual(VerifierAgent(Mock()).execute(self.state)["decision"], "revise_answer")

    def test_invalid_grader_id_and_missing_state_raise(self):
        self.state["grader"]["accepted_chunk_ids"].append("unknown")
        with self.assertRaises(ContractError):
            VerifierAgent(Mock()).execute(self.state)
        with self.assertRaises(ContractError):
            VerifierAgent(Mock()).execute(new_state("s", "q"))

    def test_invalid_json_and_decision_never_pass(self):
        for output in ("not JSON", '{"decision":"maybe","reason":"x"}', '{"decision":"pass","reason":" "}'):
            with self.subTest(output=output), self.assertRaises(ValueError):
                VerifierAgent(Mock(return_value=output)).execute(self.state)

    def test_provider_error_propagates_to_supervisor(self):
        with self.assertRaisesRegex(RuntimeError, "quota"):
            VerifierAgent(Mock(side_effect=RuntimeError("quota"))).execute(self.state)

    def test_general_answer_checks_without_document_citations(self):
        self.state["router"].update(route="general", needs_plan=False, needs_rewrite=False)
        self.state["generator"] = {"kind":"general", "text":"A deadline is the last date.", "cited_chunk_ids":[]}
        model = self.model("pass", "Coherent general answer.")
        self.assertEqual(VerifierAgent(model).execute(self.state)["decision"], "pass")
        self.assertEqual(json.loads(model.call_args.args[1])["accepted_evidence"], [])
        self.state["generator"]["text"] += " [sample-1-c1]"
        self.assertEqual(VerifierAgent(Mock()).execute(self.state)["decision"], "revise_answer")

    def test_general_retrieve_more_becomes_revision(self):
        self.state["router"].update(route="general", needs_plan=False, needs_rewrite=False)
        self.state["generator"] = {"kind":"general", "text":"An uncertain fact.", "cited_chunk_ids":[]}
        self.assertEqual(VerifierAgent(self.model("retrieve_more", "Needs more detail.")).execute(self.state)["decision"], "revise_answer")


class FakeIndex:
    def __init__(self):
        self.chunks = {}
        self.requests = []

    def ingest(self, name, content, settings):
        key = reference_id(name, content)
        chunk = dict(chunk_id=key, doc_id=key.split(":")[0], source_name=name, page=None,
                     text=" ".join(content.decode().split()))
        self.chunks[key] = chunk
        return dict(doc_id=chunk["doc_id"], source_name=name, status="indexed", message="", chunk_count=1)

    def documents(self):
        return [dict(doc_id=c["doc_id"], source_name=c["source_name"], chunk_count=1,
                     status="indexed", message="") for c in self.chunks.values()]

    def get_chunk(self, key):
        return self.chunks.get(key)

    def search(self, request):
        self.requests.append(deepcopy(request))
        return {"hits": [dict(chunk=c, score=1.0, matched_queries=request["queries"])
                         for c in list(self.chunks.values())[:request["top_k"]]]}


class FakeMemory:
    def __init__(self):
        self.turns = {}
        self.cleared = []

    def append(self, session, turn):
        self.turns.setdefault(session, []).append(deepcopy(turn))

    def history(self, session):
        return deepcopy(self.turns.get(session, []))

    def clear(self, session):
        self.cleared.append(session)
        self.turns.pop(session, None)


class EvaluatorBehavior(unittest.TestCase):
    def setUp(self):
        self.index = FakeIndex()
        self.memory = FakeMemory()
        self.cases = prepare_benchmark(self.index)
        self.case = deepcopy(self.cases[0])
        self.case["history"] = [{"role":"user", "text":"Earlier question"}]
        self.key = self.case["expected_chunk_ids"][0]
        self.answer = self.case["reference"]
        self.chat = Mock()
        self.model = Mock(side_effect=self.answer_model)
        self.judge = Mock(side_effect=self.judge_model)
        self.chat.ask.side_effect = self.agentic_answer
        self.eval = ComparisonEvaluator(self.index, self.chat, self.memory, completion=self.model,
                                        judge=self.judge, model_ids={"answer":"test-answer", "embedder":"test-embed", "judge":"test-judge"})

    def answer_model(self, system, user):
        p = json.loads(user)
        ids = [] if p["mode"] == "direct_llm" else [self.key]
        return json.dumps(dict(outcome="answered", text=self.answer + (f" [{self.key}]" if ids else ""), cited_chunk_ids=ids))

    def judge_model(self, system, user):
        p = json.loads(user)
        count = int(p["assess_faithfulness"])
        return json.dumps(dict(correct=True, supported_claims=count, total_claims=count, reason="Matches reference."))

    def agentic_answer(self, session, question, settings):
        self.assertEqual(self.memory.history(session), self.case["history"])
        return dict(session_id=session, outcome="answered", kind="document", text=self.answer+f" [{self.key}]",
                    sources=[self.index.get_chunk(self.key)], events=[
                        dict(agent="supervisor", summary="route", duration_ms=0.1, status="ok", retrieval_round=0),
                        dict(agent="retriever", summary="search", duration_ms=0.5, status="ok", retrieval_round=1),
                        dict(agent="generator", summary="draft", duration_ms=1.0, status="ok", retrieval_round=1)])

    def test_benchmark_has_all_categories_and_valid_reference_chunks(self):
        self.assertEqual(len(documents()), 20)
        self.assertEqual(len(benchmark_cases()), 26)
        self.assertEqual({c["category"] for c in self.cases}, {"answerable", "multi_document", "follow_up", "ambiguous", "unanswerable"})
        self.assertTrue(all(self.index.get_chunk(key) for c in self.cases for key in c["expected_chunk_ids"]))

    def test_benchmark_rejects_mixed_corpus_and_tiny_chunks(self):
        with self.assertRaises(ValueError):
            prepare_benchmark(self.index, dict(default_settings(), chunk_size=3, overlap=0))
        self.index.ingest("extra.txt", b"extra", default_settings())
        with self.assertRaises(ValueError):
            prepare_benchmark(self.index)

    def test_three_modes_identical_question_history_and_single_traditional_search(self):
        rows = self.eval.run([self.case], default_settings())
        validate(list[EvalRow], rows)
        self.assertEqual([r["mode"] for r in rows], ["direct_llm", "traditional_rag", "agentic_rag"])
        self.assertEqual([r["agent_calls"] for r in rows], [1, 2, 2])
        self.assertEqual([r["retrieval_rounds"] for r in rows], [0, 1, 1])
        self.assertEqual([r["faithfulness"] for r in rows], [None, 1.0, 1.0])
        self.assertEqual([r["valid_citations"] for r in rows], [None, True, True])
        self.assertTrue(all(r["correct"] and r["tokens"] is None for r in rows))
        self.assertEqual(len(self.index.requests), 1)
        self.assertEqual(self.index.requests[0]["queries"], [self.case["question"]])
        self.assertEqual(self.model.call_count, 2)
        self.assertEqual(self.judge.call_count, 3)
        self.assertEqual(self.memory.turns, {})
        self.assertEqual(len(self.memory.cleared), 1)
        self.assertEqual(self.eval.last_metadata["model_ids"]["answer"], "test-answer")
        for call in self.model.call_args_list:
            payload = json.loads(call.args[1])
            self.assertEqual(payload["question"], self.case["question"])
            self.assertEqual(payload["history"], self.case["history"])
            self.assertNotIn("reference", payload)

    def test_traditional_budget_and_dedup(self):
        c = self.index.get_chunk(self.key)
        hit = dict(chunk=c, score=1.0, matched_queries=["q"])
        self.assertEqual(budget_chunks([hit, hit], len(c["text"].split())), {self.key:c})
        self.assertEqual(budget_chunks([hit], 1), {})

    def test_model_failure_keeps_all_rows_and_cleans_history(self):
        self.model.side_effect = RuntimeError("API unavailable")
        self.chat.ask.side_effect = RuntimeError("worker failed")
        rows = self.eval.run([self.case], default_settings())
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["outcome"] == "failed" and not r["correct"] for r in rows))
        self.assertEqual(self.memory.turns, {})
        self.judge.assert_not_called()

    def test_judge_error_is_unscored_and_does_not_abort(self):
        self.judge.side_effect = RuntimeError("quota")
        rows = self.eval.run([self.case], default_settings())
        self.assertTrue(all("UNSCORED:" in r["notes"] for r in rows))
        self.assertTrue(all(s["unscored"] == 1 and s["accuracy"] is None for s in summarize(rows)))

    def test_outcome_mismatch_cannot_be_marked_correct_by_judge(self):
        self.case["expected_outcome"] = "clarification"
        self.assertTrue(all(not r["correct"] for r in self.eval.run([self.case], default_settings())))

    def test_invalid_reference_corpus_and_duplicate_cases_rejected(self):
        with self.assertRaises(ValueError):
            self.eval.run([self.case, self.case], default_settings())
        self.case["expected_chunk_ids"] = ["missing"]
        with self.assertRaises(ValueError):
            self.eval.run([self.case], default_settings())

    def test_all_benchmark_cases_produce_78_rows_without_cross_session_leakage(self):
        self.model.side_effect = lambda s, u: json.dumps(dict(outcome="insufficient_evidence", text="I do not know.", cited_chunk_ids=[]))
        def no_answer(session, question, settings):
            return dict(session_id=session, outcome="insufficient_evidence", kind=None,
                        text="Not enough evidence.", sources=[], events=[])
        self.chat.ask.side_effect = no_answer
        rows = self.eval.run(self.cases, default_settings())
        self.assertEqual(len(rows), 78)
        self.assertEqual(len({(r["case_id"], r["mode"]) for r in rows}), 78)
        self.assertEqual(len(self.index.requests), 26)
        self.assertEqual(len(set(self.memory.cleared)), 26)
        self.assertEqual(self.memory.turns, {})

    def test_forged_agentic_source_is_invalid_and_not_counted_as_evidence(self):
        def forged(session, question, settings):
            reply = self.agentic_answer(session, question, settings)
            reply["sources"] = [dict(reply["sources"][0], text="Fabricated source text.")]
            return reply
        self.chat.ask.side_effect = forged
        rows = self.eval.run([self.case], default_settings())
        self.assertFalse(rows[2]["valid_citations"])
        self.assertEqual(rows[2]["faithfulness"], 0.0)
        self.assertEqual(json.loads(self.judge.call_args.args[1])["cited_passages"], [])

    def test_invalid_citations_are_reported_and_exported(self):
        self.model.side_effect = lambda s, u: json.dumps(dict(outcome="answered", text="Claim [fake]", cited_chunk_ids=["fake"]))
        rows = self.eval.run([self.case], default_settings())
        self.assertFalse(rows[1]["valid_citations"])
        self.assertEqual(rows[1]["faithfulness"], 0.0)
        with tempfile.TemporaryDirectory() as folder:
            export_report(folder, rows, self.eval.last_metadata)
            run = json.loads((Path(folder)/"run.json").read_text())
            self.assertIsNone(run["summary"][0]["retrieval_rounds"])
            self.assertEqual(len(run["rows"]), 3)
            failed = json.loads((Path(folder)/"failed_cases.json").read_text())
            self.assertTrue(any(r["mode"] == "traditional_rag" for r in failed))
            self.assertTrue((Path(folder)/"rows.csv").is_file())


if __name__ == "__main__":
    unittest.main()
