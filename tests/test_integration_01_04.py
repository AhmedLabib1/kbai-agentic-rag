"""Offline UI-to-index regression. KBAI_TEST_PRETRAINED=1 exercises the real embedder."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from kbai.agents.grader import BATCH_GRADING_PROMPT, GraderAgent
from kbai.agents.planner import PLANNER_SYSTEM_PROMPT
from kbai.agents.query_rewriter import SYSTEM_PROMPT as REWRITE_PROMPT, QueryRewriterAgent
from kbai.agents.reranker import RerankerAgent
from kbai.agents.router import ROUTER_SYSTEM_PROMPT, RouterAgent
from kbai.app.runtime import create_application
from kbai.contracts import default_settings
from kbai.evaluation.benchmark import prepare_benchmark
from kbai.evaluation.runner import BASELINE_PROMPT, JUDGE_PROMPT
from kbai.indexing.store import LocalKnowledgeBase
from tests.test_member_01 import FixtureWorker
from tests.test_member_04 import TestEmbedder


class IntegratedWorkspace(unittest.TestCase):
    def test_default_workspace_starts_with_team_workers(self):
        with TemporaryDirectory() as directory:
            index = LocalKnowledgeBase(Path(directory) / "index.sqlite3", TestEmbedder())
            app = create_application(index=index)
        self.assertIsInstance(app.chat.workers["query_rewriter"], QueryRewriterAgent)

    def test_team_pipeline_and_benchmark_with_scripted_model_responses(self):
        scorer = Mock()
        scorer.predict.side_effect = lambda pairs, **_: [1.0] * len(pairs)
        model_calls = []
        query = "internal transfer deadline"
        source_name = "02-transfer-calendar.txt"

        def complete(system, user, **options):
            model_calls.append((system, options))
            if system == ROUTER_SYSTEM_PROMPT:
                return json.dumps(dict(route="knowledge", needs_plan=True, needs_rewrite=True,
                                       reason="Follow-up about the deadline.", clarification_question=None))
            if system == PLANNER_SYSTEM_PROMPT:
                return json.dumps(dict(subquestions=["When do internal transfer applications close?"],
                                       search_queries=[query]))
            payload = json.loads(user)
            if system == REWRITE_PROMPT:
                self.assertEqual(payload["history"][0]["role"], "user")
                result = {"queries": [query]}
            elif system == BATCH_GRADING_PROMPT:
                source = next(c for c in payload["evidence"] if c["source_name"] == source_name)
                result = {"coverage": [
                    dict(question_id=q["question_id"], supporting_chunk_ids=[source["chunk_id"]])
                    for q in payload["questions"]
                ]}
            elif system == JUDGE_PROMPT:
                claims = int(payload["assess_faithfulness"])
                result = dict(correct=True, supported_claims=claims, total_claims=claims, reason="Matches.")
            elif "draft" in payload:
                self.assertIn("15 July", payload["draft"]["text"])
                result = dict(decision="pass", reason="The deadline matches the passage.")
            else:
                passages = payload.get("passages", payload.get("evidence", []))
                cited = [c["chunk_id"] for c in passages if c["source_name"] == source_name]
                text = "15 July at 16:00 campus time." + (f" [{cited[0]}]" if cited else "")
                result = dict(text=text, cited_chunk_ids=cited)
                if system == BASELINE_PROMPT:
                    result["outcome"] = "answered"
                else:
                    result["kind"] = "document"
            return json.dumps(result)

        with TemporaryDirectory() as directory, patch("kbai.app.runtime.chat", complete), \
                patch.object(RerankerAgent, "_get_scorer", return_value=scorer):
            model = None if os.getenv("KBAI_TEST_PRETRAINED") == "1" else TestEmbedder()
            index = LocalKnowledgeBase(Path(directory) / "benchmark.sqlite3", model)
            app = create_application(index=index)
            settings = dict(default_settings(), retrieval_mode="hybrid" if model is None else "keyword")
            cases = prepare_benchmark(index, settings)
            self.assertEqual(len(index.documents()), 20)
            self.assertGreaterEqual(len(cases), 20)
            case = next(c for c in cases if c["case_id"] == "NB-02")
            history = [{"role": "user", "text": "Tell me about internal transfer."}]
            for turn in history:
                app.memory.append("browser", turn)
            reply = app.chat.ask("browser", "When is the deadline?", settings)
            self.assertEqual(reply["outcome"], "answered", reply)
            self.assertEqual(reply["sources"][0]["source_name"], source_name)
            self.assertEqual({event["agent"] for event in reply["events"]},
                             {"supervisor", "router", "planner", "query_rewriter", "retriever",
                              "reranker", "grader", "generator", "verifier"})
            self.assertEqual(app.memory.history("browser")[-1]["text"], reply["text"])
            rows = app.evaluate([dict(case, history=history, question=query)], settings)
            self.assertEqual({r["mode"] for r in rows}, {"direct_llm", "traditional_rag", "agentic_rag"})
            self.assertTrue(all(r["correct"] for r in rows), rows)
            self.assertTrue(all(r["valid_citations"] for r in rows if r["mode"] != "direct_llm"))
            answer_models = {o["model"] for s, o in model_calls if s == BASELINE_PROMPT or "model" in o}
            self.assertEqual(len(answer_models), 1)

    def test_document_lifecycle_and_cited_chat_through_six_views(self):
        with TemporaryDirectory() as directory:
            db = Path(directory) / "index.sqlite3"
            model = None if os.getenv("KBAI_TEST_PRETRAINED") == "1" else TestEmbedder()
            index = LocalKnowledgeBase(db, model)
            route = dict(route="knowledge", reason="Search uploaded policy.", needs_plan=False,
                         needs_rewrite=True, clarification_question=None)
            model_reply = Mock(return_value=json.dumps({"queries": ["transfer deadline"]}))
            scorer = Mock()
            scorer.predict.side_effect = lambda pairs, **kwargs: [1.0] * len(pairs)
            def draft(state):
                key, = state["grader"]["accepted_chunk_ids"]
                text = index.get_chunk(key)["text"]
                return dict(kind="document", text=f"{text} [{key}]", cited_chunk_ids=[key])
            workers = {
                "router": RouterAgent(llm=lambda *_: json.dumps(route)),
                "query_rewriter": QueryRewriterAgent(model_reply),
                "reranker": RerankerAgent(scorer=scorer),
                "grader": GraderAgent(evaluator=lambda q, hits: [hits[0]["chunk"]["chunk_id"]]),
                "generator": FixtureWorker("generator", draft),
                "verifier": FixtureWorker("verifier", dict(decision="pass", reason="Fixture pass")),
            }
            evaluator = Mock()
            evaluator.run.return_value = [
                dict(case_id="q1", mode=mode, output="15 July", outcome="answered",
                     correct=mode != "direct_llm", faithfulness=None, valid_citations=None,
                     latency_ms=3.0, agent_calls=1, retrieval_rounds=0, tokens=None, notes="Test row")
                for mode in ("direct_llm", "traditional_rag", "agentic_rag")]
            app = create_application(index=index, workers=workers, evaluator=evaluator)
            ui = AppTest.from_string("from kbai.app.gui import render\nimport streamlit as st\n"
                                     "render(lambda: st.session_state.fixture)", default_timeout=180)
            ui.session_state["fixture"] = app
            ui.run()

            def visit(view):
                self.assertFalse(ui.error, [e.value for e in ui.error])
                self.assertFalse(ui.exception)
                ui.radio[0].set_value(view).run()

            sample = Path(__file__).resolve().parents[1] / "examples/documents/transfer-calendar.txt"
            self.assertEqual(ui.radio[0].value, "Chat")
            ui.file_uploader[0].set_value([(sample.name, sample.read_bytes(), "text/plain")]).run()
            next(b for b in ui.button if b.label == "Index files").click().run()
            self.assertEqual(index.documents()[0]["chunk_count"], 1)
            self.assertEqual(ui.radio[0].value, "Chat")
            app.memory.append(ui.session_state["session_id"],
                              {"role": "user", "text": "Tell me about transfer applications."})
            app.memory.append(ui.session_state["session_id"],
                              {"role": "assistant", "text": "Which detail do you need?"})
            ui.chat_input[0].set_value("When is the deadline?").run()
            reply = ui.session_state["reply"]
            self.assertEqual(reply["outcome"], "answered", reply)
            self.assertIn("15 July", reply["text"])
            self.assertEqual(json.loads(model_reply.call_args.args[1])["mode"], "follow_up")
            chunk, = reply["sources"]
            self.assertEqual(LocalKnowledgeBase(db, index.embedder).get_chunk(chunk["chunk_id"]), chunk)
            self.assertEqual(ui.chat_message[-1].text[0].value, f"{chunk['text']} [1]")
            visit("Sources")
            self.assertEqual(ui.subheader[0].value, sample.name)
            self.assertEqual(ui.text[0].value, chunk["text"])
            self.assertTrue(any(item.value == "Reference [1]" for item in ui.caption))
            visit("Agent Activity")
            self.assertEqual([e["agent"] for e in reply["events"] if e["agent"] != "supervisor"],
                             ["router", "query_rewriter", "retriever", "reranker", "grader",
                              "generator", "verifier"])
            visit("Retrieval Settings")
            ui.number_input[0].set_value(1)
            ui.number_input[1].set_value(7)
            ui.number_input[2].set_value(1)
            ui.button[0].click().run()
            self.assertEqual(index.documents()[0]["chunk_count"], 2)
            visit("Evaluation")
            case = dict(case_id="q1", category="answerable", question="When?", history=[],
                        reference="15 July", expected_outcome="answered", expected_chunk_ids=[])
            ui.file_uploader[0].set_value(("cases.json", json.dumps([case]).encode(), "application/json")).run()
            ui.button[0].click().run()
            self.assertEqual(len(ui.expander), 3)
            ui.checkbox[0].check().run()
            self.assertEqual(len(ui.expander), 1)
            visit("Knowledge Base")
            next(b for b in ui.button if b.label == "Remove selected document").click().run()
            self.assertEqual(index.documents(), [])
            self.assertIsNone(index.get_chunk(chunk["chunk_id"]))
