"""Offline UI-to-index regression. KBAI_TEST_PRETRAINED=1 exercises the real embedder."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from kbai.agents.grader import GraderAgent
from kbai.agents.query_rewriter import QueryRewriterAgent
from kbai.agents.reranker import RerankerAgent
from kbai.agents.router import RouterAgent
from kbai.app.runtime import create_application
from kbai.indexing.store import LocalKnowledgeBase
from tests.test_member_01 import FixtureWorker
from tests.test_member_04 import TestEmbedder


class IntegratedWorkspace(unittest.TestCase):
    def test_default_workspace_starts_with_team_workers(self):
        with TemporaryDirectory() as directory:
            index = LocalKnowledgeBase(Path(directory) / "index.sqlite3", TestEmbedder())
            app = create_application(index=index)
        self.assertIsInstance(app.chat.workers["query_rewriter"], QueryRewriterAgent)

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
            visit("Knowledge Base")
            ui.file_uploader[0].set_value([(sample.name, sample.read_bytes(), "text/plain")]).run()
            ui.button[0].click().run()
            self.assertEqual(index.documents()[0]["chunk_count"], 1)
            visit("Retrieval Settings")
            ui.number_input[0].set_value(1)
            ui.number_input[1].set_value(7)
            ui.number_input[2].set_value(1)
            ui.button[0].click().run()
            self.assertEqual(index.documents()[0]["chunk_count"], 2)
            # Restore a full passage before checking the final citation.
            ui.number_input[1].set_value(180)
            ui.button[0].click().run()
            visit("Chat")
            app.memory.append(ui.session_state["session_id"], {"user": "Tell me about transfer applications.",
                                                               "assistant": "Which detail do you need?"})
            ui.chat_input[0].set_value("When is the deadline?").run()
            reply = ui.session_state["reply"]
            self.assertEqual(reply["outcome"], "answered", reply)
            self.assertIn("15 July", reply["text"])
            self.assertEqual(json.loads(model_reply.call_args.args[1])["mode"], "follow_up")
            chunk, = reply["sources"]
            self.assertEqual(LocalKnowledgeBase(db, index.embedder).get_chunk(chunk["chunk_id"]), chunk)
            visit("Sources")
            self.assertEqual(ui.subheader[0].value, sample.name)
            self.assertEqual(ui.text[0].value, chunk["text"])
            visit("Agent Activity")
            self.assertEqual([e["agent"] for e in reply["events"] if e["agent"] != "supervisor"],
                             ["router", "query_rewriter", "retriever", "reranker", "grader",
                              "generator", "verifier"])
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
