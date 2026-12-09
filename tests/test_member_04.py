"""Member 04 contract examples. Add agent behavior tests here."""
import unittest
import sqlite3
from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from kbai.agents.retriever import RetrieverAgent, register_search
from kbai.contracts import default_settings, new_state
from kbai.indexing.store import LocalKnowledgeBase
from kbai.tools import ToolRegistry
from kbai.validation import validate_result
from tests.examples import EXAMPLES, read


class Member04Contracts(unittest.TestCase):
    def test_result_shape(self):
        results = read("knowledge_turn.json")["results"]
        validate_result("retriever", results["retriever"])

    def test_hits_map_to_real_sample_files(self):
        hits = read("knowledge_turn.json")["results"]["retriever"]["hits"]
        for hit in hits:
            chunk = hit["chunk"]
            content = (EXAMPLES / "documents" / chunk["source_name"]).read_text(encoding="utf-8")
            self.assertIn(chunk["text"], content)
            self.assertIsNone(chunk["page"])


class TestEmbedder:
    model_id = "test-two-dimensions"

    def encode(self, texts):
        return [[float("deadline" in text.lower()), float("card" in text.lower())] for text in texts]


class Member04Storage(unittest.TestCase):
    def test_txt_lifecycle(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.db"
            store = LocalKnowledgeBase(path, TestEmbedder())
            settings = default_settings()
            settings.update(chunk_size=5, overlap=1)
            source = EXAMPLES / "documents" / "transfer-calendar.txt"
            info = store.ingest(source.name, source.read_bytes(), settings)
            self.assertEqual(info["chunk_count"], 2)
            store.ingest(source.name, source.read_bytes(), settings)

            reopened = LocalKnowledgeBase(path, TestEmbedder())
            self.assertEqual(reopened.documents(), [info])
            first_id = f"{info['doc_id']}:None:1"
            second_id = f"{info['doc_id']}:None:2"
            self.assertEqual(reopened.get_chunk(second_id)["text"], "deadline is 15 July.")
            reopened.rebuild(default_settings())
            self.assertEqual(reopened.documents()[0]["chunk_count"], 1)
            self.assertIsNone(reopened.get_chunk(second_id))
            self.assertEqual(reopened.get_chunk(first_id)["source_name"], source.name)

            reopened.remove(info["doc_id"])
            self.assertEqual(store.documents(), [])
            self.assertIsNone(store.get_chunk(first_id))

    def test_agent_search_modes_reload_and_delete(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.db"
            store = LocalKnowledgeBase(path, TestEmbedder())
            for source in (EXAMPLES / "documents").glob("*.txt"):
                store.ingest(source.name, source.read_bytes(), default_settings())
            store = LocalKnowledgeBase(path, TestEmbedder())
            tools = ToolRegistry()
            register_search(tools, store)
            agent = RetrieverAgent(tools)
            state = new_state("s", "card")
            state["settings"]["top_k"] = 1
            state["planner"] = {"subquestions": [], "search_queries": ["card"]}
            self.assertEqual(agent.execute(state)["hits"][0]["chunk"]["source_name"], "student-card.txt")
            state["query_rewriter"] = {"queries": ["deadline", "transfer deadline", "deadline"]}
            for mode in ("semantic", "keyword", "hybrid"):
                state["settings"]["retrieval_mode"] = mode
                hits = agent.execute(state)["hits"]
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]["chunk"]["source_name"], "transfer-calendar.txt")
                self.assertEqual(hits[0]["matched_queries"], ["deadline", "transfer deadline"])
            store.remove(hits[0]["chunk"]["doc_id"])
            state["query_rewriter"] = {"queries": ["deadline"]}
            self.assertEqual(agent.execute(state)["hits"], [])
            state["query_rewriter"] = {"queries": []}
            self.assertEqual(agent.execute(state)["hits"], [])

    def test_empty_inputs_ties_and_zero_vectors(self):
        with TemporaryDirectory() as directory:
            store = LocalKnowledgeBase(Path(directory) / "index.db", TestEmbedder())
            request = dict(queries=["alpha"], mode="semantic", top_k=2)
            self.assertEqual(store.search(request)["hits"], [])
            for name in ("b.txt", "a.txt"):
                store.ingest(name, b"alpha", default_settings())
            self.assertEqual(store.search(request)["hits"], [])
            request["mode"] = "keyword"
            ids = [h["chunk"]["chunk_id"] for h in store.search(request)["hits"]]
            self.assertEqual(len(ids), 2)
            self.assertEqual(ids, sorted(ids))
            with self.assertRaises(ValueError):
                store.search(dict(request, queries=[" "]))

    def test_pdf_keeps_original_page_after_blank_page(self):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        page = writer.add_blank_page(width=200, height=200)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
        })
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 20 50 Td (Annual renewal deadline) Tj ET")
        page[NameObject("/Contents")] = stream
        pdf = BytesIO()
        writer.write(pdf)
        with TemporaryDirectory() as directory:
            store = LocalKnowledgeBase(Path(directory) / "index.db", TestEmbedder())
            store.ingest("renewal.PDF", pdf.getvalue(), default_settings())
            store.rebuild(default_settings())
            hit, = store.search(dict(queries=["renewal"], mode="keyword", top_k=5))["hits"]
            self.assertEqual(hit["chunk"]["page"], 2)
            self.assertEqual(hit["chunk"]["text"], "Annual renewal deadline")

    def test_invalid_upload_leaves_store_empty(self):
        with TemporaryDirectory() as directory:
            store = LocalKnowledgeBase(Path(directory) / "index.db")
            with self.assertRaises(ValueError):
                store.ingest("empty.txt", b"  ", default_settings())
            self.assertEqual(store.documents(), [])

    def test_backfills_missing_vectors_once_and_rolls_back_failed_rebuild(self):
        class RecordingEmbedder(TestEmbedder):
            def __init__(self):
                self.calls = []

            def encode(self, texts):
                self.calls.append(texts)
                return super().encode(texts)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.db"
            model = RecordingEmbedder()
            store = LocalKnowledgeBase(path, model)
            info = store.ingest("memo.txt", b"deadline is Friday", default_settings())
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("DELETE FROM embeddings")
            model.calls.clear()
            request = dict(queries=["deadline"], mode="semantic", top_k=1)
            original = store.search(request)
            self.assertEqual(model.calls, [["deadline is Friday"], ["deadline"]])
            model.calls.clear()
            self.assertEqual(store.search(request), original)
            self.assertEqual(model.calls, [["deadline"]])

            from unittest.mock import patch
            with patch.object(model, "encode", side_effect=RuntimeError("model unavailable")):
                with self.assertRaises(RuntimeError):
                    store.rebuild(dict(default_settings(), chunk_size=1, overlap=0))
            self.assertEqual(store.documents(), [info])
            self.assertEqual(store.search(request), original)
