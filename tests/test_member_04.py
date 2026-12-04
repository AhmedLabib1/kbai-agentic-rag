"""Member 04 contract examples. Add agent behavior tests here."""
import unittest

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
