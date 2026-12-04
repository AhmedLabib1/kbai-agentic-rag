"""Member 05 contract examples. Add agent behavior tests here."""
import unittest

from kbai.validation import validate_result
from tests.examples import read


class Member05Contracts(unittest.TestCase):
    def test_result_shape(self):
        results = read("knowledge_turn.json")["results"]
        validate_result("reranker", results["reranker"])

    def test_example_rerank_is_a_shorter_subset(self):
        results = read("knowledge_turn.json")["results"]
        hits = results["retriever"]["hits"]
        evidence = results["reranker"]["evidence"]
        self.assertLess(len(evidence), len(hits))
        source = {h["chunk"]["chunk_id"]: h["chunk"] for h in hits}
        for hit in evidence:
            self.assertEqual(hit["chunk"], source[hit["chunk"]["chunk_id"]])
