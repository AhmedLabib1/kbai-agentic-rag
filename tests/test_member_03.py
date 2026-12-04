"""Member 03 contract examples. Add agent behavior tests here."""
import unittest

from kbai.validation import validate_result
from tests.examples import read


class Member03Contracts(unittest.TestCase):
    def test_result_shape(self):
        results = read("knowledge_turn.json")["results"]
        validate_result("planner", results["planner"])
        validate_result("query_rewriter", results["query_rewriter"])

    def test_retry_example_targets_new_query(self):
        results = read("knowledge_turn.json")["results"]
        original = set(results["planner"]["search_queries"])
        rewritten = set(results["query_rewriter"]["queries"])
        self.assertTrue(rewritten and rewritten.isdisjoint(original))
