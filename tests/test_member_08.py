"""Member 08 contract examples. Add agent behavior tests here."""
import unittest

from kbai.validation import validate_result
from tests.examples import read


class Member08Contracts(unittest.TestCase):
    def test_result_shape(self):
        results = read("knowledge_turn.json")["results"]
        validate_result("verifier", results["verifier"])

    def test_verification_examples_distinguish_failures(self):
        cases = read("edge_cases.json")
        wrong = cases["wrong_date"]["result"]
        missing = cases["uncovered_date"]["result"]
        self.assertEqual(wrong["decision"], "revise_answer")
        self.assertEqual(missing["decision"], "retrieve_more")
