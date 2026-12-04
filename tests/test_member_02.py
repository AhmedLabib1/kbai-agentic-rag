"""Member 02 contract examples. Add agent behavior tests here."""
import unittest

from kbai.validation import ContractError, validate_result
from tests.examples import read


class Member02Contracts(unittest.TestCase):
    def test_result_shape(self):
        results = read("knowledge_turn.json")["results"]
        validate_result("router", results["router"])

    def test_clarification_has_a_question(self):
        output = read("edge_cases.json")["clarify"]["result"]
        validate_result("router", output)
        with self.assertRaises(ContractError):
            validate_result("router", dict(output, clarification_question=None))
