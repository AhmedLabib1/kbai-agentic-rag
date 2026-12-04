"""Member 01 contract examples. Add agent behavior tests here."""
import unittest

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
