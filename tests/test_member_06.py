"""Member 06 contract examples. Add agent behavior tests here."""
import unittest

from kbai.validation import validate_result
from tests.examples import read


class Member06Contracts(unittest.TestCase):
    def test_result_shape(self):
        results = read("knowledge_turn.json")["results"]
        validate_result("grader", results["grader"])

    def test_missing_date_is_visible_in_coverage(self):
        output = read("edge_cases.json")["missing_deadline"]["result"]
        validate_result("grader", output)
        gaps = [c["subquestion"] for c in output["coverage"] if not c["supporting_chunk_ids"]]
        self.assertEqual(output["missing_information"], gaps)
        self.assertEqual(output["verdict"], "insufficient")
