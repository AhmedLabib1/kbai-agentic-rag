"""Member 07 contract examples. Add agent behavior tests here."""
import unittest

from kbai.validation import validate_result
from tests.examples import read


class Member07Contracts(unittest.TestCase):
    def test_result_shape(self):
        results = read("knowledge_turn.json")["results"]
        validate_result("generator", results["generator"])

    def test_draft_cites_accepted_chunks_only(self):
        results = read("knowledge_turn.json")["results"]
        draft = results["generator"]
        self.assertTrue(draft["cited_chunk_ids"])
        for chunk_id in draft["cited_chunk_ids"]:
            self.assertIn(chunk_id, results["grader"]["accepted_chunk_ids"])
            self.assertIn(f"[{chunk_id}]", draft["text"])
