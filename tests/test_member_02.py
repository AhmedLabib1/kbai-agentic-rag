"""Member 02: router contracts and routing behavior."""
import unittest

from kbai.agents.router import RouterAgent
from kbai.contracts import new_state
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


class Member02RouterBehavior(unittest.TestCase):
    def setUp(self):
        self.router = RouterAgent()

    def _route(self, question, history=None):
        state = new_state("member-02", question, history=history or [])
        result = self.router.execute(state)
        validate_result("router", result)
        return result

    def test_general_greeting(self):
        result = self._route("Hello!")
        self.assertEqual(result["route"], "general")
        self.assertFalse(result["needs_plan"])
        self.assertFalse(result["needs_rewrite"])
        self.assertIsNone(result["clarification_question"])
        self.assertTrue(result["reason"])

    def test_general_definition(self):
        result = self._route("What is a deadline in general?")
        self.assertEqual(result["route"], "general")
        self.assertIsNone(result["clarification_question"])

    def test_knowledge_policy_question(self):
        result = self._route("Which documents do I need for a transfer according to the policy?")
        self.assertEqual(result["route"], "knowledge")
        self.assertFalse(result["needs_rewrite"])
        self.assertIsNone(result["clarification_question"])
        self.assertTrue(result["reason"])

    def test_compound_transfer_needs_plan(self):
        result = self._route(
            "Which documents do I need to transfer, and when is the deadline?"
        )
        self.assertEqual(result["route"], "knowledge")
        self.assertTrue(result["needs_plan"])
        self.assertFalse(result["needs_rewrite"])
        self.assertIsNone(result["clarification_question"])

    def test_ambiguous_deadline_without_context_clarifies(self):
        result = self._route("When is the deadline?")
        self.assertEqual(result["route"], "clarify")
        self.assertFalse(result["needs_plan"])
        self.assertFalse(result["needs_rewrite"])
        self.assertIsNotNone(result["clarification_question"])
        self.assertIn("?", result["clarification_question"])

    def test_deadline_follow_up_with_transfer_history_rewrites(self):
        history = [
            {"role": "user", "text": "I want to transfer to another faculty."},
            {
                "role": "assistant",
                "text": "Transfers need a transcript and a signed transfer form.",
            },
        ]
        result = self._route("When is the deadline?", history=history)
        self.assertEqual(result["route"], "knowledge")
        self.assertTrue(result["needs_rewrite"])
        self.assertFalse(result["needs_plan"])
        self.assertIsNone(result["clarification_question"])

    def test_and_the_deadline_follow_up(self):
        history = [
            {"role": "user", "text": "What documents are required for a transfer?"},
            {
                "role": "assistant",
                "text": "Submit a transcript and the signed transfer form.",
            },
        ]
        result = self._route("And the deadline?", history=history)
        self.assertEqual(result["route"], "knowledge")
        self.assertTrue(result["needs_rewrite"])
        self.assertIsNone(result["clarification_question"])
