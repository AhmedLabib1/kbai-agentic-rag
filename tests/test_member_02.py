"""Member 02: router contracts and LLM agent behavior (fake model in unit tests)."""
import json
import os
import unittest

from kbai.agents.router import ROUTER_SYSTEM_PROMPT, RouterAgent
from kbai.contracts import new_state
from kbai.validation import ContractError, validate_result
from tests.examples import read


def _fake_llm_from_script(script):
    """Return an llm(system, user) that answers from a question->result map."""

    def llm(system, user):
        assert "Router" in system or "route" in system
        assert system == ROUTER_SYSTEM_PROMPT
        for question, payload in script.items():
            if f"Latest user question:\n{question}" in user:
                return json.dumps(payload)
        raise AssertionError(f"No fake reply scripted for user prompt:\n{user}")

    return llm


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
    """Behavior tests use an injected fake model so CI needs no API key."""

    def _run(self, question, payload, history=None):
        agent = RouterAgent(llm=_fake_llm_from_script({question: payload}))
        state = new_state("member-02", question, history=history or [])
        result = agent.execute(state)
        validate_result("router", result)
        return result

    def test_general_greeting(self):
        result = self._run(
            "Hello!",
            {
                "route": "general",
                "reason": "Greeting; no document lookup needed.",
                "needs_plan": False,
                "needs_rewrite": False,
                "clarification_question": None,
            },
        )
        self.assertEqual(result["route"], "general")
        self.assertIsNone(result["clarification_question"])

    def test_general_definition(self):
        result = self._run(
            "What is a deadline in general?",
            {
                "route": "general",
                "reason": "Definitional / common-knowledge question.",
                "needs_plan": False,
                "needs_rewrite": False,
                "clarification_question": None,
            },
        )
        self.assertEqual(result["route"], "general")

    def test_knowledge_policy_question(self):
        result = self._run(
            "Which documents do I need for a transfer according to the policy?",
            {
                "route": "knowledge",
                "reason": "Asks about transfer policy documents.",
                "needs_plan": False,
                "needs_rewrite": False,
                "clarification_question": None,
            },
        )
        self.assertEqual(result["route"], "knowledge")
        self.assertFalse(result["needs_plan"])

    def test_compound_transfer_needs_plan(self):
        result = self._run(
            "Which documents do I need to transfer, and when is the deadline?",
            {
                "route": "knowledge",
                "reason": "Two facts: documents and deadline.",
                "needs_plan": True,
                "needs_rewrite": False,
                "clarification_question": None,
            },
        )
        self.assertEqual(result["route"], "knowledge")
        self.assertTrue(result["needs_plan"])

    def test_ambiguous_deadline_without_context_clarifies(self):
        result = self._run(
            "When is the deadline?",
            {
                "route": "clarify",
                "reason": "Deadline subject is unspecified.",
                "needs_plan": False,
                "needs_rewrite": False,
                "clarification_question": "Which application or process are you asking about?",
            },
        )
        self.assertEqual(result["route"], "clarify")
        self.assertIsNotNone(result["clarification_question"])

    def test_deadline_follow_up_with_transfer_history_rewrites(self):
        history = [
            {"role": "user", "text": "I want to transfer to another faculty."},
            {
                "role": "assistant",
                "text": "Transfers need a transcript and a signed transfer form.",
            },
        ]
        result = self._run(
            "When is the deadline?",
            {
                "route": "knowledge",
                "reason": "Follow-up about the transfer deadline; history resolves the subject.",
                "needs_plan": False,
                "needs_rewrite": True,
                "clarification_question": None,
            },
            history=history,
        )
        self.assertEqual(result["route"], "knowledge")
        self.assertTrue(result["needs_rewrite"])

    def test_and_the_deadline_follow_up(self):
        history = [
            {"role": "user", "text": "What documents are required for a transfer?"},
            {
                "role": "assistant",
                "text": "Submit a transcript and the signed transfer form.",
            },
        ]
        result = self._run(
            "And the deadline?",
            {
                "route": "knowledge",
                "reason": "Anaphoric follow-up that history can rewrite.",
                "needs_plan": False,
                "needs_rewrite": True,
                "clarification_question": None,
            },
            history=history,
        )
        self.assertEqual(result["route"], "knowledge")
        self.assertTrue(result["needs_rewrite"])

    def test_invalid_model_json_is_rejected(self):
        agent = RouterAgent(llm=lambda system, user: '{"route":"other"}')
        with self.assertRaises(ContractError):
            agent.execute(new_state("member-02", "Hello!"))

    def test_prompt_includes_history_and_question(self):
        seen = {}

        def llm(system, user):
            seen["system"] = system
            seen["user"] = user
            return json.dumps(
                {
                    "route": "knowledge",
                    "reason": "ok",
                    "needs_plan": False,
                    "needs_rewrite": True,
                    "clarification_question": None,
                }
            )

        history = [{"role": "user", "text": "I need transfer info."}]
        RouterAgent(llm=llm).execute(
            new_state("member-02", "And the deadline?", history=history)
        )
        self.assertIn("I need transfer info.", seen["user"])
        self.assertIn("And the deadline?", seen["user"])
        self.assertIn("needs_plan", seen["system"])


@unittest.skipUnless(
    os.environ.get("GEMINI_API_KEY")
    or os.environ.get("GOOGLE_API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or os.environ.get("KBAI_API_KEY"),
    "Set GEMINI_API_KEY (free) to run the live LLM router check",
)
class Member02LiveLLM(unittest.TestCase):
    def test_live_ambiguous_deadline_clarifies(self):
        result = RouterAgent().execute(new_state("live", "When is the deadline?"))
        validate_result("router", result)
        self.assertEqual(result["route"], "clarify")
        self.assertTrue(result["clarification_question"])
