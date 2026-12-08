"""Member 03 contracts + Planner behavior (fake model in unit tests)."""
import json
import os
import unittest

from kbai.agents.planner import PLANNER_SYSTEM_PROMPT, PlannerAgent
from kbai.contracts import new_state
from kbai.validation import ContractError, validate_result
from tests.examples import read


def _fake_planner_llm(script):
    def llm(system, user):
        assert system == PLANNER_SYSTEM_PROMPT
        for question, payload in script.items():
            if f"Latest user question:\n{question}" in user:
                return json.dumps(payload)
        raise AssertionError(f"No fake planner reply for:\n{user}")

    return llm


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


class Member03PlannerBehavior(unittest.TestCase):
    def test_compound_transfer_splits_two_needs(self):
        question = "Which documents do I need to transfer, and when is the deadline?"
        payload = {
            "subquestions": [
                "Which documents are required for transfer?",
                "What is the transfer deadline?",
            ],
            "search_queries": [
                "transfer application documents",
                "transfer deadline",
            ],
        }
        agent = PlannerAgent(llm=_fake_planner_llm({question: payload}))
        state = new_state("m03", question)
        state["router"] = {
            "route": "knowledge",
            "reason": "two facts",
            "needs_plan": True,
            "needs_rewrite": False,
            "clarification_question": None,
        }
        result = agent.execute(state)
        validate_result("planner", result)
        self.assertEqual(len(result["subquestions"]), 2)
        self.assertEqual(len(result["search_queries"]), 2)
        joined = " ".join(result["subquestions"]).lower()
        self.assertIn("document", joined)
        self.assertIn("deadline", joined)

    def test_simple_question_keeps_one_need(self):
        question = "What is the transfer deadline?"
        payload = {
            "subquestions": ["What is the transfer deadline?"],
            "search_queries": ["transfer application deadline"],
        }
        agent = PlannerAgent(llm=_fake_planner_llm({question: payload}))
        result = agent.execute(new_state("m03", question))
        self.assertEqual(len(result["subquestions"]), 1)
        self.assertEqual(len(result["search_queries"]), 1)

    def test_prompt_includes_router_hints_and_history(self):
        seen = {}

        def llm(system, user):
            seen["system"] = system
            seen["user"] = user
            return json.dumps(
                {
                    "subquestions": ["What is the transfer deadline?"],
                    "search_queries": ["transfer deadline"],
                }
            )

        state = new_state(
            "m03",
            "And the deadline?",
            history=[{"role": "user", "text": "I want to transfer."}],
        )
        state["router"] = {
            "route": "knowledge",
            "reason": "follow-up",
            "needs_plan": False,
            "needs_rewrite": True,
            "clarification_question": None,
        }
        PlannerAgent(llm=llm).execute(state)
        self.assertIn("I want to transfer.", seen["user"])
        self.assertIn("needs_plan=False", seen["user"])
        self.assertIn("subquestions", seen["system"])

    def test_invalid_model_json_is_rejected(self):
        agent = PlannerAgent(llm=lambda system, user: '{"subquestions":"bad"}')
        with self.assertRaises(ContractError):
            agent.execute(new_state("m03", "transfer deadline?"))


@unittest.skipUnless(
    os.environ.get("GEMINI_API_KEY")
    or os.environ.get("GOOGLE_API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or os.environ.get("KBAI_API_KEY"),
    "Set GEMINI_API_KEY to run the live planner check",
)
class Member03LivePlanner(unittest.TestCase):
    def test_live_compound_transfer_plan(self):
        question = "Which documents do I need to transfer, and when is the deadline?"
        state = new_state("live", question)
        state["router"] = {
            "route": "knowledge",
            "reason": "two policy facts",
            "needs_plan": True,
            "needs_rewrite": False,
            "clarification_question": None,
        }
        result = PlannerAgent().execute(state)
        validate_result("planner", result)
        self.assertGreaterEqual(len(result["subquestions"]), 2)
        self.assertGreaterEqual(len(result["search_queries"]), 2)
        text = " ".join(result["subquestions"] + result["search_queries"]).lower()
        self.assertIn("document", text)
        self.assertTrue("deadline" in text or "date" in text)
