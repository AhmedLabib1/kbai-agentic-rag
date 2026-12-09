"""Member 03 contract examples. Add agent behavior tests here."""
import unittest

from kbai.validation import ContractError
from kbai.validation import validate_result
from tests.examples import read
import json

from kbai.contracts import new_state
from kbai.agents.query_rewriter import QueryRewriterAgent


class QueryRewriterTests(unittest.TestCase):

    def test_follow_up_rewriting(self):

        def mock_model(system_prompt, user_prompt):
            context = json.loads(user_prompt)

            self.assertEqual(
                context["question"],
                "And the deadline?"
            )

            self.assertEqual(
                context["history"][0]["role"],
                "user"
            )

            return json.dumps({
                "queries": [
                    "University transfer application deadline"
                ]
            })

        state = new_state(
            session_id="test-session",
            question="And the deadline?",
            history=[
                {
                    "role": "user",
                    "text": "What are the university transfer requirements?"
                }
            ]
        )

        agent = QueryRewriterAgent(model=mock_model)

        result = agent.execute(state)

        self.assertEqual(
            result,
            {
                "queries": [
                    "University transfer application deadline"
                ]
            }
        )

    def test_missing_history(self):

        def mock_model(system_prompt, user_prompt):
            self.fail("Model should not be called")

        state = new_state(
            session_id="test-session",
            question="And the deadline?"
        )

        agent = QueryRewriterAgent(model=mock_model)

        result = agent.execute(state)

        self.assertEqual(result, {"queries": []})

    
    def test_missing_information_rewriting(self):

        def mock_model(system_prompt, user_prompt):
            context = json.loads(user_prompt)

            self.assertEqual(context["mode"], "retry")

            self.assertEqual(
                context["missing_information"],
                ["What is the transfer deadline?"]
            )

            self.assertIn(
                "transfer deadline",
                context["attempted_queries"]
            )

            return json.dumps({
                "queries": [
                    "final submission date for transfer applications"
                ]
            })

        state = new_state(
            session_id="test-session",
            question="What documents do I need to transfer, and when is the deadline?"
        )

        state["attempted_queries"] = [
            "transfer application documents",
            "transfer deadline"
        ]

        state["planner"] = read(
            "knowledge_turn.json"
        )["results"]["planner"]

        state["grader"] = read(
            "edge_cases.json"
        )["missing_deadline"]["result"]

        agent = QueryRewriterAgent(model=mock_model)

        result = agent.execute(state)

        self.assertEqual(result, {
            "queries": [
                "final submission date for transfer applications"
            ]
        })


    def test_verifier_feedback_rewriting(self):

        def mock_model(system_prompt, user_prompt):
            context = json.loads(user_prompt)

            self.assertEqual(context["mode"], "retry")

            self.assertEqual(
                context["verifier_feedback"],
                "The accepted documents do not contain any date."
            )

            return json.dumps({
                "queries": [
                    "university transfer application closing date"
                ]
            })

        state = new_state(
            session_id="test-session",
            question="What is the university transfer deadline?"
        )

        state["verifier"] = read(
            "edge_cases.json"
        )["uncovered_date"]["result"]

        agent = QueryRewriterAgent(model=mock_model)

        result = agent.execute(state)

        self.assertEqual(result, {
            "queries": [
                "university transfer application closing date"
            ]
        })



    def test_previously_attempted_queries_are_removed(self):

        def mock_model(system_prompt, user_prompt):
            return json.dumps({
                "queries": [
                    "Transfer Deadline?",
                    "TRANSFER DEADLINE",
                    "  transfer   deadline  ",
                    "final submission date for transfer applications"
                ]
            })

        state = new_state(
            session_id="test-session",
            question="What is the transfer deadline?"
        )

        state["attempted_queries"] = [
            "transfer deadline"
        ]

        agent = QueryRewriterAgent(model=mock_model)

        result = agent.execute(state)

        self.assertEqual(result, {
            "queries": [
                "final submission date for transfer applications"
            ]
        })


    def test_duplicate_and_empty_queries_are_removed(self):

        def mock_model(system_prompt, user_prompt):
            return json.dumps({
                "queries": [
                    "application submission date",
                    "Application Submission Date?",
                    "",
                    "   ",
                    "application closing date"
                ]
            })

        state = new_state(
            session_id="test-session",
            question="What is the application deadline?"
        )

        state["attempted_queries"] = [
            "application deadline"
        ]

        agent = QueryRewriterAgent(model=mock_model)

        result = agent.execute(state)

        self.assertEqual(result, {
            "queries": [
                "application submission date",
                "application closing date"
            ]
        })


    def test_no_fresh_queries_available(self):

        def mock_model(system_prompt, user_prompt):
            return json.dumps({
                "queries": [
                    "transfer deadline",
                    "Transfer Deadline?",
                    "TRANSFER DEADLINE"
                ]
            })

        state = new_state(
            session_id="test-session",
            question="What is the transfer deadline?"
        )

        state["attempted_queries"] = [
            "transfer deadline"
        ]

        agent = QueryRewriterAgent(model=mock_model)

        result = agent.execute(state)

        self.assertEqual(result, {
            "queries": []
        })



    def test_clarification_route_skips_model(self):

        def mock_model(system_prompt, user_prompt):
            self.fail("Model should not be called")

        state = new_state(
            "test-session",
            "And the deadline?",
            history=[
                {
                    "role": "user",
                    "text": "I have several applications."
                }
            ]
        )

        state["router"] = read(
            "edge_cases.json"
        )["clarify"]["result"]

        agent = QueryRewriterAgent(model=mock_model)

        self.assertEqual(
            agent.execute(state),
            {"queries": []}
        )


    def test_invalid_model_output_is_rejected(self):

        def mock_model(system_prompt, user_prompt):
            return '{"queries": "invalid output"}'

        state = new_state(
            "test-session",
            "And the deadline?",
            history=[
                {
                    "role": "user",
                    "text": "I want to transfer."
                }
            ]
        )

        agent = QueryRewriterAgent(model=mock_model)

        with self.assertRaises(ContractError):
            agent.execute(state)


    def test_original_state_is_not_modified(self):

        from copy import deepcopy

        def mock_model(system_prompt, user_prompt):
            return json.dumps({
                "queries": ["transfer application closing date"]
            })

        state = new_state(
            "test-session",
            "What is the transfer deadline?"
        )

        state["attempted_queries"] = [
            "transfer deadline"
        ]

        original_state = deepcopy(state)

        agent = QueryRewriterAgent(model=mock_model)

        agent.execute(state)

        self.assertEqual(state, original_state)
