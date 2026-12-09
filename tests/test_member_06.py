"""Member 06 - Evidence Grader tests."""
import json
import unittest

from kbai.agents.grader import (
    GraderAgent,
    LLMEvidenceEvaluator,
    LLMBatchEvidenceEvaluator
)
from kbai.contracts import new_state
from kbai.validation import ContractError, validate_result
from tests.examples import read, example_state
from unittest.mock import Mock
from copy import deepcopy


# ==========================================
# Original Contract Tests
# ==========================================

class Member06Contracts(unittest.TestCase):

    def test_result_shape(self):
        results = read("knowledge_turn.json")["results"]
        validate_result("grader", results["grader"])

    def test_missing_date_is_visible_in_coverage(self):
        output = read("edge_cases.json")["missing_deadline"]["result"]
        validate_result("grader", output)

        gaps = [
            c["subquestion"]
            for c in output["coverage"]
            if not c["supporting_chunk_ids"]
        ]

        self.assertEqual(output["missing_information"], gaps)
        self.assertEqual(output["verdict"], "insufficient")


# ==========================================
# Input Processing and Empty Evidence Tests
# ==========================================

class Member06InputTests(unittest.TestCase):

    def test_empty_evidence_complex_question(self):
        state = example_state(
            "router",
            "planner",
            "retriever",
            "reranker"
        )

        state["reranker"]["evidence"] = []

        result = GraderAgent().execute(state)

        self.assertEqual(result["verdict"], "insufficient")
        self.assertEqual(result["accepted_chunk_ids"], [])

        self.assertEqual(
            result["missing_information"],
            state["planner"]["subquestions"]
        )

        self.assertEqual(len(result["coverage"]), 2)

        for item in result["coverage"]:
            self.assertEqual(item["supporting_chunk_ids"], [])

    def test_empty_evidence_simple_question(self):
        state = new_state(
            "test-simple",
            "What is the transfer deadline?"
        )

        state["reranker"] = {"evidence": []}

        result = GraderAgent().execute(state)

        self.assertEqual(result["verdict"], "insufficient")
        self.assertEqual(result["accepted_chunk_ids"], [])

        self.assertEqual(
            result["missing_information"],
            [state["question"]]
        )

        self.assertEqual(len(result["coverage"]), 1)
        self.assertEqual(
            result["coverage"][0]["supporting_chunk_ids"],
            []
        )

    def test_missing_reranker_result(self):
        state = new_state(
            "test-missing-reranker",
            "What is the transfer deadline?"
        )

        with self.assertRaises(ContractError):
            GraderAgent().execute(state)


class Member06GradingTests(unittest.TestCase):

    def test_complete_evidence(self):
        state = example_state(
            "router",
            "planner",
            "retriever",
            "reranker"
        )

        evaluator = Mock(side_effect=[
            ["sample-1-c1"],
            ["sample-2-c1"]
        ])

        result = GraderAgent(
            evaluator=evaluator
        ).execute(state)

        expected = read("knowledge_turn.json")[
            "results"
        ]["grader"]

        self.assertEqual(result, expected)
        self.assertEqual(evaluator.call_count, 2)

    def test_missing_deadline(self):
        state = example_state(
            "router",
            "planner",
            "retriever",
            "reranker"
        )

        state["reranker"]["evidence"] = [
            hit
            for hit in state["reranker"]["evidence"]
            if hit["chunk"]["chunk_id"] != "sample-2-c1"
        ]

        evaluator = Mock(side_effect=[
            ["sample-1-c1"],
            []
        ])

        result = GraderAgent(
            evaluator=evaluator
        ).execute(state)

        expected = read("edge_cases.json")[
            "missing_deadline"
        ]["result"]

        self.assertEqual(result, expected)

    def test_unknown_chunk_id(self):
        state = example_state(
            "router",
            "planner",
            "retriever",
            "reranker"
        )

        evaluator = Mock(
            return_value=["fake-chunk-id"]
        )

        with self.assertRaises(ContractError):
            GraderAgent(
                evaluator=evaluator
            ).execute(state)

    def test_duplicate_chunk_ids(self):
        state = example_state(
            "router",
            "planner",
            "retriever",
            "reranker"
        )

        evaluator = Mock(side_effect=[
            ["sample-1-c1", "sample-1-c1"],
            ["sample-2-c1", "sample-2-c1"]
        ])

        result = GraderAgent(
            evaluator=evaluator
        ).execute(state)

        self.assertEqual(
            result["accepted_chunk_ids"],
            ["sample-1-c1", "sample-2-c1"]
        )

        self.assertEqual(
            result["coverage"][0]["supporting_chunk_ids"],
            ["sample-1-c1"]
        )

    def test_irrelevant_evidence_excluded(self):
        state = example_state(
            "router",
            "planner",
            "retriever",
            "reranker"
        )

        distractor = next(
            hit for hit in state["retriever"]["hits"]
            if hit["chunk"]["chunk_id"] == "sample-3-c1"
        )

        state["reranker"]["evidence"].append(distractor)

        evaluator = Mock(side_effect=[
            ["sample-1-c1"],
            ["sample-2-c1"]
        ])

        result = GraderAgent(
            evaluator=evaluator
        ).execute(state)

        self.assertEqual(result["verdict"], "sufficient")

        self.assertNotIn(
            "sample-3-c1",
            result["accepted_chunk_ids"]
        )

class Member06LLMEvaluatorTests(unittest.TestCase):

    def setUp(self):
        self.state = example_state(
            "router",
            "planner",
            "retriever",
            "reranker"
        )

        self.evidence = self.state["reranker"]["evidence"]

    def test_valid_model_response(self):

        completion = Mock(
            return_value=json.dumps({
                "supporting_chunk_ids": ["sample-2-c1"]
            })
        )

        evaluator = LLMEvidenceEvaluator(completion)

        result = evaluator(
            "What is the transfer deadline?",
            self.evidence
        )

        self.assertEqual(result, ["sample-2-c1"])
        completion.assert_called_once()

    def test_invalid_json_response(self):

        completion = Mock(
            return_value="This is not JSON."
        )

        evaluator = LLMEvidenceEvaluator(completion)

        with self.assertRaises(ContractError):
            evaluator(
                "What is the deadline?",
                self.evidence
            )

    def test_invalid_response_schema(self):

        completion = Mock(
            return_value='{"answer": "15 July"}'
        )

        evaluator = LLMEvidenceEvaluator(completion)

        with self.assertRaises(ContractError):
            evaluator(
                "What is the deadline?",
                self.evidence
            )

    def test_invalid_chunk_ids_type(self):

        completion = Mock(
            return_value='{"supporting_chunk_ids": 123}'
        )

        evaluator = LLMEvidenceEvaluator(completion)

        with self.assertRaises(ContractError):
            evaluator(
                "What is the deadline?",
                self.evidence
            )

    def test_empty_evidence_skips_model_call(self):

        completion = Mock()
        evaluator = LLMEvidenceEvaluator(completion)

        result = evaluator(
            "What is the deadline?",
            []
        )

        self.assertEqual(result, [])
        completion.assert_not_called()

    def test_prompt_contains_question_and_evidence(self):

        completion = Mock(
            return_value='{"supporting_chunk_ids": []}'
        )

        evaluator = LLMEvidenceEvaluator(completion)

        question = "What is the transfer deadline?"

        evaluator(question, self.evidence)

        system_prompt, user_prompt = completion.call_args.args

        payload = json.loads(user_prompt)

        self.assertEqual(payload["question"], question)

        self.assertEqual(
            len(payload["evidence"]),
            len(self.evidence)
        )

        self.assertEqual(
            payload["evidence"][0]["chunk_id"],
            self.evidence[0]["chunk"]["chunk_id"]
        )

        self.assertNotIn(
            "score",
            payload["evidence"][0]
        )

        self.assertIn(
            "Use only the provided evidence",
            system_prompt
        )

    def test_grader_with_llm_evaluator(self):

        completion = Mock(side_effect=[
            '{"supporting_chunk_ids": ["sample-1-c1"]}',
            '{"supporting_chunk_ids": ["sample-2-c1"]}'
        ])

        evaluator = LLMEvidenceEvaluator(completion)

        grader = GraderAgent(evaluator=evaluator)

        result = grader.execute(self.state)

        expected = read("knowledge_turn.json")[
            "results"
        ]["grader"]

        self.assertEqual(result, expected)
        self.assertEqual(completion.call_count, 2)


class Member06BatchTests(unittest.TestCase):

    def setUp(self):
        self.state = example_state(
            "router",
            "planner",
            "retriever",
            "reranker"
        )

    def test_batch_complete_evidence(self):

        completion = Mock(
            return_value=json.dumps({
                "coverage": [
                    {
                        "question_id": "q1",
                        "supporting_chunk_ids": [
                            "sample-1-c1"
                        ]
                    },
                    {
                        "question_id": "q2",
                        "supporting_chunk_ids": [
                            "sample-2-c1"
                        ]
                    }
                ]
            })
        )

        evaluator = LLMBatchEvidenceEvaluator(
            completion
        )

        result = GraderAgent(
            batch_evaluator=evaluator
        ).execute(self.state)

        expected = read("knowledge_turn.json")[
            "results"
        ]["grader"]

        self.assertEqual(result, expected)

        # Most important optimization check
        completion.assert_called_once()

    def test_batch_missing_deadline(self):

        self.state["reranker"]["evidence"] = [
            hit
            for hit in self.state["reranker"]["evidence"]
            if hit["chunk"]["chunk_id"] != "sample-2-c1"
        ]

        completion = Mock(
            return_value=json.dumps({
                "coverage": [
                    {
                        "question_id": "q1",
                        "supporting_chunk_ids": [
                            "sample-1-c1"
                        ]
                    },
                    {
                        "question_id": "q2",
                        "supporting_chunk_ids": []
                    }
                ]
            })
        )

        evaluator = LLMBatchEvidenceEvaluator(
            completion
        )

        result = GraderAgent(
            batch_evaluator=evaluator
        ).execute(self.state)

        expected = read("edge_cases.json")[
            "missing_deadline"
        ]["result"]

        self.assertEqual(result, expected)
        completion.assert_called_once()

    def test_batch_missing_question_id(self):

        completion = Mock(
            return_value=json.dumps({
                "coverage": [
                    {
                        "question_id": "q1",
                        "supporting_chunk_ids": [
                            "sample-1-c1"
                        ]
                    }
                ]
            })
        )

        evaluator = LLMBatchEvidenceEvaluator(
            completion
        )

        with self.assertRaises(ContractError):
            GraderAgent(
                batch_evaluator=evaluator
            ).execute(self.state)

    def test_batch_duplicate_question_id(self):

        completion = Mock(
            return_value=json.dumps({
                "coverage": [
                    {
                        "question_id": "q1",
                        "supporting_chunk_ids": []
                    },
                    {
                        "question_id": "q1",
                        "supporting_chunk_ids": []
                    }
                ]
            })
        )

        evaluator = LLMBatchEvidenceEvaluator(
            completion
        )

        with self.assertRaises(ContractError):
            GraderAgent(
                batch_evaluator=evaluator
            ).execute(self.state)

    def test_batch_out_of_order_questions(self):

        completion = Mock(
            return_value=json.dumps({
                "coverage": [
                    {
                        "question_id": "q2",
                        "supporting_chunk_ids": [
                            "sample-2-c1"
                        ]
                    },
                    {
                        "question_id": "q1",
                        "supporting_chunk_ids": [
                            "sample-1-c1"
                        ]
                    }
                ]
            })
        )

        evaluator = LLMBatchEvidenceEvaluator(
            completion
        )

        result = GraderAgent(
            batch_evaluator=evaluator
        ).execute(self.state)

        expected = read("knowledge_turn.json")[
            "results"
        ]["grader"]

        self.assertEqual(result, expected)

    def test_batch_unknown_chunk_id(self):

        completion = Mock(
            return_value=json.dumps({
                "coverage": [
                    {
                        "question_id": "q1",
                        "supporting_chunk_ids": [
                            "fake-chunk-id"
                        ]
                    },
                    {
                        "question_id": "q2",
                        "supporting_chunk_ids": []
                    }
                ]
            })
        )

        evaluator = LLMBatchEvidenceEvaluator(
            completion
        )

        with self.assertRaises(ContractError):
            GraderAgent(
                batch_evaluator=evaluator
            ).execute(self.state)

    def test_batch_empty_evidence(self):

        self.state["reranker"]["evidence"] = []

        completion = Mock()

        evaluator = LLMBatchEvidenceEvaluator(
            completion
        )

        result = GraderAgent(
            batch_evaluator=evaluator
        ).execute(self.state)

        self.assertEqual(
            result["verdict"],
            "insufficient"
        )

        self.assertEqual(
            result["missing_information"],
            self.state["planner"]["subquestions"]
        )

        completion.assert_not_called()

class Member06RobustnessTests(unittest.TestCase):

    def setUp(self):

        self.state = example_state(
            "router",
            "planner",
            "retriever",
            "reranker"
        )

    def test_grader_does_not_mutate_state(self):

        original_state = deepcopy(self.state)

        evaluator = Mock(return_value=[
            ["sample-1-c1"],
            ["sample-2-c1"]
        ])

        grader = GraderAgent(
            batch_evaluator=evaluator
        )

        grader.execute(self.state)

        self.assertEqual(
            self.state,
            original_state
        )

    def test_batch_simple_question_fallback(self):

        question = "What is the transfer deadline?"

        state = new_state(
            "simple-question-test",
            question
        )

        state["reranker"] = deepcopy(
            self.state["reranker"]
        )

        evaluator = Mock(return_value=[
            ["sample-2-c1"]
        ])

        result = GraderAgent(
            batch_evaluator=evaluator
        ).execute(state)

        evaluator.assert_called_once_with(
            [question],
            state["reranker"]["evidence"]
        )

        self.assertEqual(
            result["verdict"],
            "sufficient"
        )

        self.assertEqual(
            result["coverage"],
            [{
                "subquestion": question,
                "supporting_chunk_ids": [
                    "sample-2-c1"
                ]
            }]
        )

    def test_batch_unknown_question_id(self):

        completion = Mock(
            return_value=json.dumps({
                "coverage": [
                    {
                        "question_id": "q1",
                        "supporting_chunk_ids": [
                            "sample-1-c1"
                        ]
                    },
                    {
                        "question_id": "q999",
                        "supporting_chunk_ids": [
                            "sample-2-c1"
                        ]
                    }
                ]
            })
        )

        evaluator = LLMBatchEvidenceEvaluator(
            completion
        )

        with self.assertRaises(ContractError):

            GraderAgent(
                batch_evaluator=evaluator
            ).execute(self.state)

    def test_batch_invalid_json(self):

        completion = Mock(
            return_value="Invalid JSON response"
        )

        evaluator = LLMBatchEvidenceEvaluator(
            completion
        )

        with self.assertRaises(ContractError):

            GraderAgent(
                batch_evaluator=evaluator
            ).execute(self.state)

    def test_batch_result_length_mismatch(self):

        evaluator = Mock(return_value=[
            ["sample-1-c1"]
        ])

        with self.assertRaises(ContractError):

            GraderAgent(
                batch_evaluator=evaluator
            ).execute(self.state)

    def test_evaluator_failure_is_propagated(self):

        evaluator = Mock(
            side_effect=TimeoutError(
                "Model request timed out."
            )
        )

        with self.assertRaises(TimeoutError):

            GraderAgent(
                batch_evaluator=evaluator
            ).execute(self.state)

    def test_resolved_followup_question(self):

        self.state["question"] = (
            "And when is the deadline?"
        )

        resolved_question = (
            "What is the transfer deadline?"
        )

        self.state["planner"]["subquestions"] = [
            resolved_question
        ]

        completion = Mock(
            return_value=json.dumps({
                "coverage": [
                    {
                        "question_id": "q1",
                        "supporting_chunk_ids": [
                            "sample-2-c1"
                        ]
                    }
                ]
            })
        )

        evaluator = LLMBatchEvidenceEvaluator(
            completion
        )

        result = GraderAgent(
            batch_evaluator=evaluator
        ).execute(self.state)

        _, user_prompt = completion.call_args.args

        payload = json.loads(user_prompt)

        self.assertEqual(
            payload["questions"],
            [{
                "question_id": "q1",
                "question": resolved_question
            }]
        )

        self.assertEqual(
            result["verdict"],
            "sufficient"
        )

        self.assertEqual(
            result["accepted_chunk_ids"],
            ["sample-2-c1"]
        )

        self.assertEqual(
            result["missing_information"],
            []
        )
