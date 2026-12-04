import json
import unittest

from kbai.base import BaseAgent
from kbai.contracts import (RESULT_TYPES, RetrieverResult, RouterResult, SearchRequest,
                            Settings, State, new_state)
from kbai.tools import ToolRegistry
from kbai.validation import ContractError, parse_model_result, validate, validate_result
from tests.examples import example_state, read


class SharedContractTests(unittest.TestCase):
    def test_all_example_results_have_declared_shapes(self):
        results = read("knowledge_turn.json")["results"]
        self.assertEqual(set(RESULT_TYPES), set(results))
        for name, result in results.items():
            with self.subTest(agent=name):
                validate_result(name, result)

    def test_all_alternate_results_are_valid(self):
        for case in read("edge_cases.json").values():
            validate_result(case["agent"], case["result"])

    def test_state_accepts_partial_pipeline(self):
        state = example_state("router", "planner", "retriever", "reranker")
        validate(State, state)
        self.assertIsNone(state["grader"])

    def test_new_turns_have_independent_state(self):
        first = new_state("session-1", "hello")
        second = new_state("session-2", "hi")
        first["attempted_queries"].append("old query")
        first["settings"]["top_k"] = 2
        self.assertEqual(second["attempted_queries"], [])
        self.assertEqual(second["settings"]["top_k"], 5)

    def test_invalid_model_output_fails(self):
        with self.assertRaises(ValueError):
            parse_model_result("router", "invalid JSON")
        with self.assertRaises(ContractError):
            parse_model_result("router", json.dumps({"route": "other"}))

    def test_execute_validates_the_agent_result(self):
        class BrokenRouter(BaseAgent[RouterResult]):
            name = "router"

            def run(self, state):
                return {"route": "other"}

        with self.assertRaises(ContractError):
            BrokenRouter().execute(new_state("s", "hello"))

    def test_chunk_settings_require_bounded_overlap(self):
        settings = new_state("s", "q")["settings"]
        settings["overlap"] = settings["chunk_size"]
        with self.assertRaises(ContractError):
            validate(Settings, settings)

    def test_search_tool_errors_are_distinct_from_empty_results(self):
        tools = ToolRegistry()
        params = {"queries": ["date"], "top_k": 5, "mode": "hybrid"}
        tools.register("search", SearchRequest, RetrieverResult, lambda request: {"hits": []})
        self.assertEqual(tools.call("search", params), {"ok": True, "result": {"hits": []}})
        self.assertEqual(tools.call("search", dict(params, queries=[]))["error"]["code"], "invalid_params")
        self.assertEqual(tools.call("missing", params)["error"]["code"], "unknown_tool")

    def test_invalid_tool_result_is_structured(self):
        tools = ToolRegistry()
        tools.register("search", SearchRequest, RetrieverResult, lambda request: {"hits": "bad"})
        response = tools.call("search", {"queries": ["date"], "top_k": 1, "mode": "semantic"})
        self.assertEqual(response["error"]["code"], "invalid_result")
