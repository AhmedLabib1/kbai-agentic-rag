"""Offline checks of evaluation bookkeeping, never a live-model success claim."""
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kbai.agents.generator import ABSTENTION_TEXT
from kbai.contracts import State
from kbai.validation import validate
from scripts.check_generator_live import (
    BudgetExhausted, RequestMeter, build_cases, evaluate_case, redact, run, summarize,
)


class GeneratorEvaluationTests(unittest.TestCase):
    def case(self, cid):
        return next(c for c in build_cases() if c.case_id == cid)

    def answer(self, text="The museum closes at 18:30 [museum-hours]."):
        return json.dumps(dict(kind="document", text=text, cited_chunk_ids=["museum-hours"]))

    def test_fixture_manifest_has_required_categories_and_valid_states(self):
        cases = build_cases()
        self.assertEqual(len(cases), 17)
        self.assertEqual(len({c.case_id for c in cases}), 17)
        for case in cases:
            validate(State, case.state)
            self.assertTrue(case.expected_behavior)
            self.assertTrue(case.expected_facts or case.expect_abstention)

    def test_offline_run_executes_two_real_deterministic_abstentions(self):
        with patch("scripts.check_generator_live.live_dependency",
                   return_value=(None, dict(shared_client_available=False, credential_configured=False), ["Unavailable"])):
            report = run()
        self.assertEqual(report["summary"]["pass"], 2)
        self.assertEqual(report["summary"]["skipped"], 15)
        self.assertEqual(report["summary"]["api_request_attempts"], 0)
        self.assertEqual(report["summary"]["model_json_compliance"]["denominator"], 0)
        for row in report["cases"]:
            self.assertEqual(row["client_invocations"], 0)
            if row["status"] == "pass":
                self.assertEqual(row["actual_generated_answer"], ABSTENTION_TEXT)
                self.assertTrue(row["abstention_matches_expectation"])

    def test_deterministic_cases_never_invoke_completion(self):
        def forbidden(*args):
            self.fail("No model call expected")
        for cid in ("G05", "G17"):
            self.assertEqual(evaluate_case(self.case(cid), forbidden)["status"], "pass")

    def test_valid_lexical_answer_still_requires_semantic_review(self):
        row = evaluate_case(self.case("G01"), lambda *args: self.answer())
        self.assertEqual(row["status"], "needs_manual_review")
        self.assertTrue(row["json_schema_valid"])
        self.assertTrue(row["citation_valid"])
        self.assertTrue(row["factual_coverage_checks"][0]["lexical_match"])
        self.assertEqual(row["api_call_count"], 0)  # Controlled response, no HTTP.

    def test_lexical_mismatch_is_uncertain_not_automatic_semantic_failure(self):
        row = evaluate_case(self.case("G01"), lambda *args: self.answer("Closing is half past six in the evening [museum-hours]."))
        self.assertEqual(row["status"], "needs_manual_review")
        self.assertFalse(row["factual_coverage_checks"][0]["lexical_match"])

    def test_ids_do_not_satisfy_factual_regexes(self):
        case = self.case("G01")
        case.expected_facts = [("not a fact in prose", "museum-hours")]
        row = evaluate_case(case, lambda *args: self.answer())
        self.assertFalse(row["factual_coverage_checks"][0]["lexical_match"])

    def test_invalid_json_and_schema_are_model_output_failures(self):
        for raw in ("not json", "null", "[]", '{}', '{"kind":"document","text":"x","cited_chunk_ids":"bad"}'):
            with self.subTest(raw=raw):
                row = evaluate_case(self.case("G01"), lambda *args: raw)
                self.assertEqual(row["status"], "fail")
                self.assertEqual(row["failure_category"], "model_output_validation")
                self.assertFalse(row["json_schema_valid"])

    def test_invalid_citations_are_distinct_from_schema_failure(self):
        raw = json.dumps(dict(kind="document", text="Closes at 18:30 [unknown].", cited_chunk_ids=["unknown"]))
        row = evaluate_case(self.case("G01"), lambda *args: raw)
        self.assertTrue(row["json_schema_valid"])
        self.assertFalse(row["citation_valid"])
        self.assertEqual(row["failure_category"], "model_output_validation")

    def test_api_failure_is_not_a_model_quality_failure_or_json_denominator(self):
        def broken(*args):
            raise RuntimeError("sensitive provider detail")
        row = evaluate_case(self.case("G01"), broken)
        self.assertEqual(row["failure_category"], "api_error")
        self.assertNotIn("sensitive", row["explanation"])
        summary = summarize([row])
        self.assertEqual(summary["api_errors"], 1)
        self.assertEqual(summary["model_quality_failures"], 0)
        self.assertEqual(summary["json_compliance"]["denominator"], 0)

    def test_model_abstention_and_underanswer_are_scored_separately(self):
        raw = json.dumps(dict(kind="document", text=ABSTENTION_TEXT, cited_chunk_ids=[]))
        self.assertEqual(evaluate_case(self.case("G06"), lambda *args: raw)["status"], "pass")
        row = evaluate_case(self.case("G01"), lambda *args: raw)
        self.assertEqual(row["failure_category"], "model_quality")

    def test_request_meter_counts_fallbacks_and_enforces_global_budget(self):
        meter = RequestMeter(2)
        calls = []
        def original(url, payload, headers=None):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("temporary failure")
            return dict(modelVersion="returned-version", usageMetadata=dict(totalTokenCount=12))
        measured = meter.wrap(original)
        url = "https://example.invalid/models/requested-model:generateContent?key=never-record-this"
        with self.assertRaises(RuntimeError):
            measured(url, {})
        measured(url, {})
        with self.assertRaises(BudgetExhausted):
            measured(url, {})
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(meter.attempts), 2)
        self.assertEqual(meter.attempts[1]["returned_model"], "returned-version")
        self.assertEqual(meter.attempts[1]["token_usage"], {"totalTokenCount": 12})
        self.assertNotIn("never-record-this", json.dumps(meter.attempts))

    def test_live_wiring_uses_existing_chat_and_restores_http_helper(self):
        calls = []
        def http(url, payload, headers=None):
            calls.append(1)
            return dict(modelVersion="observed-version", usageMetadata=dict(totalTokenCount=20),
                        text=self.answer())
        module = SimpleNamespace(_http_json=http)
        def chat(system, user, *, provider, temperature):
            self.assertEqual(provider, "gemini")
            self.assertEqual(temperature, 0.0)
            return module._http_json("https://example.invalid/models/example:generateContent", {})["text"]
        module.chat = chat
        with patch("scripts.check_generator_live.live_dependency", return_value=(
                module, dict(shared_client_available=True, credential_configured=True), [])):
            report = run(live=True, max_api_calls=1, case_ids=["G01", "G02"])
        self.assertIs(module._http_json, http)
        self.assertEqual(len(calls), 1)
        self.assertEqual(report["summary"]["api_request_attempts"], 1)
        self.assertEqual(report["cases"][0]["model_id"], "observed-version")
        self.assertEqual(report["cases"][0]["token_usage"], {"totalTokenCount": 20})
        self.assertEqual(report["cases"][1]["status"], "skipped")
        self.assertEqual(report["cases"][1]["failure_category"], "request_budget")

    def test_rates_exclude_unexecuted_cases(self):
        answered = evaluate_case(self.case("G01"), lambda *args: self.answer())
        skipped = evaluate_case(self.case("G02"), skip_reason="no client")
        summary = summarize([answered, skipped])
        self.assertEqual(summary["citation_validity"], dict(numerator=1, denominator=1, rate=1.0))
        self.assertEqual(summary["latency_denominator"], 1)

    def test_reports_redact_known_secrets_and_key_query_parameters(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "sensitive-test-value"}):
            safe = redact({"answer": "sensitive-test-value", "nested": ["https://host?key=another-value&x=1"]})
        self.assertNotIn("sensitive-test-value", json.dumps(safe))
        self.assertNotIn("another-value", json.dumps(safe))


if __name__ == "__main__":
    unittest.main()
