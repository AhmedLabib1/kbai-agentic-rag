
"""Run live Evidence Grader tests using Gemini."""

import argparse
import os
import math

from pathlib import Path
from pprint import pprint
from time import perf_counter, sleep

from dotenv import load_dotenv
from google import genai
from google.genai import types

from kbai.agents.grader import (
    GraderAgent,
    LLMBatchEvidenceEvaluator
)

from kbai.agents.grader_gemini import (
    make_gemini_completion
)

from tests.examples import example_state, read

from tests.grader_semantic_cases import (
    SEMANTIC_CASES,
    build_semantic_case
)


# ==========================================
# Result Normalization
# ==========================================

def normalize_result(result):

    return {
        "verdict": result["verdict"],

        "accepted_chunk_ids": sorted(
            result["accepted_chunk_ids"]
        ),

        "coverage": [
            {
                "subquestion": item["subquestion"],

                "supporting_chunk_ids": sorted(
                    item["supporting_chunk_ids"]
                )
            }
            for item in result["coverage"]
        ],

        "missing_information": result[
            "missing_information"
        ]
    }


# ==========================================
# Run Individual Test Case
# ==========================================

def run_case(
    name,
    grader,
    state,
    expected
):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    start = perf_counter()

    try:
        result = grader.execute(state)

    except Exception as error:

        elapsed = perf_counter() - start

        print("\nError type:", type(error).__name__)
        print("Error message:", str(error))
        print(
            "Execution time:",
            round(elapsed, 3),
            "seconds"
        )
        print("Status: ERROR")

        return "ERROR"

    elapsed = perf_counter() - start

    print("\nQuestion:")
    print(state["question"])

    print("\nActual Result:")
    pprint(result, sort_dicts=False)

    print("\nExpected Result:")
    pprint(expected, sort_dicts=False)

    passed = (
        normalize_result(result)
        == normalize_result(expected)
    )

    status = "PASSED" if passed else "FAILED"

    print(
        "\nExecution time:",
        round(elapsed, 3),
        "seconds"
    )

    print("Status:", status)

    return status


# ==========================================
# Main Evaluation Pipeline
# ==========================================

def main():

    # --------------------------------------
    # Step 1: Parse command-line arguments
    # --------------------------------------

    parser = argparse.ArgumentParser(
        description="Live Evidence Grader evaluation"
    )

    parser.add_argument(
        "--advanced",
        action="store_true",
        help="Run unseen semantic evaluation cases"
    )

    parser.add_argument(
        "--case",
        nargs="+",
        choices=[
            case["id"]
            for case in SEMANTIC_CASES
        ],
        help="Run specific semantic test cases"
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=15.0,
        help="Delay between semantic test cases in seconds"
    )

    args = parser.parse_args()

    if not math.isfinite(args.interval) or args.interval < 0:
        parser.error(
            "--interval must be finite and non-negative"
        )

    # --------------------------------------
    # Step 2: Load environment variables
    # --------------------------------------

    root = Path(__file__).resolve().parents[1]

    load_dotenv(root / ".env")

    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing."
        )

    if not model_name:
        raise RuntimeError(
            "GEMINI_MODEL is missing."
        )

    print("Model:", model_name)

    # --------------------------------------
    # Step 3: Initialize Gemini Client
    # --------------------------------------

    client = genai.Client(
        api_key=api_key,

        http_options=types.HttpOptions(
            timeout=60000,

            retry_options=types.HttpRetryOptions(
                attempts=3,
                initial_delay=2.0,
                max_delay=10.0,
                exp_base=2.0,
                jitter=1.0,

                http_status_codes=[
                    500,
                    502,
                    503,
                    504
                ]
            )
        )
    )

    try:

        # ----------------------------------
        # Step 4: Initialize Evidence Grader
        # ----------------------------------

        completion = make_gemini_completion(
            client,
            model_name,
            batch=True
        )

        evaluator = LLMBatchEvidenceEvaluator(
            completion=completion
        )

        grader = GraderAgent(
            batch_evaluator=evaluator
        )

        print("Grading mode: BATCH")

        results = []

        # ----------------------------------
        # Step 5: Advanced Semantic Tests
        # ----------------------------------

        if args.advanced or args.case:

            print(
                "Evaluation suite: ADVANCED SEMANTIC"
            )

            selected_cases = [
                case
                for case in SEMANTIC_CASES
                if not args.case
                or case["id"] in args.case
            ]

            print(
                "Selected cases:",
                len(selected_cases)
            )

            print(
                "Request interval:",
                args.interval,
                "seconds"
            )

            for index, case in enumerate(selected_cases):

                state, expected = build_semantic_case(
                    case
                )

                status = run_case(
                    f"{case['id']} - {case['name']}",
                    grader,
                    state,
                    expected
                )

                results.append(status)

                # Pace requests to reduce rate-limit errors.
                if (
                    index < len(selected_cases) - 1
                    and args.interval > 0
                    and selected_cases[index + 1]["evidence"]
                ):

                    print(
                        f"\nRequest pacing: "
                        f"{args.interval} seconds..."
                    )

                    sleep(args.interval)

        # ----------------------------------
        # Step 6: Original Smoke Tests
        # ----------------------------------

        else:

            print("Evaluation suite: SMOKE TESTS")

            # Test 1: Complete Evidence

            state = example_state(
                "router",
                "planner",
                "retriever",
                "reranker"
            )

            expected = read(
                "knowledge_turn.json"
            )["results"]["grader"]

            results.append(
                run_case(
                    "TEST 1 - COMPLETE EVIDENCE",
                    grader,
                    state,
                    expected
                )
            )

            # Test 2: Missing Deadline

            state = example_state(
                "router",
                "planner",
                "retriever",
                "reranker"
            )

            state["reranker"]["evidence"] = [
                hit
                for hit in state["reranker"]["evidence"]
                if hit["chunk"]["chunk_id"]
                != "sample-2-c1"
            ]

            expected = read(
                "edge_cases.json"
            )["missing_deadline"]["result"]

            results.append(
                run_case(
                    "TEST 2 - MISSING DEADLINE",
                    grader,
                    state,
                    expected
                )
            )

        # ----------------------------------
        # Step 7: Final Evaluation Summary
        # ----------------------------------

        print("\n" + "=" * 60)
        print("LIVE TEST SUMMARY")
        print("=" * 60)

        total = len(results)

        passed = results.count("PASSED")
        failed = results.count("FAILED")
        errors = results.count("ERROR")

        completed = passed + failed

        accuracy = (
            passed / completed * 100
            if completed
            else 0.0
        )

        completion_rate = (
            completed / total * 100
            if total
            else 0.0
        )

        overall_pass_rate = (
            passed / total * 100
            if total
            else 0.0
        )

        print("Total:", total)
        print("Passed:", passed)
        print("Failed:", failed)
        print("Errors:", errors)

        print(
            "Exact Match Accuracy:",
            f"{accuracy:.2f}%"
            if completed
            else "N/A"
        )

        print(
            "Execution Completion Rate:",
            f"{completion_rate:.2f}%"
        )

        print(
            "Overall Pass Rate:",
            f"{overall_pass_rate:.2f}%"
        )

        return (
            0
            if total > 0 and passed == total
            else 1
        )

    finally:

        # Always release the Gemini client.
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
