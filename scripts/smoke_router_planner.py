#!/usr/bin/env python3
"""Diverse live smoke checks for Router (+ Planner when needs_plan).

Usage:
  export GEMINI_API_KEY='...'
  python scripts/smoke_router_planner.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kbai.agents.planner import PlannerAgent
from kbai.agents.router import RouterAgent
from kbai.contracts import new_state
from kbai.llm import LLMError


CASES = [
    {
        "name": "greeting",
        "question": "Hey there",
        "history": [],
        "expect_route": "general",
        "expect_plan": False,
    },
    {
        "name": "world knowledge",
        "question": "What does GPA stand for in general?",
        "history": [],
        "expect_route": "general",
        "expect_plan": False,
    },
    {
        "name": "ambiguous deadline",
        "question": "When is the deadline?",
        "history": [],
        "expect_route": "clarify",
        "expect_plan": False,
    },
    {
        "name": "ambiguous documents",
        "question": "What documents do I need?",
        "history": [],
        "expect_route": "clarify",
        "expect_plan": False,
    },
    {
        "name": "ambiguous fee",
        "question": "How much does it cost?",
        "history": [],
        "expect_route": "clarify",
        "expect_plan": False,
    },
    {
        "name": "simple knowledge housing",
        "question": "Where do I submit the campus housing application?",
        "history": [],
        "expect_route": "knowledge",
        "expect_plan": False,
    },
    {
        "name": "simple knowledge scholarship",
        "question": "Who is eligible for the merit scholarship according to the policy?",
        "history": [],
        "expect_route": "knowledge",
        "expect_plan": False,
    },
    {
        "name": "compound transfer",
        "question": "Which documents do I need to transfer, and when is the deadline?",
        "history": [],
        "expect_route": "knowledge",
        "expect_plan": True,
        "plan_must_include": ["document", "deadline"],
    },
    {
        "name": "compound scholarship different wording",
        "question": "Tell me the scholarship eligibility rules as well as the application fee.",
        "history": [],
        "expect_route": "knowledge",
        "expect_plan": True,
        "plan_must_include": ["eligib", "fee"],
    },
    {
        "name": "compound visa",
        "question": "For a student visa renewal, what forms are required and where is the office?",
        "history": [],
        "expect_route": "knowledge",
        "expect_plan": True,
        "plan_must_include": ["form", "office"],
    },
    {
        "name": "follow-up rewrite exam",
        "question": "And the deadline?",
        "history": [
            {"role": "user", "text": "I need to register for the final exam."},
            {"role": "assistant", "text": "Exam registration is open in the portal."},
        ],
        "expect_route": "knowledge",
        "expect_rewrite": True,
    },
    {
        "name": "follow-up rewrite housing",
        "question": "What about the required forms?",
        "history": [
            {"role": "user", "text": "I want to apply for campus housing."},
            {"role": "assistant", "text": "Housing applications are handled by Student Services."},
        ],
        "expect_route": "knowledge",
        "expect_rewrite": True,
    },
    {
        "name": "unrelated history still clarify",
        "question": "When is the deadline?",
        "history": [
            {"role": "user", "text": "Give me a marketing strategy for a cafe."},
            {"role": "assistant", "text": "Focus on local SEO and loyalty discounts."},
        ],
        "expect_route": "clarify",
    },
]


def _ok(case, routed, planned, errors):
    name = case["name"]
    if routed["route"] != case["expect_route"]:
        errors.append(f"{name}: route={routed['route']} expected {case['expect_route']}")
    if "expect_plan" in case and bool(routed.get("needs_plan")) != case["expect_plan"]:
        errors.append(
            f"{name}: needs_plan={routed.get('needs_plan')} expected {case['expect_plan']}"
        )
    if "expect_rewrite" in case and bool(routed.get("needs_rewrite")) != case["expect_rewrite"]:
        errors.append(
            f"{name}: needs_rewrite={routed.get('needs_rewrite')} "
            f"expected {case['expect_rewrite']}"
        )
    if case.get("expect_plan") and planned is not None:
        blob = " ".join(planned["subquestions"] + planned["search_queries"]).lower()
        if len(planned["subquestions"]) < 2 or len(planned["search_queries"]) < 2:
            errors.append(f"{name}: planner did not split into >=2 parts: {planned}")
        for token in case.get("plan_must_include", []):
            if token.lower() not in blob:
                errors.append(f"{name}: planner missing token {token!r} in {planned}")


def main() -> int:
    router = RouterAgent()
    planner = PlannerAgent()
    errors: list[str] = []

    print(f"Running {len(CASES)} diverse smoke cases...\n")
    for case in CASES:
        state = new_state("smoke", case["question"], history=case["history"])
        try:
            routed = router.execute(state)
            state["router"] = routed
            planned = None
            if routed.get("route") == "knowledge" and routed.get("needs_plan"):
                planned = planner.execute(state)
        except LLMError as exc:
            print(f"FAIL {case['name']}: {exc}")
            return 1

        _ok(case, routed, planned, errors)
        status = "OK" if not any(e.startswith(case["name"] + ":") for e in errors) else "CHECK"
        print(f"[{status}] {case['name']}")
        print(f"  Q: {case['question']}")
        print(f"  router: route={routed['route']} plan={routed['needs_plan']} "
              f"rewrite={routed['needs_rewrite']}")
        if planned:
            print(f"  planner: {json.dumps(planned, ensure_ascii=False)}")
        print()

    if errors:
        print("Mismatches:")
        for err in errors:
            print(" -", err)
        print(f"\n{len(errors)} issue(s). Review prompt/cases.")
        return 1

    print("All smoke cases matched expectations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
