#!/usr/bin/env python3
"""Interactive demo for Member 02 Router (+ Planner when needed).

Free Gemini setup (recommended):
  1. Create a key at https://aistudio.google.com/apikey
  2. export GEMINI_API_KEY='...'
  3. python scripts/demo_router.py

When the Router sets needs_plan=true, this demo also runs the Planner
so you can see subquestions and search queries.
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
from kbai.contracts import Turn, new_state
from kbai.llm import LLMError


def main() -> int:
    print("Member 02 · Router demo (Gemini / LLM + prompt)")
    print("If needs_plan=true, Planner runs next automatically.")
    print("Commands: /clear  /quit\n")

    history: list[Turn] = []
    router = RouterAgent()
    planner = PlannerAgent()

    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question in {"/quit", "/exit", "quit", "exit"}:
            return 0
        if question == "/clear":
            history.clear()
            print("(history cleared)\n")
            continue

        state = new_state("demo", question, history=history)
        try:
            routed = router.execute(state)
            state["router"] = routed
            print("router:")
            print(json.dumps(routed, indent=2, ensure_ascii=False))

            if routed.get("route") == "knowledge" and routed.get("needs_plan"):
                planned = planner.execute(state)
                print("planner:")
                print(json.dumps(planned, indent=2, ensure_ascii=False))
            elif routed.get("needs_plan"):
                print("(planner skipped: route is not knowledge)")
            else:
                print("(planner skipped: needs_plan=false)")
            print()
        except LLMError as exc:
            print(f"LLM error: {exc}")
            print("Get a free Gemini key: https://aistudio.google.com/apikey")
            print("Then: export GEMINI_API_KEY='...'\n")
            return 1

        history.append({"role": "user", "text": question})
        history.append(
            {
                "role": "assistant",
                "text": f"[router] {routed['route']}: {routed['reason']}",
            }
        )


if __name__ == "__main__":
    raise SystemExit(main())
