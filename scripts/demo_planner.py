#!/usr/bin/env python3
"""Interactive demo for the Planner agent (Gemini / LLM + prompt).

  export GEMINI_API_KEY='...'
  python scripts/demo_planner.py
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
    print("Planner demo (runs Router first for hints, then Planner)")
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
            planned = planner.execute(state)
        except LLMError as exc:
            print(f"LLM error: {exc}")
            print("export GEMINI_API_KEY='...'\n")
            return 1

        print("router:", json.dumps(routed, indent=2, ensure_ascii=False))
        print("planner:", json.dumps(planned, indent=2, ensure_ascii=False))
        print()
        history.append({"role": "user", "text": question})
        history.append(
            {
                "role": "assistant",
                "text": (
                    f"[router] {routed['route']} plan={routed['needs_plan']} "
                    f"rewrite={routed['needs_rewrite']}; "
                    f"[planner] {len(planned['subquestions'])} subquestions"
                ),
            }
        )


if __name__ == "__main__":
    raise SystemExit(main())
