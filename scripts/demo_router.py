#!/usr/bin/env python3
"""Interactive demo for Member 02 Router (real LLM prompt).

Free Gemini setup (recommended):
  1. Create a key at https://aistudio.google.com/apikey
  2. export GEMINI_API_KEY='...'
  3. python scripts/demo_router.py

Optional:
  export KBAI_MODEL=gemini-flash-lite-latest
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kbai.agents.router import RouterAgent
from kbai.contracts import Turn, new_state
from kbai.llm import LLMError


def main() -> int:
    print("Member 02 · Router demo (Gemini / LLM + prompt)")
    print("Type a question. Commands: /clear  /quit")
    print("History is kept in-session so follow-ups can be tested.\n")

    history: list[Turn] = []
    agent = RouterAgent()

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

        try:
            result = agent.execute(new_state("demo", question, history=history))
        except LLMError as exc:
            print(f"LLM error: {exc}")
            print("Get a free Gemini key: https://aistudio.google.com/apikey")
            print("Then: export GEMINI_API_KEY='...'\n")
            return 1

        print(json.dumps(result, indent=2, ensure_ascii=False))
        print()
        history.append({"role": "user", "text": question})
        history.append(
            {
                "role": "assistant",
                "text": f"[router] {result['route']}: {result['reason']}",
            }
        )


if __name__ == "__main__":
    raise SystemExit(main())
