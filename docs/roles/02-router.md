# Member 02 · Router

Question routing. Work on `member/02-router` and open a pull request into `main`.

## Your assignment

Implement the three route decisions and add one new question for each. Set plan/rewrite hints for complex requests and references that history can resolve. A clarification question should ask for the missing detail.

## Files to work in

- [kbai/agents/router.py](../../kbai/agents/router.py)
- [tests/test_member_02.py](../../tests/test_member_02.py)

## Inputs and outputs

Read state.question and earlier turns from the same session.

Return RouterResult with route, needs_plan, needs_rewrite, reason and optional clarification_question.

Member 1 consumes the route and hints. Member 3 receives the question and history on the knowledge path.

## First local test

From the repository root, run `python -m unittest tests.test_member_02 -v`. This checks the example wire format. Add behavioral tests there as you implement the role. The initial agent methods raise `NotImplementedError`.

Use [the shared example](../../examples/knowledge_turn.json) as sample input. [The contract guide](../CONTRACTS.md) covers field semantics, retry ownership and IDs.

## Acceptance checks for your PR

A greeting or general question, a document question, and an ambiguous standalone question take different routes. A follow-up with sufficient history can continue. Each route includes a short reason.

## Give this branch to GPT

Attach the branch files or run `python scripts/handoff.py 02` to write one context file. Prompt: “I am member 02 on member/02-router. Read this role and the shared contracts. Identify what is already implemented, implement my first milestone in my files, and run my tests. The PR targets main.”
