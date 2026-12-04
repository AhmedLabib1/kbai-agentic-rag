# Member 07 · Generator & memory

كتابة الإجابة وإدارة سجل المحادثة · `member/07-generator-memory` → pull request into `main`.

## Your assignment

Generate a cited draft from the accepted evidence. Label a general answer in the UI. Deduplicate evidence, enforce the word budget and store completed turns by session ID.

## Files to work in

- [kbai/agents/generator.py](../../kbai/agents/generator.py)
- [kbai/memory/](../../kbai/memory/)
- [tests/test_member_07.py](../../tests/test_member_07.py)

## Inputs and outputs

Read state.router.route, question, session history, accepted chunks, context budget and verifier feedback.

Return GeneratorResult with kind, text and cited_chunk_ids. Implement the Memory port with separate sessions.

Member 6 selects evidence. Member 8 checks the draft. Member 1 uses session history and displays source excerpts.

## First local test

From the repository root, run `python -m unittest tests.test_member_07 -v`. This checks the example wire format. Add behavioral tests there as you implement the role. The initial agent methods raise `NotImplementedError`.

Use [the shared example](../../examples/knowledge_turn.json) as sample input. [The contract guide](../CONTRACTS.md) covers field semantics, retry ownership and IDs.

## Acceptance checks for your PR

All document claims cite accepted IDs present in the actual context. General answers have no citations. Two sessions stay isolated and clearing one leaves the other intact. Revise an answer from verifier feedback.

## Give this branch to GPT

Attach the branch files or run `python scripts/handoff.py 07` to write one context file. Prompt: “I am member 07 on member/07-generator-memory. Read this role and the shared contracts. Identify what is already implemented, implement my first milestone in my files, and run my tests. The PR targets main.”
