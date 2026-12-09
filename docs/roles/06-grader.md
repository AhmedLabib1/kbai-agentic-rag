# Member 06 · Evidence Grader

Evidence grading and gap detection. Work on `member/06-grader` and open a pull request into `main`.

## Your assignment

Start with the complete and incomplete fixture cases. Map each subquestion to the chunks which actually support it. Treat a simple unplanned question as one subquestion.

## Files to work in

- [kbai/agents/grader.py](../../kbai/agents/grader.py)
- [tests/test_member_06.py](../../tests/test_member_06.py)

## Inputs and outputs

Read state.question, planner.subquestions if set and reranker.evidence.

Return GraderResult with verdict, accepted_chunk_ids, per-subquestion coverage and missing_information.

Member 1 chooses retry or generation. Member 3 targets missing items. Member 7 consumes accepted evidence.

## First local test

From the repository root, run `python -m unittest tests.test_member_06 -v`. This checks the example wire format. Add behavioral tests there as you implement the role. The initial agent methods raise `NotImplementedError`.

Use [the shared example](../../examples/knowledge_turn.json) as sample input. [The contract guide](../CONTRACTS.md) covers field semantics, retry ownership and IDs.

## Acceptance checks for your PR

Removing the deadline passage changes sufficient to insufficient and identifies what is missing. An unrelated passage is rejected. Accepted and supporting IDs belong to current evidence.

## Give this branch to GPT

Attach the branch files or run `python scripts/handoff.py 06` to write one context file. Prompt: “I am member 06 on member/06-grader. Read this role and the shared contracts. Identify what is already implemented, implement my first milestone in my files, and run my tests. The PR targets main.”
