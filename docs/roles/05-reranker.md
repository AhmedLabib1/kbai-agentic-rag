# Member 05 · Reranker

Passage reranking. Work on `member/05-reranker` and open a pull request into `main`.

## Your assignment

Use the fixture candidate list. Add a distractor ranked above the correct passage. Implement scoring against the question or subquestions and keep a configurable smaller shortlist when possible.

## Files to work in

- [kbai/agents/reranker.py](../../kbai/agents/reranker.py)
- [tests/test_member_05.py](../../tests/test_member_05.py)

## Inputs and outputs

Read state.question, planner.subquestions when present and retriever.hits.

Return RerankerResult.evidence, an ordered subset of retrieved hits with relevance scores. Preserve source metadata and ID.

Member 4 supplies candidate hits. Member 6 grades the shortlist.

## First local test

From the repository root, run `python -m unittest tests.test_member_05 -v`. This checks the example wire format. Add behavioral tests there as you implement the role. The initial agent methods raise `NotImplementedError`.

Use [the shared example](../../examples/knowledge_turn.json) as sample input. [The contract guide](../CONTRACTS.md) covers field semantics, retry ownership and IDs.

## Acceptance checks for your PR

Relevant evidence moves above the distractor. Repeated IDs collapse. Empty input returns an empty list. No new source IDs appear. Results may legitimately be shorter than the requested count.

## Give this branch to GPT

Attach the branch files or run `python scripts/handoff.py 05` to write one context file. Prompt: “I am member 05 on member/05-reranker. Read this role and the shared contracts. Identify what is already implemented, implement my first milestone in my files, and run my tests. The PR targets main.”
