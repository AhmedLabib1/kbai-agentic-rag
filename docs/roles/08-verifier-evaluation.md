# Member 08 · Verifier & evaluation

Answer verification and evaluation. Work on `member/08-verifier-evaluation` and open a pull request into `main`.

## Your assignment

Build a supported answer, a draft that misquotes available evidence and a case with genuinely missing evidence. Define the reference dataset and documented correctness rubric. Implement the three baselines.

## Files to work in

- [kbai/agents/verifier.py](../../kbai/agents/verifier.py)
- [kbai/evaluation/](../../kbai/evaluation/)
- [tests/test_member_08.py](../../tests/test_member_08.py)

## Inputs and outputs

Read state.generator, original question, subquestions, accepted evidence, cited IDs and route.

Return VerifierResult with pass, revise_answer or retrieve_more and a short reason. Implement the Evaluator port.

Member 7 supplies the draft. Member 1 handles verification outcomes and shows the evaluation view. Coordinate reference evidence with member 4.

## First local test

From the repository root, run `python -m unittest tests.test_member_08 -v`. This checks the example wire format. Add behavioral tests there as you implement the role. The initial agent methods raise `NotImplementedError`.

Use [the shared example](../../examples/knowledge_turn.json) as sample input. [The contract guide](../CONTRACTS.md) covers field semantics, retry ownership and IDs.

## Acceptance checks for your PR

The three cases lead to three different verification decisions. Compare direct LLM, one-pass traditional RAG and agentic RAG using identical questions and models where applicable. Record correctness, faithfulness, ID validity, latency, calls, rounds and available token counts. Show failed cases.

## Give this branch to GPT

Attach the branch files or run `python scripts/handoff.py 08` to write one context file. Prompt: “I am member 08 on member/08-verifier-evaluation. Read this role and the shared contracts. Identify what is already implemented, implement my first milestone in my files, and run my tests. The PR targets main.”
