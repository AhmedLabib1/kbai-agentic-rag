# Member 03 · Planner & Query Rewriter

Search planning and query rewriting. Work on `member/03-planner-rewriter` and open a pull request into `main`.

## Your assignment

Separate two requested facts into two subquestions. Rewrite an isolated follow-up using its session history. After a failed search target missing_information and exclude already attempted equivalent queries.

## Files to work in

- [kbai/agents/planner.py](../../kbai/agents/planner.py)
- [kbai/agents/query_rewriter.py](../../kbai/agents/query_rewriter.py)
- [tests/test_member_03.py](../../tests/test_member_03.py)

## Inputs and outputs

Read state.question, history, router hints, previous plan, attempted_queries, grade and verifier reason.

Return PlannerResult with subquestions and initial search queries. Return RewriterResult with revised queries when requested.

Members 1 and 4 use the plan and revised queries. Member 6 grades coverage against the subquestions.

## First local test

From the repository root, run `python -m unittest tests.test_member_03 -v`. This checks the example wire format. Add behavioral tests there as you implement the role. The initial agent methods raise `NotImplementedError`.

Use [the shared example](../../examples/knowledge_turn.json) as sample input. [The contract guide](../CONTRACTS.md) covers field semantics, retry ownership and IDs.

## Acceptance checks for your PR

Simple and compound questions get appropriate plans. An unresolved reference goes back for clarification through the supervisor. On retry, search for the missing fact. With no new query available return an empty queries list and let the supervisor stop or change strategy.

## Give this branch to GPT

Attach the branch files or run `python scripts/handoff.py 03` to write one context file. Prompt: “I am member 03 on member/03-planner-rewriter. Read this role and the shared contracts. Identify what is already implemented, implement my first milestone in my files, and run my tests. The PR targets main.”
