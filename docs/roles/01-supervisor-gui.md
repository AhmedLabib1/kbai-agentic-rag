# Member 01 · Supervisor, integration & GUI

Supervisor, integration, and user interface. Work on `member/01-supervisor-gui` and open a pull request into `main`.

## Your assignment

Start with clarification, general and simple knowledge routes. Drive them with injected fixture agents. Bind the six views to service ports. Then implement complex questions, rewrite on missing coverage, revisions and bounded failures.

## Files to work in

- [kbai/agents/supervisor.py](../../kbai/agents/supervisor.py)
- [kbai/app/](../../kbai/app/)
- [tests/test_member_01.py](../../tests/test_member_01.py)

## Inputs and outputs

Read state.question, latest agent results, counters, last_error and events.

Return SupervisorResult. Return the next worker or a terminal outcome. In the run loop apply worker results to state and log execution events.

Members 4, 7 and 8 supply KnowledgeBase, Memory and Evaluator. Wire registered search to member 4, and drive all agents through BaseAgent.execute.

## First local test

From the repository root, run `python -m unittest tests.test_member_01 -v`. This checks the example wire format. Add behavioral tests there as you implement the role. The initial agent methods raise `NotImplementedError`.

Use [the shared example](../../examples/knowledge_turn.json) as sample input. [The contract guide](../CONTRACTS.md) covers field semantics, retry ownership and IDs.

## Acceptance checks for your PR

Clarification stops before retrieval. General runs generator and verifier only after routing. A missing deadline triggers another search. Misused evidence returns to generator. All loops terminate, including tool errors. The activity screen reports the actual order, summaries, durations and errors.

## Give this branch to GPT

Attach the branch files or run `python scripts/handoff.py 01` to write one context file. Prompt: “I am member 01 on member/01-supervisor-gui. Read this role and the shared contracts. Identify what is already implemented, implement my first milestone in my files, and run my tests. The PR targets main.”
