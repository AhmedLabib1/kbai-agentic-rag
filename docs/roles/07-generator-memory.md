# Member 07 · Generator & memory

Answer generation and conversation history. Work on `member/07-generator-memory` and open a pull request into `main`.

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

## Member 07 implementation and integration notes

### Required evidence and word budgeting

`build_context` in `kbai/agents/generator.py` resolves accepted IDs against the
actual reranker output, deduplicating by ID with the first occurrence winning.
Blank source text and IDs that cannot be represented as citation markers are
excluded. Whitespace-delimited word counts are computed once per candidate.

Every ID in each coverage row's `supporting_chunk_ids` is jointly required.
They are not alternative passages. The union of these IDs is reserved before
optional accepted evidence. Missing/rejected/blank required chunks, empty
coverage/support, or a required set exceeding `context_budget` produce no
context. Otherwise optional whole chunks are added in reranker order when they
fit. Final context also follows reranker order. Source text is never truncated
or rewritten. Coverage checking requires a nonempty support set that is a
subset of selected, accepted, nonblank evidence, plus a sufficient grade and
coverage for every planned subquestion.

The budget counts evidence words only, as specified in the shared contract;
it does not limit history, metadata, previous drafts, prompt tokens or output.
The algorithm deliberately abstains rather than seek a smaller alternative
support set: selecting alternative support is a Grader responsibility.

### Citation and abstention policy

All square brackets are reserved for document citations, including in general
answers. A marker is `[exact-chunk-id]`. Empty, nested, unmatched or multiline
markers are invalid. General answers may contain no brackets and must declare
no citations. Document marker IDs must belong to the actual selected context;
`cited_chunk_ids` must equal unique inline IDs in order of first appearance.
Repeated inline citations are allowed. There is no ID naming convention.
IDs containing brackets or CR/LF, or entirely blank IDs, cannot be represented
by this syntax and are excluded from context; required such IDs cause abstention.

There is exactly one local abstention representation using existing fields:

```json
{
  "kind": "document",
  "text": "Insufficient evidence in the selected context to provide a complete, consistent answer.",
  "cited_chunk_ids": []
}
```

Both deterministic insufficiency and model-detected unresolved conflicts or
insufficiency use this exact object. `is_abstention` recognizes exact equality.
Extra explanations, factual claims, citations or surrounding whitespace do not
qualify. Arbitrary uncited document answers fail validation. Deterministic
abstention is checked by the same local validator and by `BaseAgent.execute`'s
existing schema validation. Specific structural gaps remain available through
`missing_context_needs`; they are not interpolated into the reserved response.
The fixed English sentinel is the exception to question-language matching.

**Proposed integration; agreement required with Members 01 and 08:**

- M01 should recognize `is_abstention(result)` before treating a draft as an
  answer. End with `outcome="insufficient_evidence"`, empty displayed sources,
  and the abstention text, rather than marking it answered or repeatedly
  regenerating. A budget failure cannot be repaired by blind retrieval retries.
- M08 should recognize the exact sentinel as an abstention rather than a
  missing-citation factual draft. If explicitly invoked to seek more evidence,
  return `retrieve_more` with a reason; never pass it as a factual answer or
  request a citation-only revision. M01 retains ownership of bounded retrieval,
  revisions and terminal outcomes. Distinguishing budget exhaustion from a
  semantic model abstention requires context/state inspection; the sentinel
  alone intentionally does not encode the cause.
- For `revise_answer`, M01 must retain the previous draft, verifier reason and
  unchanged evidence until Generator runs. M08 still owns semantic verification
  of every factual claim, citation support and contradictions. M01 owns displaying
  the general-answer label, loading session history, appending completed turns,
  and coordinating overlapping requests in one session.

These are proposed behaviors, not changes to other members' agents or to the
shared contracts. The current Supervisor and Verifier remain unimplemented.

### Shared Gemini wiring

The shared module is available in the local Git ref
`origin/member/02-router:kbai/llm.py`; it is not copied into this branch.
After the team makes that module available through its agreed integration
process, the composition root can use:

```python
from functools import partial
from kbai.agents.generator import GeneratorAgent
from kbai.llm import chat

generator = GeneratorAgent(
    model_client=partial(chat, provider="gemini", temperature=0.0)
)
```

Configure `GEMINI_API_KEY` or `GOOGLE_API_KEY` externally; optionally configure
`KBAI_MODEL` or `GEMINI_MODEL`. Do not log credentials. The injected callable
remains `(system: str, user: str) -> str` returning raw JSON text. No default
provider import, new Gemini client or Grader-specific response schema is used.
Transport errors and invalid model JSON/schema propagate for bounded Supervisor
handling. Model choice, fallback policy, latency and token accounting remain
shared-client/integration concerns.

### Validation limits and tests

`tests/test_member_07.py` separates context/citation/abstention regressions from
`Member07PromptConstruction`, which inspects malicious evidence/history,
conflicts and misleading feedback in serialized payloads. All model responses
are controlled offline doubles. Prompt-construction assertions do not establish
actual model behavior, semantic correctness or prompt-injection immunity.
Citation validation checks markers and IDs, not whether each claim is true or
entailed by its source. Live Generator Gemini checks and actual Supervisor /
Verifier integration are still required; no live success is claimed here.

### Standalone Generator quality evaluation

`scripts/check_generator_live.py` supplies 17 predefined, schema-valid upstream
fixtures, independent of unfinished agents. They cover simple/multiple sources,
joint support, general knowledge, deterministic budget/missing-source abstention,
semantic insufficiency, unresolved conflict, history, revision, evidence/history
injection, misleading feedback, arbitrary/UUID IDs, Arabic, and an unsupported
salary request. Semantic abstention fixtures deliberately use an overconfident
upstream grade, requiring independent model judgment. Expectations, fact regexes,
allowed/required citations, forbidden values and complete fixture states are saved
with each result before any execution-dependent scoring.

```powershell
# No network: deterministic cases run, model-dependent cases are skipped.
& "C:\msys64\ucrt64\bin\python.exe" -B scripts/check_generator_live.py

# Explicit opt-in, once shared client and external credentials are available.
& "C:\msys64\ucrt64\bin\python.exe" -B scripts/check_generator_live.py --live --max-api-calls 20

# A smaller selected baseline, sharing one global request budget.
& "C:\msys64\ucrt64\bin\python.exe" -B scripts/check_generator_live.py --live --case G01 G06 G09 --max-api-calls 5
```

The runner imports the checkout's existing `kbai.llm.chat` only for credentialed,
opted-in runs, injecting `partial(chat, provider="gemini", temperature=0.0)`.
It never loads another branch's source, copies a client, or loads a new `.env`
configuration. Configure the environment as documented for the team's client.
Unavailable dependencies produce explicit skipped cases, while deterministic
insufficiency remains executable. `--max-api-calls` caps HTTP helper attempts,
including fallback requests, across the entire run. The runner observes and
temporarily wraps the shared `_http_json` helper, restoring it afterwards. If
that private hook changes, live execution is blocked until instrumentation is
adapted. The wrapper delegates all transport to the existing helper. Request
attempt counts do not establish server receipt or billable usage. The current
shared client's 60-second per-request timeout still applies.

JSON reports default to ignored `.local/generator-evaluation/<timestamp>.json`;
`--output` may select another JSON file inside `.local`. Reports include generated
answers, selected/declared IDs, schema/citation checks, lexical fact checks,
abstention expectations/results, case latency, client invocations, individual
HTTP attempts, requested and returned model IDs, and usage metadata when exposed
by the response. Token usage is null when unavailable or incomplete across
attempts. Raw exception details, request URLs/headers and credentials are not
recorded. Known environment secrets are additionally redacted from printed and
saved output. Reports contain only synthetic evaluation data; they are not added
to tracked files.

Status and metric interpretation:

- `pass` establishes the expected strict abstention and its structural validity.
  A deterministic pass is never presented as a Gemini result.
- Factual answers that meet automatic checks still require manual review of
  completeness, each claim's entailment, citation placement and language.
  Regex misses are review signals, since valid paraphrases can miss them.
  Lexical matches and valid citation IDs do not establish semantic faithfulness.
- `fail` distinguishes API transport errors, provider response errors, Generator
  output validation failures, and predefined model-quality violations. Budget or
  missing-dependency cases are `skipped`, not model-quality failures.
- Each validity metric includes its numerator and assessed denominator. Model
  metrics exclude deterministic outputs; overall metrics include them. Skipped
  cases and absent responses do not enter JSON/citation denominators. Lexical
  coverage counts assessed expected-fact checks only. Average latency includes
  measured executions (including errors/budget exits), with a separate live-case
  average. Skips before execution have null latency.
- Revision and misleading-feedback statuses are listed separately. Failed and
  uncertain examples include explanations and answers in console and JSON.

Exit codes: 0 means no automatic failures in offline mode, or a fully resolved
live run; 1 means at least one failure; 2 means an otherwise nonfailing live run
still has skipped cases or manual review pending. A blocked live run therefore
does not report success. `tests/test_generator_evaluation.py` checks the runner's
bookkeeping and instrumentation with controlled offline responses; these are
test doubles, never live baseline evidence. Existing Member 07 tests remain
unchanged. Do not alter core Generator behavior based solely on these doubles;
collect and review real model results after shared-client integration.

## Give this branch to GPT

Attach the branch files or run `python scripts/handoff.py 07` to write one context file. Prompt: “I am member 07 on member/07-generator-memory. Read this role and the shared contracts. Identify what is already implemented, implement my first milestone in my files, and run my tests. The PR targets main.”
