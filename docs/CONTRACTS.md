# Shared contracts · v1

The source of truth for field names and types is [contracts.py](../kbai/contracts.py). [services.py](../kbai/services.py) defines the GUI-facing interfaces. Run the tests from the repository root using `python -m unittest discover -s tests -t . -v`.

## One question, one State

Start each turn with `new_state(session_id, question, history, settings)`. Load history for that session only. Create fresh agent results, counters and events. Each agent reads this state and returns a result. The supervisor calls `agent.execute(state)`, validates a result, and writes it to the matching state slot. SupervisorResult is a control decision and has no state slot. The supervisor also owns counters, ordered events and errors. Use a short user-readable summary and the measured elapsed duration. Store model history and evidence as data, separate from instructions.

| Agent | Reads | Output and downstream consumer |
|---|---|---|
| Supervisor | Latest results, error, counters, events | `next_agent` or terminal `outcome`, plus a message. The run loop acts on it. |
| Router | Question, history | `route`, plan/rewrite hints, reason, optional clarification. Supervisor chooses path. |
| Planner | Question, history, routing hints | Subquestions and search queries, used by retrieval and grading. |
| Query Rewriter | Question, history, plan, attempted queries, missing items or verifier reason | Fresh queries. Supervisor selects another strategy or stops if rewriting is exhausted. |
| Retriever | Active query batch, settings and index | Ranked hits with chunk metadata, scores and matched queries. Reranker consumes them. |
| Reranker | Hits and question/subquestions | Ranked, deduplicated shortlist. Grader consumes it. |
| Grader | Shortlist and question/subquestions | Coverage, accepted IDs and missing items. Supervisor chooses generation or another search. |
| Generator | Route, question, history, accepted chunks and verifier feedback | Text and citation IDs. Verifier reviews the answer. |
| Verifier | Draft, question, accepted evidence | `pass`, `revise_answer` or `retrieve_more` and a short reason. Supervisor handles the decision. |

## Example in Python

```python
from kbai.contracts import new_state
from kbai.validation import parse_model_result

state = new_state("chat-01", "Which documents do I need to transfer?")
raw = '{"route":"knowledge","reason":"The user requests a policy.","needs_plan":false,"needs_rewrite":false,"clarification_question":null}'
state["router"] = parse_model_result("router", raw)
```

The [sample turn](../examples/knowledge_turn.json) contains one result for each schema. It is a set of independent examples. Its rewriter entry illustrates a possible retry. The initial successful path skips the rewriter. [Edge cases](../examples/edge_cases.json) illustrate clarification, general answers, missing evidence, both verification failures and exhaustion. Agents must work with new questions and documents. Keep examples inside tests.

### Try the Grader without waiting for retrieval

During development, build the input to one agent from upstream example outputs. From a Python session in the repository root:

```python
from tests.examples import example_state
from kbai.agents.grader import GraderAgent

state = example_state("router", "planner", "retriever", "reranker")
print([item["chunk"]["text"] for item in state["reranker"]["evidence"]])
# After member 06 implements run(), call GraderAgent().execute(state).
```

## Execution rules

- A simple knowledge request starts with the original question. A complex request uses the planner's query list. Apply revised queries for the current attempt when the supervisor schedules a rewrite. Consume each batch once. Track normalized attempted queries, the strategy used and any previous error in the loop. Identical retries require a changed retrieval strategy.
- Count each retrieval attempt, including a failed tool call. Count each regenerated draft after a verification failure as a revision. Count every worker call against max_steps and stop on a worker exception or choose a bounded recovery. Check limits before scheduling another call. On exhaustion, return `insufficient_evidence` or `failed` with a user-facing explanation.
- On a new retrieval round, combine retained useful hits with new hits by chunk ID, then rerank and grade the aggregate. The supervisor invalidates stale draft, verifier, grade, and rerank results at the appropriate transition. Keep the missing-information target until the retry query is selected. A revision using existing evidence keeps that evidence and passes the verifier's reason back to the generator.
- Chunk IDs are unique across the index and stable while content and chunking stay unchanged. IDs survive save/reload. Remove a document's chunks on deletion. TXT pages are null. PDF pages start at 1. Display stored source text, filename and page wherever a citation is inspected.
- Reranking preserves IDs and source text. Every grading coverage ID and every accepted ID must be in the shortlist. A sufficient grade covers all subquestions. A grounded draft cites accepted IDs present in its actual context and marks claims inline as `[chunk-id]`. The UI resolves each ID to its chunk. General answers have no document citations.
- Deduplicate by ID before budgeting. The starter uses words for chunk size, overlap and context budget. Apply the same documented unit in the UI, indexer and generator. Retain whole chunks that fit. A budget too small to support the question should produce a recoverable missing-evidence result or an explicit insufficiency.
- `BaseAgent.execute` checks a result's schema; `parse_model_result` decodes and validates raw JSON first. Invalid results are failures for the supervisor to handle. Context-dependent checks (claim support, valid IDs against live evidence, retry behavior) belong to the listed agents and integration tests.

## Shared tools and GUI

Register retrieval once at startup. Inject the index instance that implements the KnowledgeBase port:

```python
from kbai.contracts import SearchRequest, RetrieverResult
from kbai.tools import ToolRegistry

def build_tools(index):
    tools = ToolRegistry()
    tools.register("search", SearchRequest, RetrieverResult, index.search)
    return tools
```

Call `tools.call("search", {"queries": ["transfer deadline"], "mode": "hybrid", "top_k": 5})`. Success returns `{"ok": true, "result": {"hits": [...]}}`. Failure returns `{"ok": false, "error": {"code": "...", "message": "..."}}`; a successful search with zero matches returns an empty hits array.

| GUI view | Owner and integration point |
|---|---|
| Knowledge Base | M1 uses M4 KnowledgeBase for ingestion, listing, document/chunk counts, remove, rebuild and invalid/empty file feedback. |
| Chat | M1 calls ChatService.ask and shows loading, clarification or insufficient evidence. M7 Memory stores turns by session and clears the selected session. |
| Sources | M1 renders ChatReply.sources with the same chunk IDs, excerpts, filenames and optional page numbers used in the answer. |
| Agent Activity | M1 renders ChatReply.events from the actual run with order, attempts, decisions, durations and errors. |
| Retrieval Settings | M1 validates Settings. Changing chunk_size or overlap calls M4 KnowledgeBase.rebuild. Mode/Top-K changes apply on the next query. |
| Evaluation | M1 calls M8 Evaluator.run. Each case produces three EvalRows. Aggregate rows by mode and allow the user to inspect failures. |

M8 records the model IDs and settings per comparison run. Use the same answer model in all three modes and the same corpus/index and embedder in both RAG modes. Fix generation settings for a fair comparison. For direct LLM, mark retrieval-specific metrics N/A in the presentation. Store token counts as null when unavailable.
