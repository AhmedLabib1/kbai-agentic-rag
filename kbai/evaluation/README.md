# Member 08 - Verifier and Evaluation

This implementation follows the shared contracts and the Member 08 responsibility. It adds semantic verification, reproducible comparison tooling and a synthetic benchmark without changing shared interfaces or the files owned by other members.

## 1. Verify offline before committing

Run from the repository root (Python 3.11 or newer):

```bash
python -m unittest tests.test_member_08 -v
python -m kbai.evaluation --export-cases .local/m8-cases.json
```

The tests use injected fake models and service adapters, so no credentials or model downloads are required. They cover all three verifier decisions, invalid and unsupported citations, general answers, missing evidence, malformed responses, API failures, all three evaluation modes, benchmark preparation, session isolation, metrics and report export. They are not a measure of actual model accuracy.

## 2. Verifier integration

`kbai.agents.verifier.VerifierAgent` implements the existing `BaseAgent` / `VerifierResult` contract:

- `pass`: accepted passages support the complete draft.
- `revise_answer`: accepted evidence is sufficient, but the draft or its citations must be corrected.
- `retrieve_more`: the accepted evidence does not cover a requested fact.

It checks source IDs against the accepted shortlist, validates inline citation markers and the model JSON, and asks an injected LLM to assess semantic support and identify missing information. The supervisor remains responsible for retry limits and routing. Invalid API outputs raise errors for the supervisor to handle rather than silently passing an answer.

The default LLM callable uses M2's `kbai.llm.chat` lazily. The same callable can be explicitly injected:

```python
from kbai.agents.verifier import VerifierAgent
from kbai.llm import chat

verifier = VerifierAgent(model=chat)
# Integrator registers verifier in the application's agent mapping.
```

After M2's provider is merged/configured, run a seven-case live regression:

```bash
python -m kbai.evaluation.verify_live --interval 15
```

Use the existing M2 provider environment configuration. Do not commit API keys. The live regression records actual outcomes; a failed or unavailable model is not counted as a pass.

## 3. Benchmark

The included synthetic university corpus contains 20 small TXT documents and 26 reference questions spanning factual retrieval, multi-document synthesis, follow-ups, ambiguous questions and insufficient evidence. The policies are fictional and are for evaluation only. `reference_cases.json` specifies the reference text, expected outcome, history and source document names; chunk IDs are derived from the actual document bytes using M4's current TXT indexing convention.

Use a separate empty benchmark index with the default shared settings (`chunk_size=180`, `overlap=30`). Each benchmark document must fit into one chunk. `prepare_benchmark` indexes the documents and checks the real chunk IDs and text against the reference corpus. It refuses a mixed corpus so that benchmark results are comparable and production knowledge is not contaminated.

```python
from kbai.evaluation.benchmark import prepare_benchmark
from kbai.contracts import default_settings

settings = default_settings()
cases = prepare_benchmark(app.index, settings)
```

For manual GUI import, upload the 20 TXT files from `kbai/evaluation/benchmark/documents/` and export the GUI-ready reference JSON with the command above. Generate the reference JSON from the same local files that were indexed. Do not change their bytes or names after indexing.

## 4. Compare the three modes

- Direct LLM: one answer call; no retrieval or citations.
- Traditional RAG: one search with the original question, followed by one answer call with retrieved context. No planning, reranking, grading, retries or verification.
- Agentic RAG: the real integrated application, including the supervisor and all its registered agents. The evaluator seeds each case's conversation history in a fresh session and clears that session afterward.

The `ComparisonEvaluator` implements the shared Evaluator port. Connect it only after the real application's agents, index and memory are ready. In the application composition code, reuse the same answer callable as M7 and configure the same answer model and generation settings in all three modes:

```python
from kbai.evaluation import ComparisonEvaluator, export_report
from kbai.evaluation.benchmark import prepare_benchmark
from kbai.contracts import default_settings

# app = the integrated application with a dedicated benchmark index
# answer_completion = the SAME configured callable used by M7 Generator
# model_ids = actual configured model IDs, e.g. keys answer, embedder,
#             reranker, router, grader, verifier, judge (as applicable)
app.evaluator = ComparisonEvaluator.from_application(
    app,
    completion=answer_completion,
    model_ids=model_ids,
    generation_settings={"temperature": 0.0},
)
settings = default_settings()
cases = prepare_benchmark(app.index, settings)
rows = app.evaluator.run(cases, settings)
export_report(".local/m8-evaluation", rows, app.evaluator.last_metadata)
```

The `model_ids` metadata must include `answer` and `embedder`; a separate injected judge must also have its actual `judge` model ID recorded. If no judge callable is supplied, the answer callable is reused. For reproducibility, use an explicitly pinned answer model and the same generation configuration for the baseline and M7. The M2 default provider may fall back to another model after provider failures; do not report a strictly controlled model comparison if silent fallbacks occurred. Model IDs supplied in metadata are declarations, not independently verified provider responses. A separate judge or manual audit is recommended for final reporting.

The CLI can also run an integrated benchmark if the team provides a zero-argument application factory with a dedicated benchmark index and attached evaluator:

```bash
python -m kbai.evaluation --factory your_module:create_evaluation_app --output .local/m8-evaluation
```

`your_module:create_evaluation_app` is an illustrative placeholder for the integration team's actual factory, not an existing module in this patch. The CLI produces `run.json`, `rows.csv` and `failed_cases.json`. The evaluator returns 78 rows for the full 26-case benchmark, one row per case and mode, including errors. There are no precomputed live scores.

## 5. Metrics and limitations

- Correctness: reference-based LLM judgment plus mandatory expected-outcome matching. The judge receives the reference only after generation.
- Faithfulness: proportion of supported material claims in document answers, judged against actual cited sources that resolve in the index. This is an LLM-judged estimate, not a ground-truth annotation.
- Citation validity: deterministic inline/manifest/allowed-source checks. No document citations are expected for direct LLM or general answers; those metrics are not applicable (`None`).
- Latency: wall-clock answering time excluding the external evaluation judge. Agent calls count worker stages, not supervisor events or the external judge. Retrieval rounds come from observed execution events.
- Token usage is `None` because the current string-completion and ChatReply interfaces do not expose token counts. No values are invented.
- Provider or judge failures are recorded. Judge failures are marked `UNSCORED` rather than reported as measured model correctness; summary includes unscored counts.
- The existing ChatReply contract exposes cited sources, not all evidence presented to the generator. Consequently the agentic faithfulness metric checks returned, index-resolvable citations rather than the full hidden generation context.
- These fixtures and offline tests establish implementation behavior, not live system performance. The full 78-row comparison and live verifier validation remain to be run after the team integration and provider configuration are complete.
