# KBAI · Agentic RAG

An eight-member team project that builds a document question-answering system. Users upload documents and ask questions. The system decides whether to ask for clarification, answer from general knowledge, or search the uploaded documents. For document-based questions, it checks whether the evidence is sufficient and verifies the answer and its citations before displaying it.

This starter contains shared Python contracts, data validation, a tool registry, a module for each agent, and offline examples and tests. The team will implement the agents, integrate the models, build the GUI, and run the evaluation. The university transfer documents are sample fixtures. The team chooses the final knowledge base and models.

## Team Branches

All member branches start from the same commit. Work on your assigned branch and open pull requests into `main`. Every branch includes all role guides so you can review how your work connects to other components.

| Member | Responsibility | Branch and role guide |
|---|---|---|
| 01 | Supervisor, integration, and GUI | [member/01-supervisor-gui](docs/roles/01-supervisor-gui.md) |
| 02 | Router | [member/02-router](docs/roles/02-router.md) |
| 03 | Planner and Query Rewriter | [member/03-planner-rewriter](docs/roles/03-planner-rewriter.md) |
| 04 | Retriever and indexing | [member/04-retriever-indexing](docs/roles/04-retriever-indexing.md) |
| 05 | Reranker | [member/05-reranker](docs/roles/05-reranker.md) |
| 06 | Evidence Grader | [member/06-grader](docs/roles/06-grader.md) |
| 07 | Generator and conversation memory | [member/07-generator-memory](docs/roles/07-generator-memory.md) |
| 08 | Verifier and evaluation | [member/08-verifier-evaluation](docs/roles/08-verifier-evaluation.md) |

## Quick Start

Use Python 3.11 or later and run these commands from the repository root. This example uses Member 05. Replace the branch and test module with the ones for your role. On Linux or macOS, use `python3` in place of `py`.

```bat
git switch member/05-reranker
py -m unittest discover -s tests -t . -v
py -m unittest tests.test_member_05 -v
py scripts/handoff.py
```

The last command reads the current branch and writes a file such as `.local/handoff-member-05.md`. Attach it to GPT to share the project overview, your role guide, the shared contracts, JSON examples, and the current code and tests for your role.

If you downloaded your branch as a ZIP from GitHub, pass your member number explicitly. For example, run `py scripts/handoff.py 05`.

For publishing the repository, updating your branch, and opening a pull request, see the [Git guide](docs/GIT.md).

## How a Question Flows Through the System

1. The **Supervisor** calls the **Router**. If the question needs clarification, the system asks a follow-up question and ends the turn. General questions go through the **Generator** and **Verifier**, and the final response is labeled as general knowledge.
2. For document-based questions, the Supervisor calls the **Planner** for complex questions and the **Query Rewriter** when the query needs clarification or reformulation. The **Retriever** finds candidate passages, the **Reranker** ranks them by relevance, and the **Grader** checks whether they cover the question.
3. If the evidence is incomplete, the Supervisor searches for the missing information within the retry limits. If the evidence is sufficient, the Generator writes an answer using the accepted passages and cites them by chunk ID.
4. The Verifier decides whether to accept the answer, revise it using the current evidence, or retrieve more evidence. When the system reaches its retry limits, it explains why it could not produce a verified answer.

## Repository Structure

| Path | Purpose |
|---|---|
| [`kbai/contracts.py`](kbai/contracts.py) and [contract guide](docs/CONTRACTS.md) | Shared state, agent inputs and outputs, and citation fields |
| [`kbai/services.py`](kbai/services.py) | Interfaces that connect the GUI to the document index, conversation memory, chat, and evaluation |
| [`kbai/agents/`](kbai/agents/) | Nine Python modules, one for each agent |
| [`examples/`](examples/) | Sample documents, agent outputs, and edge cases for independent development |
| [`tests/`](tests/) | Shared contract tests and a test module for each member |
| [`docs/roles/`](docs/roles/) | Each member's first task, assigned files, and pull request acceptance criteria |

## Course Delivery Checklist

- Build a Python backend and a working desktop or web GUI with six connected views for document management and counts, chat and history, source inspection, agent activity, retrieval settings, and evaluation with failed cases.
- Support PDF and TXT ingestion. Split documents into overlapping chunks and store the document ID, chunk ID, source text, and page number when available. Save and reload the local index. Support document removal and index rebuilding when chunking settings change.
- Implement cosine similarity, TF-IDF or BM25, Top-K ranking, and hybrid fusion manually. Handle empty inputs and zero vectors. Use a pretrained embedding model and implement vector storage and agent orchestration within the project.
- Implement all nine agents as separate classes with a shared interface and structured outputs. Validate LLM-generated JSON and tool calls. Use bounded retries, deduplicate evidence, enforce a configurable context budget, and isolate conversation history by session.
- Use at least 20 meaningful documents and 20 test questions. Cover answerable, multi-document, follow-up, ambiguous, and unanswerable questions. Compare Direct LLM, Traditional RAG, and Agentic RAG on the same questions and with the same models where applicable.
- Report answer correctness using reference answers and a documented rubric. Measure faithfulness, citation validity, latency, agent calls, retrieval rounds, and token usage when available. Report retrieval-specific metrics as N/A for Direct LLM.
- Use raw model clients, pretrained models for inference, document parsers, and GUI libraries as needed. The assignment excludes LangChain, LangGraph, CrewAI, AutoGen, and LlamaIndex. Model training is optional.
