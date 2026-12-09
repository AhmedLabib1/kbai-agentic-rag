# Member 04 · Retriever & indexing

Document ingestion, indexing, and retrieval. Work on `member/04-retriever-indexing` and open a pull request into `main`.

## Your assignment

Start with the three example TXT files. Implement ingestion, overlap, IDs and on-disk vectors/text/metadata. Add PDF pages, semantic and lexical search, score/rank fusion, Top-K and reload/delete/rebuild.

## Files to work in

- [kbai/agents/retriever.py](../../kbai/agents/retriever.py)
- [kbai/indexing/](../../kbai/indexing/)
- [tests/test_member_04.py](../../tests/test_member_04.py)

## Inputs and outputs

Read current query batch, state.settings and the local document index.

Return RetrieverResult.hits with stable chunk IDs, document metadata, matched_queries and scores. Implement the KnowledgeBase port and callable search tool.

Member 1 consumes the document port. Member 5 consumes hits. Members 6–8 rely on the original stable IDs.

## First local test

Install the PDF parser and pretrained model client with
`python -m pip install -r kbai/indexing/requirements.txt`. The first ingestion
loads `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` from the
local Hugging Face cache or downloads it. Text-based PDFs preserve original
page numbers. Scanned PDFs require a text layer.

### Connect the index to the supervisor

```python
from pathlib import Path
from kbai.agents.retriever import RetrieverAgent, register_search
from kbai.contracts import default_settings, new_state
from kbai.indexing.store import LocalKnowledgeBase
from kbai.tools import ToolRegistry

index = LocalKnowledgeBase(Path(".local/index.sqlite3"))
for source in Path("examples/documents").glob("*.txt"):
    index.ingest(source.name, source.read_bytes(), default_settings())

tools = ToolRegistry()
register_search(tools, index)
agent = RetrieverAgent(tools)
result = agent.execute(new_state("example", "transfer deadline"))
print(result["hits"][0])
```

Reuse the registry and index across turns. A rewrite supplies the active
queries when present, followed by the planner's batch or the original question.
The supervisor owns state updates and clears stale query results on retries.
For a valid search with no matches, the agent returns an empty hits list.
Keyword mode uses BM25, semantic mode uses cosine, and hybrid mode uses
reciprocal rank fusion (constant 60). Each chunk retains its best per-query
score and its matched queries before the final Top-K. Ties use chunk ID order.
SQLite persists source bytes, passages, and model-tagged vectors. Older
text-only indexes acquire vectors on their first semantic or hybrid search.

From the repository root, run `python -m unittest tests.test_member_04 -v`.
These offline tests check the wire format, document lifecycle, PDF pages,
agent integration, ranking and vector persistence. They inject a small
deterministic encoder for repeatable results. The example above uses the real model.

Use [the shared example](../../examples/knowledge_turn.json) as sample input. [The contract guide](../CONTRACTS.md) covers field semantics, retry ownership and IDs.

## Acceptance checks for your PR

Query after restarting and after deleting a source. Handle empty files, empty index, tied scores and zero vectors. Store pages as 1-based or null for TXT. Deduplicate the same chunk across queries. Reject invalid chunk settings.

## Give this branch to GPT

Attach the branch files or run `python scripts/handoff.py 04` to write one context file. Prompt: “I am member 04 on member/04-retriever-indexing. Read this role and the shared contracts. Identify what is already implemented, implement my first milestone in my files, and run my tests. The PR targets main.”
