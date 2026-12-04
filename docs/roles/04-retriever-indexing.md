# Member 04 · Retriever & indexing

قراءة المستندات والفهرسة والبحث · `member/04-retriever-indexing` → pull request into `main`.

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

From the repository root, run `python -m unittest tests.test_member_04 -v`. This checks the example wire format. Add behavioral tests there as you implement the role. The initial agent methods raise `NotImplementedError`.

Use [the shared example](../../examples/knowledge_turn.json) as sample input. [The contract guide](../CONTRACTS.md) covers field semantics, retry ownership and IDs.

## Acceptance checks for your PR

Query after restarting and after deleting a source. Handle empty files, empty index, tied scores and zero vectors. Store pages as 1-based or null for TXT. Deduplicate the same chunk across queries. Reject invalid chunk settings.

## Give this branch to GPT

Attach the branch files or run `python scripts/handoff.py 04` to write one context file. Prompt: “I am member 04 on member/04-retriever-indexing. Read this role and the shared contracts. Identify what is already implemented, implement my first milestone in my files, and run my tests. The PR targets main.”
