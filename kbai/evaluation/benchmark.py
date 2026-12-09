"""Synthetic, fictional university benchmark; not a real institution's policies."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..contracts import Settings, default_settings
from ..services import EvalCase, KnowledgeBase
from ..validation import validate

BENCHMARK = Path(__file__).with_name("benchmark")


def documents() -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted((BENCHMARK / "documents").glob("*.txt"))}


def reference_id(name: str, content: bytes) -> str:
    """Match M4's TXT single-chunk ID convention (verified against index when loaded)."""
    digest = hashlib.sha256(name.encode("utf-8") + b"\x00" + content).hexdigest()
    return f"{digest}:None:1"


def benchmark_cases() -> list[EvalCase]:
    docs = documents()
    specs = json.loads((BENCHMARK / "reference_cases.json").read_text(encoding="utf-8"))
    cases = []
    for spec in specs:
        case = dict(spec)
        case["expected_chunk_ids"] = [reference_id(name, docs[name]) for name in case.pop("sources")]
        cases.append(case)
    validate(list[EvalCase], cases)
    return cases


def prepare_benchmark(index: KnowledgeBase, settings: Settings | None = None) -> list[EvalCase]:
    """Ingest into a dedicated empty (or identical benchmark-only) M4 index.

    One chunk per document is required to keep stable references. Refuse a mixed corpus.
    """
    settings = dict(default_settings() if settings is None else settings)
    validate(Settings, settings)
    docs = documents()
    if any(len(content.decode("utf-8").split()) > settings["chunk_size"] for content in docs.values()):
        raise ValueError("Use a chunk size large enough for every benchmark document (default 180 works).")
    expected_docs = {reference_id(name, content).split(":", 1)[0] for name, content in docs.items()}
    if any(row["doc_id"] not in expected_docs for row in index.documents()):
        raise ValueError("Use a dedicated benchmark index, not a mixed or production knowledge base.")
    for name, content in docs.items():
        row = index.ingest(name, content, settings)
        if row["status"] != "indexed" or row["chunk_count"] != 1:
            raise ValueError("Benchmark document was not indexed as a single chunk: " + name)
        chunk = index.get_chunk(reference_id(name, content))
        if chunk is None or chunk["source_name"] != name or chunk["text"] != " ".join(content.decode("utf-8").split()):
            raise ValueError("Index chunk convention or content differs from Member 04: " + name)
    return benchmark_cases()
