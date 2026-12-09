"""Persistent local storage for documents and their source passages."""
import sqlite3
import json
from contextlib import closing
from pathlib import Path

from ..contracts import Chunk, RetrieverResult, SearchRequest, Settings
from ..services import DocumentInfo
from ..validation import validate
from .embeddings import SentenceEmbedder
from .ingestion import prepare_chunks
from .ranking import rank


class LocalKnowledgeBase:
    def __init__(self, db_path: Path, embedder=None):
        self.db_path = Path(db_path)
        self.embedder = SentenceEmbedder() if embedder is None else embedder
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY, source_name TEXT NOT NULL, content BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    page INTEGER, text TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS chunks_by_doc ON chunks(doc_id);
                CREATE TABLE IF NOT EXISTS embeddings (
                    chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
                    model_id TEXT NOT NULL, vector TEXT NOT NULL, PRIMARY KEY(chunk_id, model_id)
                );
            """)

    def _connect(self):
        db = sqlite3.connect(self.db_path)
        db.execute("PRAGMA foreign_keys = ON")
        db.row_factory = sqlite3.Row
        return db

    def _save_vectors(self, db, chunks):
        vectors = self.embedder.encode([chunk["text"] for chunk in chunks])
        db.executemany("INSERT INTO embeddings VALUES (?, ?, ?)", (
            (chunk["chunk_id"], self.embedder.model_id, json.dumps(vector, allow_nan=False))
            for chunk, vector in zip(chunks, vectors, strict=True)
        ))

    def _replace_chunks(self, db, doc_id, chunks):
        db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        db.executemany("""
            INSERT INTO chunks (chunk_id, doc_id, page, text)
            VALUES (:chunk_id, :doc_id, :page, :text)
        """, chunks)
        self._save_vectors(db, chunks)

    def ingest(self, source_name: str, content: bytes, settings: Settings) -> DocumentInfo:
        validate(Settings, settings)
        chunks = prepare_chunks(source_name, content, settings["chunk_size"], settings["overlap"])
        doc_id = chunks[0]["doc_id"]
        with closing(self._connect()) as db, db:
            db.execute("""
                INSERT INTO documents (doc_id, source_name, content) VALUES (?, ?, ?)
                ON CONFLICT(doc_id) DO NOTHING
            """, (doc_id, source_name, content))
            self._replace_chunks(db, doc_id, chunks)
        return DocumentInfo(doc_id=doc_id, source_name=source_name, chunk_count=len(chunks),
                            status="indexed", message="")

    def documents(self) -> list[DocumentInfo]:
        with closing(self._connect()) as db:
            rows = db.execute("""
                SELECT d.doc_id, d.source_name, COUNT(c.chunk_id) AS chunk_count
                FROM documents d LEFT JOIN chunks c ON d.doc_id = c.doc_id
                GROUP BY d.doc_id, d.source_name ORDER BY d.source_name, d.doc_id
            """)
            return [DocumentInfo(**dict(row), status="indexed", message="") for row in rows]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        with closing(self._connect()) as db:
            row = db.execute("""
                SELECT c.chunk_id, c.doc_id, d.source_name, c.page, c.text
                FROM chunks c JOIN documents d ON c.doc_id = d.doc_id WHERE c.chunk_id = ?
            """, (chunk_id,)).fetchone()
            return Chunk(**dict(row)) if row else None

    def remove(self, doc_id: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    def rebuild(self, settings: Settings) -> None:
        validate(Settings, settings)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for row in db.execute("SELECT doc_id, source_name, content FROM documents"):
                chunks = prepare_chunks(row["source_name"], row["content"],
                                        settings["chunk_size"], settings["overlap"])
                self._replace_chunks(db, row["doc_id"], chunks)

    def search(self, params: SearchRequest) -> RetrieverResult:
        validate(SearchRequest, params)
        request = SearchRequest(**params)
        request["queries"] = list(dict.fromkeys(query.strip() for query in params["queries"]))
        semantic = request["mode"] != "keyword"
        with closing(self._connect()) as db, db:
            if semantic:
                # Also covers indexes created before vectors were introduced.
                db.execute("BEGIN IMMEDIATE")
                missing = db.execute("""
                    SELECT c.chunk_id, c.text FROM chunks c WHERE NOT EXISTS (
                        SELECT 1 FROM embeddings e WHERE e.chunk_id = c.chunk_id AND e.model_id = ?
                    )
                """, (self.embedder.model_id,)).fetchall()
                if missing:
                    self._save_vectors(db, missing)
            rows = db.execute("""
                SELECT c.chunk_id, c.doc_id, d.source_name, c.page, c.text, e.vector
                FROM chunks c JOIN documents d USING (doc_id)
                LEFT JOIN embeddings e ON c.chunk_id = e.chunk_id AND e.model_id = ?
            """, (self.embedder.model_id,)).fetchall()
        chunks, vectors = [], []
        for row in rows:
            fields = dict(row)
            vector = fields.pop("vector")
            chunks.append(Chunk(**fields))
            if semantic:
                vectors.append(json.loads(vector))
        query_vectors = self.embedder.encode(request["queries"]) if semantic and chunks else []
        return RetrieverResult(hits=rank(chunks, vectors, query_vectors, request))
