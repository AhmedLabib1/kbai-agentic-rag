"""Manual BM25, cosine similarity, reciprocal rank fusion and global Top-K."""
import math
import re
from collections import Counter, defaultdict

from ..contracts import Chunk, Hit, SearchRequest


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def cosine(left, right):
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    scale = math.hypot(*left) * math.hypot(*right)
    return dot / scale if scale else 0.0


class BM25:
    def __init__(self, chunks):
        self.counts = [Counter(tokens(chunk["text"])) for chunk in chunks]
        self.lengths = [counts.total() for counts in self.counts]
        self.mean_length = sum(self.lengths) / len(chunks) or 1.0
        self.document_frequency = Counter(term for counts in self.counts for term in counts)

    def scores(self, query):
        scores = [0.0] * len(self.counts)
        for term in dict.fromkeys(tokens(query)):
            df = self.document_frequency[term]
            if not df:
                continue
            idf = math.log1p((len(scores) - df + 0.5) / (df + 0.5))
            for i, counts in enumerate(self.counts):
                tf = counts[term]
                length_factor = 0.25 + 0.75 * self.lengths[i] / self.mean_length
                scores[i] += idf * tf * 2.2 / (tf + 1.2 * length_factor)
        return scores


def rank(chunks: list[Chunk], vectors, query_vectors, request: SearchRequest) -> list[Hit]:
    if not chunks:
        return []
    mode = request["mode"]
    lexical = BM25(chunks) if mode != "semantic" else None
    hits = {}
    for i, query in enumerate(request["queries"]):
        rankings = []
        if lexical is not None:
            rankings.append(lexical.scores(query))
        if mode != "keyword":
            rankings.append([cosine(query_vectors[i], vector) for vector in vectors])
        scores = defaultdict(float)
        for ranking in rankings:
            ordered = sorted((j for j, score in enumerate(ranking) if score > 0),
                             key=lambda j: (-ranking[j], chunks[j]["chunk_id"]))
            for position, j in enumerate(ordered, start=1):
                scores[j] += 1 / (60 + position) if mode == "hybrid" else ranking[j]
        for j, score in scores.items():
            chunk = chunks[j]
            hit = hits.setdefault(chunk["chunk_id"], Hit(chunk=chunk, score=score, matched_queries=[]))
            hit["score"] = max(hit["score"], score)
            hit["matched_queries"].append(query)
    ordered_hits = sorted(hits.values(), key=lambda hit: (-hit["score"], hit["chunk"]["chunk_id"]))
    return ordered_hits[:request["top_k"]]
