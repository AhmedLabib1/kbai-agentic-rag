"""Rerank retrieved passages with a pretrained cross-encoder."""
from math import isfinite
from typing import Protocol, Sequence

from ..base import BaseAgent
from ..contracts import Hit, RerankerResult, State


class PassageScorer(Protocol):
    """Small interface implemented by Sentence Transformers CrossEncoder."""

    def predict(
        self,
        pairs: list[tuple[str, str]],
        show_progress_bar: bool = False,
    ) -> Sequence[float]: ...


class RerankerAgent(BaseAgent[RerankerResult]):
    name = "reranker"
    DEFAULT_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        shortlist_size: int = 3,
        scorer: PassageScorer | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must not be blank")
        if type(shortlist_size) is not int or shortlist_size < 1:
            raise ValueError("shortlist_size must be a positive integer")

        self.model_name = model_name
        self.shortlist_size = shortlist_size
        self._scorer = scorer

    def run(self, state: State) -> RerankerResult:
        retrieved = state.get("retriever")
        hits = retrieved["hits"] if retrieved is not None else []
        unique_hits = self._deduplicate_hits(hits)

        if not unique_hits:
            return {"evidence": []}

        query_targets = self._query_targets(state)
        if not query_targets:
            return {"evidence": []}

        scorer = self._get_scorer()
        pairs = [
            (query_target, hit["chunk"]["text"])
            for query_target in query_targets
            for hit in unique_hits
        ]
        raw_scores = scorer.predict(pairs, show_progress_bar=False)
        flat_scores = self._to_finite_scores(raw_scores)

        expected_scores = len(query_targets) * len(unique_hits)
        if len(flat_scores) != expected_scores:
            raise ValueError(
                "reranker returned "
                f"{len(flat_scores)} scores for {expected_scores} query-passage pairs"
            )

        score_matrix = [
            flat_scores[start:start + len(unique_hits)]
            for start in range(0, expected_scores, len(unique_hits))
        ]
        overall_scores = [
            max(score_matrix[row_index][hit_index]
                for row_index in range(len(score_matrix)))
            for hit_index in range(len(unique_hits))
        ]

        selected_indexes = self._select_with_coverage(score_matrix)
        selected_indexes.sort(key=lambda index: overall_scores[index], reverse=True)

        evidence: list[Hit] = []
        for index in selected_indexes:
            hit = unique_hits[index]
            evidence.append({
                "chunk": hit["chunk"],
                "score": overall_scores[index],
                "matched_queries": hit["matched_queries"],
            })

        return {"evidence": evidence}

    def _get_scorer(self) -> PassageScorer:
        if self._scorer is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as error:
                raise RuntimeError(
                    "Reranking requires sentence-transformers. Install project "
                    "dependencies with `python -m pip install -r requirements.txt`."
                ) from error

            # Load once per agent instance. CrossEncoder downloads the model on
            # first use and reuses its local cache on later runs.
            self._scorer = CrossEncoder(self.model_name)

        return self._scorer

    @staticmethod
    def _query_targets(state: State) -> list[str]:
        question = state["question"].strip()
        planner = state.get("planner")
        subquestions = planner["subquestions"] if planner is not None else []

        unique_subquestions: list[str] = []
        seen_subquestions: set[str] = set()
        for subquestion in subquestions:
            cleaned_subquestion = subquestion.strip()
            normalized_subquestion = cleaned_subquestion.casefold()
            if cleaned_subquestion and normalized_subquestion not in seen_subquestions:
                unique_subquestions.append(cleaned_subquestion)
                seen_subquestions.add(normalized_subquestion)

        if unique_subquestions:
            return [
                f"Question: {question}\nSubquestion: {subquestion}"
                for subquestion in unique_subquestions
            ]
        return [question] if question else []

    @staticmethod
    def _deduplicate_hits(hits: list[Hit]) -> list[Hit]:
        unique_hits: list[Hit] = []
        hits_by_id: dict[str, Hit] = {}

        for hit in hits:
            chunk_id = hit["chunk"]["chunk_id"]
            existing_hit = hits_by_id.get(chunk_id)
            if existing_hit is None:
                copied_hit: Hit = {
                    "chunk": dict(hit["chunk"]),
                    "score": hit["score"],
                    "matched_queries": list(hit["matched_queries"]),
                }
                hits_by_id[chunk_id] = copied_hit
                unique_hits.append(copied_hit)
                continue

            known_queries = set(existing_hit["matched_queries"])
            for matched_query in hit["matched_queries"]:
                if matched_query not in known_queries:
                    existing_hit["matched_queries"].append(matched_query)
                    known_queries.add(matched_query)

        return unique_hits

    def _select_with_coverage(self, score_matrix: list[list[float]]) -> list[int]:
        candidate_count = len(score_matrix[0])
        selected: list[int] = []
        selected_indexes: set[int] = set()

        # Include the top candidate for each planned part when the shortlist
        # has room. Repeated winners only consume one shortlist position.
        for subquestion_scores in score_matrix:
            best_index = max(
                range(candidate_count),
                key=lambda index: subquestion_scores[index],
            )
            if best_index not in selected_indexes:
                selected.append(best_index)
                selected_indexes.add(best_index)
            if len(selected) >= self.shortlist_size:
                return selected

        overall_scores = [
            max(score_matrix[row_index][hit_index]
                for row_index in range(len(score_matrix)))
            for hit_index in range(candidate_count)
        ]
        for index in sorted(
            range(candidate_count),
            key=lambda candidate_index: overall_scores[candidate_index],
            reverse=True,
        ):
            if index not in selected_indexes:
                selected.append(index)
                selected_indexes.add(index)
            if len(selected) >= self.shortlist_size:
                break

        return selected

    @staticmethod
    def _to_finite_scores(raw_scores: Sequence[float]) -> list[float]:
        scores: list[float] = []
        for raw_score in raw_scores:
            if hasattr(raw_score, "item"):
                raw_score = raw_score.item()
            score = float(raw_score)
            if not isfinite(score):
                raise ValueError("reranker returned a non-finite relevance score")
            scores.append(score)
        return scores
