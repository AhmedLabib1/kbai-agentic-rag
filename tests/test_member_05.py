"""Member 05 contract examples. Add agent behavior tests here."""
import unittest

from kbai.agents.reranker import RerankerAgent
from kbai.contracts import new_state
from kbai.validation import validate_result
from tests.examples import read


class KeywordAwareScorer:
    """Deterministic CrossEncoder stand-in; the tests never download a model."""

    def __init__(self):
        self.pairs = []

    def predict(self, pairs, show_progress_bar=False):
        self.pairs.extend(pairs)
        scores = []

        for query, passage in pairs:
            subquestion = query.rsplit("Subquestion:", 1)[-1].casefold()
            passage_text = passage.casefold()

            if "deadline" in subquestion:
                scores.append(4.0 if "15 july" in passage_text else -3.0)
            elif "document" in subquestion or "required" in subquestion:
                scores.append(5.0 if "transcript" in passage_text else -2.0)
            else:
                scores.append(1.0 if "transfer" in passage_text else -1.0)

        return scores


class Member05Contracts(unittest.TestCase):
    def test_result_shape(self):
        results = read("knowledge_turn.json")["results"]
        validate_result("reranker", results["reranker"])

    def test_example_rerank_is_a_shorter_subset(self):
        results = read("knowledge_turn.json")["results"]
        hits = results["retriever"]["hits"]
        evidence = results["reranker"]["evidence"]
        self.assertLess(len(evidence), len(hits))
        source = {h["chunk"]["chunk_id"]: h["chunk"] for h in hits}
        for hit in evidence:
            self.assertEqual(hit["chunk"], source[hit["chunk"]["chunk_id"]])


class Member05Behavior(unittest.TestCase):
    def setUp(self):
        self.state = new_state(
            "member-05-test",
            "Which documents do I need to transfer, and when is the deadline?",
        )
        sample = read("knowledge_turn.json")["results"]
        self.state["planner"] = sample["planner"]
        self.state["retriever"] = sample["retriever"]

        # Give the irrelevant card passage a better retrieval score to ensure
        # the reranker relies on passage relevance instead of copying input order.
        self.state["retriever"]["hits"][1]["score"] = 0.99
        self.state["retriever"]["hits"].append({
            "chunk": {
                "chunk_id": "noise-c1",
                "doc_id": "noise",
                "source_name": "student-services.txt",
                "page": None,
                "text": "The student services office is open from 9 a.m. to 5 p.m.",
            },
            "score": 0.95,
            "matched_queries": ["transfer application documents"],
        })

    def test_reranker_scores_promote_relevant_passages_and_keep_coverage(self):
        scorer = KeywordAwareScorer()
        agent = RerankerAgent(scorer=scorer)

        result = agent.execute(self.state)

        evidence = result["evidence"]
        evidence_ids = [hit["chunk"]["chunk_id"] for hit in evidence]
        source_chunks = {
            hit["chunk"]["chunk_id"]: hit["chunk"]
            for hit in self.state["retriever"]["hits"]
        }
        self.assertLessEqual(len(evidence), 3)
        self.assertEqual(len(evidence_ids), len(set(evidence_ids)))
        self.assertTrue(set(evidence_ids).issubset(source_chunks))
        self.assertEqual(set(evidence_ids[:2]), {"sample-1-c1", "sample-2-c1"})
        for hit in evidence:
            self.assertEqual(hit["chunk"], source_chunks[hit["chunk"]["chunk_id"]])
        self.assertGreater(evidence[0]["score"], evidence[1]["score"])
        self.assertEqual(len(scorer.pairs), 2 * 4)
        validate_result("reranker", result)

    def test_duplicate_ids_are_scored_once_and_merge_matched_queries(self):
        original_hit = self.state["retriever"]["hits"][0]
        duplicate_hit = {
            "chunk": dict(original_hit["chunk"]),
            "score": 0.5,
            "matched_queries": ["transfer requirements"],
        }
        self.state["retriever"]["hits"].append(duplicate_hit)
        scorer = KeywordAwareScorer()

        result = RerankerAgent(scorer=scorer).execute(self.state)

        first_hit = next(
            hit for hit in result["evidence"]
            if hit["chunk"]["chunk_id"] == "sample-1-c1"
        )
        self.assertIn("transfer requirements", first_hit["matched_queries"])
        self.assertEqual(len(scorer.pairs), 2 * 4)

    def test_empty_retrieval_returns_without_loading_or_calling_model(self):
        class FailingScorer:
            def predict(self, pairs, show_progress_bar=False):
                raise AssertionError("empty retrieval must not call the model")

        self.state["retriever"] = {"hits": []}

        result = RerankerAgent(scorer=FailingScorer()).execute(self.state)

        self.assertEqual(result, {"evidence": []})

    def test_shortlist_size_is_configurable(self):
        result = RerankerAgent(
            shortlist_size=1,
            scorer=KeywordAwareScorer(),
        ).execute(self.state)

        self.assertEqual(len(result["evidence"]), 1)
        self.assertEqual(result["evidence"][0]["chunk"]["chunk_id"], "sample-1-c1")

    def test_invalid_shortlist_size_is_rejected(self):
        with self.assertRaises(ValueError):
            RerankerAgent(shortlist_size=0, scorer=KeywordAwareScorer())
        with self.assertRaises(ValueError):
            RerankerAgent(shortlist_size=1.5, scorer=KeywordAwareScorer())
