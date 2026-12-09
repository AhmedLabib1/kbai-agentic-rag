"""The model only encodes text. Ranking and storage live in this project."""
from functools import cached_property


class SentenceEmbedder:
    model_id = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_id)

    def encode(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, show_progress_bar=False).tolist()
