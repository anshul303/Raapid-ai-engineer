from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.chunking import Chunk


class VectorStore:
    """In-memory retrieval over a small corpus.

    Uses TF-IDF + cosine similarity rather than a dense embedding model: for a
    5-10 document corpus this is deterministic, has zero network/model-download
    dependency, and is cheap enough to rebuild on every process start. See
    ARCHITECTURE.md for when/why this would be swapped for dense embeddings +
    an ANN index as corpus size grows.
    """

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.chunks: List[Chunk] = []
        self._matrix = None

    def build(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self._matrix = self.vectorizer.fit_transform(texts)

    def search(self, query: str, top_k: int) -> List[Tuple[Chunk, float]]:
        if not self.chunks or self._matrix is None:
            return []
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix)[0]
        ranked = sorted(zip(self.chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked[:top_k] if score > 0]
