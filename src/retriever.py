import re
from typing import Dict, List, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src import config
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
        # Contextual chunk header: index each chunk together with its document
        # title. Note bodies never restate "Patient 002" -- only the title does
        # -- so without this, every chunk after the first loses its patient
        # identity and a query about patient 001 can rank patient 002's chunks
        # first. Only the *index* text changes; chunk.text (what the model sees
        # and quotes) stays verbatim so citation verification still holds.
        texts = [f"{c.document_title}\n{c.text}" for c in chunks]
        self._matrix = self.vectorizer.fit_transform(texts)

    def search(
        self, query: str, top_k: int, max_per_document: int = config.MAX_CHUNKS_PER_DOCUMENT
    ) -> List[Tuple[Chunk, float]]:
        """Top-k chunks by cosine similarity, with two structural rules.

        1. Patient scoping. If the query names exactly one patient ("patient
           003", "pt 3", "patient #3", "patient no. 3"), other
           patients' notes are removed from the candidate set entirely, and up
           to `max_per_document` slots are reserved for the named patient's own
           note. Clinical questions are always about one chart: showing the
           model patient 001's A1c when asked about patient 002 is a
           cross-contamination risk (and, with real data, a PHI exposure), and
           lexical similarity alone can rank the decisive sentence of the
           right chart below generic policy text.
        2. Diversity cap. No document takes more than `max_per_document`
           slots, so a multi-chunk policy can't crowd out the patient note in
           "does patient X meet policy Y?" questions.
        """
        if not self.chunks or self._matrix is None:
            return []
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix)[0]
        ranked = sorted(zip(self.chunks, scores), key=lambda pair: pair[1], reverse=True)
        ranked = [(c, float(s)) for c, s in ranked if s > 0]

        patient = patient_id_in_query(query)
        if patient is not None:
            ranked = [(c, s) for c, s in ranked if _chunk_patient(c) in (None, patient)]

        selected: List[Tuple[Chunk, float]] = []
        per_doc: Dict[str, int] = {}

        def take(chunk: Chunk, score: float) -> None:
            per_doc[chunk.document_id] = per_doc.get(chunk.document_id, 0) + 1
            selected.append((chunk, score))

        if patient is not None:
            for chunk, score in ranked:
                if _chunk_patient(chunk) == patient and per_doc.get(chunk.document_id, 0) < max_per_document:
                    take(chunk, score)
        for chunk, score in ranked:
            if len(selected) >= top_k:
                break
            if any(chunk is c for c, _ in selected) or per_doc.get(chunk.document_id, 0) >= max_per_document:
                continue
            take(chunk, score)

        selected = selected[:top_k]
        selected.sort(key=lambda pair: pair[1], reverse=True)
        return selected


# "patient 2", "patient #3", "patient no. 4", "patient number 4", "pt 2",
# "pt. 002", "Pt#5". The leading \b keeps "pt" inside a word ("opt 3",
# "script 2") from matching.
_QUERY_PATIENT = re.compile(
    r"\b(?:patient|pt\.?)\s*(?:#|no\.?|num(?:ber)?\.?)?\s*#?\s*(\d{1,6})\b",
    re.IGNORECASE,
)
_DOC_PATIENT = re.compile(r"patient_(\d+)$")


def patient_id_in_query(query: str) -> Optional[int]:
    """The patient a query is scoped to, if it names exactly one."""
    ids = {int(m) for m in _QUERY_PATIENT.findall(query)}
    return ids.pop() if len(ids) == 1 else None


def _chunk_patient(chunk: Chunk) -> Optional[int]:
    # Corpus convention: clinical notes are named clinical_note_patient_NNN.
    # In production this is chart metadata on the chunk, not a filename parse.
    m = _DOC_PATIENT.search(chunk.document_id)
    return int(m.group(1)) if m else None
