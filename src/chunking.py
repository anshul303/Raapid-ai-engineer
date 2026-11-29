from dataclasses import dataclass
from typing import List

from src import config
from src.corpus import Document


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    document_title: str
    text: str
    start: int
    end: int


def _snap_end(text: str, start: int, end: int, min_len: int) -> int:
    """Pull a window edge back to a paragraph, then sentence, then word
    boundary -- but never so far that the chunk drops below min_len."""
    floor = start + min_len
    for sep in ("\n", ". ", " "):
        boundary = text.rfind(sep, floor, end)
        if boundary != -1:
            return boundary + len(sep.rstrip()) if sep != " " else boundary
    return end  # no boundary at all (one giant token): hard cut


def _snap_start(text: str, lo: int, hi: int) -> int:
    """Pick where the next window starts inside the overlap region [lo, hi):
    the first sentence start if there is one, else the first word start."""
    for sep in ("\n", ". ", " "):
        boundary = text.find(sep, lo, hi)
        if boundary != -1:
            return boundary + len(sep)
    return lo


def chunk_document(
    document: Document,
    chunk_size: int = config.CHUNK_SIZE_CHARS,
    overlap: int = config.CHUNK_OVERLAP_CHARS,
) -> List[Chunk]:
    """Character-based sliding window chunking with boundary snapping.

    Window edges snap back to a paragraph/sentence/word boundary so chunks
    (and therefore citation quotes) don't cut mid-sentence. The next window
    starts `overlap` chars before the *snapped* end -- not at a fixed stride
    from the previous start -- so snapping can never open a gap between
    chunks. (An earlier version advanced by a fixed stride, which silently
    dropped 15-30% of each clinical note from the index; see
    tests/test_chunking.py::test_every_character_is_indexed.)
    See ARCHITECTURE.md for the size/overlap rationale and the plan for
    documents that exceed a model's context window.
    """
    text = document.text
    n = len(text)
    chunks: List[Chunk] = []
    start = 0
    min_len = max(chunk_size // 3, 1)

    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            end = _snap_end(text, start, end, min_len)

        raw = text[start:end]
        lead = len(raw) - len(raw.lstrip())
        chunk_text = raw.strip()
        if chunk_text:
            chunks.append(
                Chunk(
                    chunk_id=f"{document.document_id}::{len(chunks)}",
                    document_id=document.document_id,
                    document_title=document.title,
                    text=chunk_text,
                    start=start + lead,
                    end=start + lead + len(chunk_text),
                )
            )

        if end >= n:
            break
        next_start = _snap_start(text, max(end - overlap, start + 1), end)
        start = next_start if next_start > start else end

    return chunks


def chunk_corpus(documents: List[Document]) -> List[Chunk]:
    chunks: List[Chunk] = []
    for doc in documents:
        chunks.extend(chunk_document(doc))
    return chunks
