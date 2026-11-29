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


def chunk_document(
    document: Document,
    chunk_size: int = config.CHUNK_SIZE_CHARS,
    overlap: int = config.CHUNK_OVERLAP_CHARS,
) -> List[Chunk]:
    """Character-based sliding window chunking.

    Splits on paragraph boundaries where possible, falling back to a hard
    character window so a single pathologically long paragraph can't produce
    an oversized chunk. See ARCHITECTURE.md for the size/overlap rationale and
    the plan for documents that exceed a model's context window.
    """
    text = document.text
    if len(text) <= chunk_size:
        return [
            Chunk(
                chunk_id=f"{document.document_id}::0",
                document_id=document.document_id,
                document_title=document.title,
                text=text,
                start=0,
                end=len(text),
            )
        ]

    chunks: List[Chunk] = []
    start = 0
    index = 0
    step = max(chunk_size - overlap, 1)
    while start < len(text):
        end = min(start + chunk_size, len(text))
        # try to break on a paragraph/sentence boundary near the window edge
        if end < len(text):
            boundary = text.rfind("\n", start, end)
            if boundary == -1 or boundary <= start:
                boundary = text.rfind(". ", start, end)
            if boundary != -1 and boundary > start:
                end = boundary + 1

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(
                Chunk(
                    chunk_id=f"{document.document_id}::{index}",
                    document_id=document.document_id,
                    document_title=document.title,
                    text=chunk_text,
                    start=start,
                    end=end,
                )
            )
            index += 1

        if end >= len(text):
            break
        start += step

    return chunks


def chunk_corpus(documents: List[Document]) -> List[Chunk]:
    chunks: List[Chunk] = []
    for doc in documents:
        chunks.extend(chunk_document(doc))
    return chunks
