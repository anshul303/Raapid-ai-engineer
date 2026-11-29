from src.chunking import chunk_document
from src.corpus import Document


def test_short_document_single_chunk():
    doc = Document(document_id="d1", title="T", text="short body")
    chunks = chunk_document(doc, chunk_size=600, overlap=120)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "d1::0"
    assert chunks[0].text == "short body"


def test_long_document_is_split_with_overlap():
    body = " ".join(f"sentence{i}." for i in range(400))
    doc = Document(document_id="d2", title="T", text=body)
    chunks = chunk_document(doc, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    # chunk ids are sequential and unique
    ids = [c.chunk_id for c in chunks]
    assert ids == [f"d2::{i}" for i in range(len(chunks))]
    # no chunk materially exceeds the window (allow slack for boundary snap)
    assert all(len(c.text) <= 260 for c in chunks)


def test_chunks_cover_document():
    body = "A" * 1000
    doc = Document(document_id="d3", title="T", text=body)
    chunks = chunk_document(doc, chunk_size=300, overlap=60)
    # last chunk reaches the end of the document
    assert chunks[-1].end == len(body)
