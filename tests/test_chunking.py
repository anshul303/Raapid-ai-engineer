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


def _uncovered_chars(doc, chunks):
    covered = [False] * len(doc.text)
    for c in chunks:
        assert doc.text[c.start:c.end] == c.text  # offsets are exact
        for i in range(c.start, c.end):
            covered[i] = True
    return [i for i, ch in enumerate(doc.text) if not covered[i] and not ch.isspace()]


def test_every_character_is_indexed():
    # Regression: snapping a window back to a paragraph break used to leave a
    # gap before the next fixed-stride window, so whole paragraphs (e.g. the
    # PaO2/SpO2 values in patient 002's note) were never retrievable.
    para = "Sentence one is here. Sentence two follows it. Sentence three ends it."
    body = "\n\n".join(f"P{i}. {para}" for i in range(20))
    doc = Document(document_id="d4", title="T", text=body)
    assert _uncovered_chars(doc, chunk_document(doc, chunk_size=200, overlap=40)) == []


def test_real_corpus_is_fully_indexed():
    from src.corpus import load_corpus

    for doc in load_corpus():
        assert _uncovered_chars(doc, chunk_document(doc)) == [], doc.document_id
