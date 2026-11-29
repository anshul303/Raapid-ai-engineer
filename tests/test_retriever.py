from src.chunking import chunk_corpus
from src.corpus import load_corpus
from src.retriever import VectorStore


def _store():
    vs = VectorStore()
    vs.build(chunk_corpus(load_corpus()))
    return vs


def test_relevant_document_ranks_first():
    vs = _store()
    results = vs.search("home oxygen therapy medical necessity criteria PaO2", top_k=3)
    assert results
    top_chunk, top_score = results[0]
    assert top_chunk.document_id == "policy_home_oxygen_therapy"
    assert top_score > 0


def test_out_of_corpus_query_returns_no_positive_matches():
    vs = _store()
    results = vs.search("what is tomorrow's weather forecast", top_k=4)
    # TF-IDF returns only strictly-positive similarities; an unrelated query
    # should surface nothing (or only near-zero noise we filter at >0).
    assert results == [] or all(score < 0.12 for _, score in results)


def test_heart_failure_query_retrieves_patient_005():
    vs = _store()
    results = vs.search("most recent ejection fraction heart failure furosemide", top_k=3)
    assert results[0][0].document_id == "clinical_note_patient_005"
