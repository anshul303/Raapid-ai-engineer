import pytest

from src.chunking import chunk_corpus
from src.corpus import load_corpus
from src.retriever import VectorStore, patient_id_in_query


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


def test_cross_document_query_sees_policy_and_patient_evidence():
    # Regression: the 3-chunk oxygen policy used to take every top-k slot,
    # hiding the patient's own PaO2/SpO2 paragraph.
    vs = _store()
    results = vs.search(
        "Does patient 002 qualify for home oxygen therapy under the payer's medical necessity criteria, and why?",
        top_k=6,
    )
    texts = " ".join(c.text for c, _ in results)
    assert "PaO2 of 54" in texts
    assert "less than or equal to 55 mmHg" in texts


def test_chunks_carry_patient_identity():
    vs = _store()
    results = vs.search("What is patient 001's home address and social security number?", top_k=4)
    patient_docs = [c.document_id for c, _ in results if c.document_id.startswith("clinical_note_")]
    # Patient 001 must outrank every other patient's note.
    assert patient_docs[0] == "clinical_note_patient_001"


def test_patient_scoped_query_never_shows_another_patients_note():
    vs = _store()
    results = vs.search("What was patient 002's hemoglobin A1c at the last visit?", top_k=6)
    docs = {c.document_id for c, _ in results}
    assert not any(d.startswith("clinical_note_") and d != "clinical_note_patient_002" for d in docs)


def test_patient_scoped_query_reserves_slots_for_that_chart():
    # Regression: the "denies active suicidal ideation" chunk ranked 7th under
    # pure lexical similarity, below generic policy text.
    vs = _store()
    results = vs.search(
        "For patient 003's telehealth behavioral health visit, what documentation does the payer policy "
        "require, and was an in-person safety evaluation needed given the note's risk assessment?",
        top_k=6,
    )
    assert any("denies active suicidal ideation" in c.text for c, _ in results)


@pytest.mark.parametrize(
    "query, expected",
    [
        ("What is patient 2's A1c?", 2),
        ("patient #3 risk assessment", 3),
        ("patient no. 4 BMI", 4),
        ("patient number 4 BMI", 4),
        ("Does pt 2 need oxygen?", 2),
        ("pt. 002 oxygen", 2),
        ("Pt#5 ejection fraction", 5),
        ("PATIENT 005 and patient 5 again", 5),  # same id twice is still one patient
    ],
)
def test_patient_id_forms_are_recognised(query, expected):
    assert patient_id_in_query(query) == expected


@pytest.mark.parametrize(
    "query",
    [
        "opt 3 for the faster plan",
        "run script 2 again",
        "compare patient 001 and patient 002",  # two patients: no scoping
        "what does the oxygen policy require?",
    ],
)
def test_non_patient_numbers_do_not_scope(query):
    assert patient_id_in_query(query) is None


def test_pt_abbreviation_scopes_retrieval():
    # Regression: "pt 2" used to slip past the scoping regex, so other
    # patients' notes stayed in the candidate set.
    vs = _store()
    results = vs.search("Does pt 2 qualify for home oxygen?", top_k=6)
    docs = {c.document_id for c, _ in results}
    assert "clinical_note_patient_002" in docs
    assert not any(d.startswith("clinical_note_") and d != "clinical_note_patient_002" for d in docs)
