from app.services.ingestion.semantic_chunker import _group_sentences
from app.services.retrieval.context import select_context


def _chunks(*pairs):
    return [{"content": "w " * words, "rerank_score": score} for words, score in pairs]


def test_no_limits_keeps_everything():
    chunks = _chunks((10, 0.9), (10, 0.0))
    assert select_context(chunks) == chunks


def test_score_cutoff_always_keeps_the_best_excerpt():
    assert len(select_context(_chunks((10, 0.001), (10, 0.0001)), min_score=0.5)) == 1


def test_word_budget_skips_what_does_not_fit_and_keeps_later_small_ones():
    kept = select_context(_chunks((300, 0.9), (300, 0.8), (50, 0.7)), max_words=400)
    assert [len(c["content"].split()) for c in kept] == [300, 50]


def test_overlap_repeats_the_end_of_the_previous_chunk():
    args = dict(sentences=["a.", "b.", "c."], similarities=[0.9, 0.0], threshold=0.5, max_words=100, min_words=1)
    assert _group_sentences(**args) == ["a. b.", "c."]
    assert _group_sentences(**args, overlap_sentences=1) == ["a. b.", "b. c."]
