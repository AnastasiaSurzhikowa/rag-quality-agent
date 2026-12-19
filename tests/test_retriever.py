"""проверки ранжирования и граничных случаев BM25"""
import math
import pytest
from app.retriever import BM25Retriever, Document, tokenize

def test_tokenize_normalizes_case_and_russian_yo():
    assert tokenize("ЁЖ, ёж! Билет: 450 рублей.") == [
        "еж",
        "еж",
        "билет",
        "450",
        "рублей",
    ]
def test_score_matches_known_simple_example():
    retriever = BM25Retriever([
        Document("cat", "кот"),
        Document("dog", "пёс"),
    ])
    hits = retriever.search("кот")
    assert len(hits) == 1
    assert hits[0].doc_id == "cat"
    assert hits[0].text == "кот"
    # 2 документа одинаковой длины, слово есть только в одном
    # частотный множитель равен 1, IDF равен ln(2)
    assert hits[0].score == pytest.approx(math.log(2))

def test_shorter_document_ranks_higher_for_equal_term_frequency():
    retriever = BM25Retriever([
        Document("long", "кот " + "собака " * 9),
        Document("short", "кот"),
    ])
    hits = retriever.search("кот")
    assert [hit.doc_id for hit in hits] == ["short", "long"]
    assert hits[0].score > hits[1].score

def test_term_frequency_has_saturation():
    retriever = BM25Retriever([
        Document("once", "кот " + "собака " * 9),
        Document("twice", "кот кот " + "собака " * 8),
    ])
    scores = {
        hit.doc_id: hit.score
        for hit in retriever.search("кот")
    }
    # при одинаковой длине удвоение частоты увеличивает балл,
    # но менее чем в 2 раза
    assert scores["once"] < scores["twice"] < 2 * scores["once"]

def test_top_k_preserves_tie_order_and_excludes_zero_scores():
    retriever = BM25Retriever([
        Document("first", "библиотека"),
        Document("second", "библиотека"),
        Document("other", "бассейн"),
    ])
    first_hit = retriever.search("библиотека", top_k=1)
    all_hits = retriever.search("библиотека", top_k=3)
    assert [hit.doc_id for hit in first_hit] == ["first"]
    assert [hit.doc_id for hit in all_hits] == ["first", "second"]

@pytest.mark.parametrize("query", ["космодром", "", "?!"])
def test_query_without_matches_returns_empty_list(query):
    retriever = BM25Retriever([
        Document("library", "Библиотека открыта ежедневно."),
    ])
    assert retriever.search(query) == []

@pytest.mark.parametrize(
    "documents",
    [
        [],
        [
            Document("same", "библиотека"),
            Document("same", "бассейн"),
        ],
        [
            Document("empty", "?!"),
        ],
    ],
)
def test_invalid_corpus_is_rejected(documents):
    with pytest.raises(ValueError):
        BM25Retriever(documents)

@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_invalid_top_k_is_rejected(top_k):
    retriever = BM25Retriever([
        Document("library", "библиотека"),
    ])
    with pytest.raises(ValueError):
        retriever.search("библиотека", top_k=top_k)