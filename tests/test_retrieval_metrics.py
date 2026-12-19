"""проверки метрик по вручную рассчитанным примерам"""
import pytest
from app.retrieval_metrics import aggregate_metrics, metrics_at_k

def test_metrics_against_hand_calculated_example():
    result = metrics_at_k(
        relevant_ids={"a", "b"},
        retrieved_ids=["noise", "a", "b"],
        k=3,
    )
    assert result["precision_at_k"] == pytest.approx(2 / 3)
    assert result["recall_at_k"] == 1.0
    assert result["rr_at_k"] == 0.5
    # релевантные документы стоят на позициях 2 и 3
    # AP = (1/2 + 2/3)/2 = 7/12.
    assert result["ap_at_k"] == pytest.approx(7 / 12)

def test_cutoff_and_ap_denominator_when_relevant_count_exceeds_k():
    result = metrics_at_k(
        relevant_ids={"a", "b", "c", "d"},
        retrieved_ids=["a", "b", "noise", "c", "d"],
        k=3,
    )
    assert result["precision_at_k"] == pytest.approx(2 / 3)
    assert result["recall_at_k"] == 0.5
    assert result["rr_at_k"] == 1.0
    # учитываются только первые три позиции
    # AP = (1 + 1)/min(3, 4) = 2/3.
    assert result["ap_at_k"] == pytest.approx(2 / 3)

def test_short_result_list_does_not_change_precision_denominator():
    result = metrics_at_k(
        relevant_ids={"a", "b"},
        retrieved_ids=["a"],
        k=3,
    )
    assert result["precision_at_k"] == pytest.approx(1 / 3)
    assert result["recall_at_k"] == 0.5
    assert result["rr_at_k"] == 1.0
    assert result["ap_at_k"] == 0.5

def test_empty_results_with_known_relevant_documents():
    result = metrics_at_k(
        relevant_ids={"a"},
        retrieved_ids=[],
        k=3,
    )
    assert result == {
        "precision_at_k": 0.0,
        "recall_at_k": 0.0,
        "rr_at_k": 0.0,
        "ap_at_k": 0.0,
    }

def test_no_relevant_documents():
    result = metrics_at_k(
        relevant_ids=set(),
        retrieved_ids=["noise"],
        k=3,
    )
    assert result["precision_at_k"] == 0.0
    assert result["recall_at_k"] is None
    assert result["rr_at_k"] == 0.0
    assert result["ap_at_k"] is None

def test_duplicate_results_are_rejected():
    with pytest.raises(ValueError):
        metrics_at_k({"a"}, ["a", "a"], k=3)

@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k_is_rejected(k):
    with pytest.raises(ValueError):
        metrics_at_k({"a"}, ["a"], k=k)

def test_aggregation_produces_mrr_and_map():
    rows = [
        metrics_at_k({"a", "b"}, ["noise", "a", "b"], k=3),
        metrics_at_k({"c"}, [], k=3),
    ]
    result = aggregate_metrics(rows)
    assert result == pytest.approx({
        "precision_at_k": 1 / 3,
        "recall_at_k": 0.5,
        "mrr_at_k": 0.25,
        "map_at_k": 7 / 24,
    })

def test_empty_aggregation_is_rejected():
    with pytest.raises(ValueError):
        aggregate_metrics([])