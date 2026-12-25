"""проверки данных и контрактов инструментов агента"""
import json
from pathlib import Path
import pytest
from pydantic import ValidationError
from app.agent_schemas import (
    AgentDataset,
    EvaluateRetrievalArgs,
    GenerationRow,
    SaveReportArgs,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEMO_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "agent-tools"
    / "demo.json"
)

@pytest.fixture
def payload():
    return json.loads(
        DEMO_PATH.read_text(
            encoding="utf-8-sig",
        )
    )

def test_demo_dataset_is_valid(payload):
    dataset = AgentDataset.model_validate(payload)
    assert dataset.dataset_id == "demo"
    assert dataset.label_source == "synthetic"
    assert len(dataset.documents) == 2
    assert len(dataset.cases) == 3
    assert all(
        case.retrieval_available
        for case in dataset.cases
    )
    assert all(
        case.generation_available
        for case in dataset.cases
    )

@pytest.mark.parametrize(
    "target",
    ["documents", "cases"],
)
def test_duplicate_identifiers_are_rejected(
    payload,
    target,
):
    payload[target].append(
        payload[target][0]
    )
    with pytest.raises(ValidationError):
        AgentDataset.model_validate(payload)

def test_unknown_document_is_rejected(payload):
    payload["cases"][0]["retrieved_doc_ids"] = [
        "unknown_document"
    ]
    with pytest.raises(ValidationError):
        AgentDataset.model_validate(payload)

def test_duplicate_retrieved_documents_are_rejected(
    payload,
):
    payload["cases"][0]["retrieved_doc_ids"] = [
        "library_hours",
        "library_hours",
    ]
    with pytest.raises(ValidationError):
        AgentDataset.model_validate(payload)

def test_missing_relevance_disables_retrieval(payload):
    payload["cases"][0]["relevant_doc_ids"] = None
    dataset = AgentDataset.model_validate(payload)
    case = dataset.cases[0]
    assert case.retrieval_available is False
    assert case.generation_available is True

def test_empty_relevance_is_valid(payload):
    payload["cases"][0]["relevant_doc_ids"] = []
    dataset = AgentDataset.model_validate(payload)
    case = dataset.cases[0]
    assert case.retrieval_available is True
    assert case.relevant_doc_ids == []

def test_missing_answer_disables_generation(payload):
    payload["cases"][0]["answer"] = None
    payload["cases"][0]["expected"] = None
    dataset = AgentDataset.model_validate(payload)
    case = dataset.cases[0]
    assert case.retrieval_available is True
    assert case.generation_available is False

def test_empty_answer_can_be_evaluated(payload):
    payload["cases"][0]["answer"] = ""
    payload["cases"][0]["expected"] = {
        "score": 0,
        "tags": ["not_full"],
    }
    dataset = AgentDataset.model_validate(payload)
    case = dataset.cases[0]
    assert case.generation_available is True
    assert case.answer == ""

@pytest.mark.parametrize(
    "k",
    [0, 11, True, 3.0, "3"],
)
def test_invalid_k_is_rejected(k):
    with pytest.raises(ValidationError):
        EvaluateRetrievalArgs.model_validate(
            {
                "data_id": "data_demo",
                "k": k,
            }
        )

@pytest.mark.parametrize(
    "extra_field",
    [
        {"confirmed": True},
        {"path": "../report.json"},
    ],
)
def test_model_cannot_supply_report_permission_or_path(
    extra_field,
):
    arguments = {
        "data_id": "data_demo",
        **extra_field,
    }
    with pytest.raises(ValidationError):
        SaveReportArgs.model_validate(arguments)

def test_failed_generation_cannot_contain_score():
    with pytest.raises(ValidationError):
        GenerationRow.model_validate(
            {
                "id": "case_1",
                "status": "error",
                "error_code": "llm_timeout",
                "result": {
                    "score": 0,
                    "tags": ["not_full"],
                    "explanation": "Фиктивная оценка.",
                },
            }
        )

def test_label_source_must_match_available_labels(
    payload,
):
    payload["label_source"] = "none"
    with pytest.raises(ValidationError):
        AgentDataset.model_validate(payload)