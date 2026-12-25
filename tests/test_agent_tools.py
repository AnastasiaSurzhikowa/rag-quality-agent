"""проверки инструментов без реальных обращений к LLM"""
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import AsyncMock
from httpx2 import Request as SDKRequest
from openai import (
    APIConnectionError,
    APITimeoutError,
)
import pytest
from app import agent_tools as tools_module
from app.agent_tools import AgentTools
from app.config import Settings
from app.llm import LLMResponseError
from app.schemas import EvaluationResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEMO_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "agent-tools"
    / "demo.json"
)

SDK_REQUEST = SDKRequest(
    "POST",
    "http://localhost:11434/v1/chat/completions",
)

def call_tool(runtime, name, **arguments):
    return asyncio.run(
        runtime.execute(
            name,
            json.dumps(
                arguments,
                ensure_ascii=False,
            ),
        )
    )

def load_demo(runtime):
    result = call_tool(
        runtime,
        "load_dataset",
        dataset_id="demo",
    )
    assert result["status"] == "ok"
    return result["data_id"]

@pytest.fixture
def make_tools(tmp_path):
    data_dir = tmp_path / "data"
    reports_dir = tmp_path / "reports"
    data_dir.mkdir()
    payload = json.loads(
        DEMO_PATH.read_text(encoding="utf-8-sig")
    )
    (data_dir / "demo.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    no_labels = deepcopy(payload)
    no_labels["dataset_id"] = "no_labels"
    no_labels["label_source"] = "none"
    for case in no_labels["cases"]:
        case["expected"] = None
    (data_dir / "no_labels.json").write_text(
        json.dumps(no_labels, ensure_ascii=False),
        encoding="utf-8",
    )
    (data_dir / "invalid.json").write_text(
        "{broken json",
        encoding="utf-8",
    )
    (tmp_path / "outside.json").write_text(
        "{}",
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        base_url="http://localhost:11434/v1",
        model="test-model",
        api_key="test-placeholder",
        temperature=0.0,
        timeout_seconds=1,
    )

    def factory(confirm=None):
        return AgentTools(
            client=object(),
            settings=settings,
            data_dir=data_dir,
            reports_dir=reports_dir,
            registry={
                "demo": "demo.json",
                "no_labels": "no_labels.json",
                "invalid": "invalid.json",
                "escape": "../outside.json",
            },
            confirm=confirm,
        )
    return factory

@pytest.fixture
def fake_judge(monkeypatch):
    state = {
        "requests": [],
        "fail_pool": False,
    }
    async def fake(
        *,
        request,
        client,
        settings,
        trace,
    ):
        state["requests"].append(
            request.model_dump(mode="json")
        )
        trace.response_model = "fake-judge"
        if state["fail_pool"] and "500" in request.answer:
            raise LLMResponseError(
                "Синтетическая ошибка ответа модели."
            )
        if "500" in request.answer:
            return EvaluationResult(
                score=0,
                tags=["fact_distortion"],
                explanation="В источнике указано 450 рублей.",
            )
        return EvaluationResult(
            score=1,
            tags=[],
            explanation="Проверочный результат.",
        )
    monkeypatch.setattr(
        tools_module,
        "evaluate_answer",
        fake,
    )
    return state

def test_load_returns_summary_without_labels(make_tools):
    runtime = make_tools()
    result = call_tool(
        runtime,
        "load_dataset",
        dataset_id="demo",
    )
    assert result["status"] == "ok"
    assert result["case_count"] == 3
    assert result["retrieval_cases"] == 3
    assert result["generation_cases"] == 3
    assert result["labelled_cases"] == 3
    assert result["label_source"] == "synthetic"
    assert "expected" not in result
    assert "documents" not in result
    assert "cases" not in result
    repeated = call_tool(
        runtime,
        "load_dataset",
        dataset_id="demo",
    )
    assert repeated["data_id"] == result["data_id"]

@pytest.mark.parametrize(
    "dataset_id,expected_code",
    [
        ("missing", "unknown_dataset"),
        ("invalid", "invalid_dataset"),
        ("escape", "dataset_path_forbidden"),
    ],
)
def test_invalid_or_forbidden_dataset_is_rejected(
    make_tools,
    dataset_id,
    expected_code,
):
    runtime = make_tools()
    result = call_tool(
        runtime,
        "load_dataset",
        dataset_id=dataset_id,
    )
    assert result["status"] == "error"
    assert result["code"] == expected_code

def test_retrieval_matches_hand_calculated_values(
    make_tools,
):
    runtime = make_tools()
    data_id = load_demo(runtime)
    result = call_tool(
        runtime,
        "evaluate_retrieval",
        data_id=data_id,
        k=3,
    )
    assert result["status"] == "ok"
    assert result["skipped_case_ids"] == []
    assert result["summary"] == pytest.approx(
        {
            "precision_at_k": 2 / 9,
            "recall_at_k": 2 / 3,
            "mrr_at_k": 2 / 3,
            "map_at_k": 2 / 3,
        }
    )
    assert result["rows"][2]["metrics"] == {
        "precision_at_k": 0.0,
        "recall_at_k": 0.0,
        "rr_at_k": 0.0,
        "ap_at_k": 0.0,
    }

def test_generation_uses_original_inputs_and_caches_result(
    make_tools,
    fake_judge,
):
    runtime = make_tools()
    data_id = load_demo(runtime)
    first = call_tool(
        runtime,
        "evaluate_generation",
        data_id=data_id,
    )
    repeated = call_tool(
        runtime,
        "evaluate_generation",
        data_id=data_id,
    )
    assert first["status"] == "ok"
    assert repeated == first
    assert len(fake_judge["requests"]) == 3
    for request in fake_judge["requests"]:
        assert set(request) == {
            "question",
            "answer",
            "context",
            "reference_context",
            "temperature",
        }
    refusal_request = fake_judge["requests"][2]
    assert refusal_request["context"] == []
    assert len(refusal_request["reference_context"]) == 1
    audit = runtime.audit_snapshot()
    assert len(
        audit["datasets"][data_id]["generation_log"]
    ) == 3

def test_comparison_requires_generation(make_tools):
    runtime = make_tools()
    data_id = load_demo(runtime)
    result = call_tool(
        runtime,
        "compare_with_labels",
        data_id=data_id,
    )
    assert result["status"] == "unavailable"
    assert result["code"] == "generation_required"

def test_comparison_uses_existing_metrics(
    make_tools,
    fake_judge,
):
    runtime = make_tools()
    data_id = load_demo(runtime)
    call_tool(
        runtime,
        "evaluate_generation",
        data_id=data_id,
    )
    result = call_tool(
        runtime,
        "compare_with_labels",
        data_id=data_id,
    )

    assert result["status"] == "ok"
    assert result["label_source"] == "synthetic"
    assert result["total"] == 3
    assert result["valid"] == 3
    assert result["failures"] == 0
    assert result["score_accuracy_valid"] == 1.0
    assert result["tags_exact_match_valid"] == 1.0
    assert result["full_match_all"] == 1.0
    assert result["error_precision_valid"] == 1.0
    assert result["error_recall_valid"] == 1.0
    assert result["mismatched_case_ids"] == []

def test_generation_failure_is_not_a_zero_score(
    make_tools,
    fake_judge,
):
    fake_judge["fail_pool"] = True
    runtime = make_tools()
    data_id = load_demo(runtime)
    generation = call_tool(
        runtime,
        "evaluate_generation",
        data_id=data_id,
    )
    assert generation["status"] == "partial"
    failed = generation["rows"][1]
    assert failed["status"] == "error"
    assert failed["result"] is None
    assert failed["error_code"] == "invalid_llm_response"
    comparison = call_tool(
        runtime,
        "compare_with_labels",
        data_id=data_id,
    )
    assert comparison["total"] == 3
    assert comparison["valid"] == 2
    assert comparison["failures"] == 1
    assert comparison["full_match_all"] == pytest.approx(2 / 3)
    assert comparison["mismatched_case_ids"] == [
        "pool_distortion"
    ]

@pytest.mark.parametrize(
    "error,expected_code",
    [
        (
            APITimeoutError(request=SDK_REQUEST),
            "llm_timeout",
        ),
        (
            APIConnectionError(
                message="Синтетический сбой соединения.",
                request=SDK_REQUEST,
            ),
            "llm_unavailable",
        ),
    ],
)
def test_transport_errors_are_preserved(
    make_tools,
    monkeypatch,
    error,
    expected_code,
):
    judge = AsyncMock(side_effect=error)

    monkeypatch.setattr(
        tools_module,
        "evaluate_answer",
        judge,
    )

    runtime = make_tools()
    data_id = load_demo(runtime)
    result = call_tool(
        runtime,
        "evaluate_generation",
        data_id=data_id,
    )
    assert result["status"] == "error"
    assert judge.await_count == 3
    for row in result["rows"]:
        assert row["result"] is None
        assert row["error_code"] == expected_code

def test_missing_labels_return_unavailable(make_tools):
    runtime = make_tools()
    loaded = call_tool(
        runtime,
        "load_dataset",
        dataset_id="no_labels",
    )
    result = call_tool(
        runtime,
        "compare_with_labels",
        data_id=loaded["data_id"],
    )
    assert result["status"] == "unavailable"
    assert result["code"] == "labels_unavailable"

@pytest.mark.parametrize(
    "tool_name",
    [
        "evaluate_retrieval",
        "evaluate_generation",
        "compare_with_labels",
        "save_report",
    ],
)
def test_unknown_data_cannot_be_used(
    make_tools,
    tool_name,
):
    runtime = make_tools()
    result = call_tool(
        runtime,
        tool_name,
        data_id="data_missing",
    )
    assert result["status"] == "error"
    assert result["code"] == "unknown_data"

def test_save_requires_results_before_confirmation(
    make_tools,
):
    confirmations = []
    runtime = make_tools(
        confirm=lambda preview: confirmations.append(preview),
    )
    data_id = load_demo(runtime)

    result = call_tool(
        runtime,
        "save_report",
        data_id=data_id,
    )
    assert result["status"] == "unavailable"
    assert result["code"] == "no_results"
    assert confirmations == []

@pytest.mark.parametrize(
    "approval",
    [False, "да", 1],
)
def test_report_is_not_written_without_boolean_approval(
    make_tools,
    tmp_path,
    approval,
):
    runtime = make_tools(
        confirm=lambda preview: approval,
    )
    data_id = load_demo(runtime)
    call_tool(
        runtime,
        "evaluate_retrieval",
        data_id=data_id,
    )
    result = call_tool(
        runtime,
        "save_report",
        data_id=data_id,
    )
    assert result["status"] == "denied"
    assert not (tmp_path / "reports").exists()
    assert runtime.audit_snapshot()[
        "confirmations"
    ][-1]["approved"] is False

def test_model_cannot_confirm_report_in_arguments(
    make_tools,
    tmp_path,
):
    confirmations = []
    def confirm(preview):
        confirmations.append(preview)
        return True
    runtime = make_tools(confirm=confirm)
    data_id = load_demo(runtime)
    call_tool(
        runtime,
        "evaluate_retrieval",
        data_id=data_id,
    )
    result = call_tool(
        runtime,
        "save_report",
        data_id=data_id,
        confirmed=True,
    )
    assert result["status"] == "error"
    assert result["code"] == "invalid_arguments"
    assert confirmations == []
    assert not (tmp_path / "reports").exists()

def test_saved_report_matches_approved_content(
    make_tools,
    tmp_path,
):
    previews = []
    def confirm(preview):
        previews.append(preview)
        return True
    runtime = make_tools(confirm=confirm)
    data_id = load_demo(runtime)
    call_tool(
        runtime,
        "evaluate_retrieval",
        data_id=data_id,
        k=3,
    )
    first = call_tool(
        runtime,
        "save_report",
        data_id=data_id,
    )
    assert first["status"] == "ok"
    first_path = Path(first["report_path"])
    content = first_path.read_bytes()
    assert first_path.is_relative_to(
        (tmp_path / "reports").resolve()
    )
    assert content == previews[0].content
    assert hashlib.sha256(content).hexdigest() == first["sha256"]
    assert previews[0].sha256 == first["sha256"]
    report = json.loads(content)
    assert report["dataset"]["label_source"] == "synthetic"
    assert report["results"]["generation"] is None
    assert report["results"]["retrieval"]["3"][
        "summary"
    ]["recall_at_k"] == pytest.approx(2 / 3)
    second = call_tool(
        runtime,
        "save_report",
        data_id=data_id,
    )
    assert second["status"] == "ok"
    assert second["report_path"] != first["report_path"]
    assert first_path.read_bytes() == content
    assert len(list((tmp_path / "reports").glob("*.json"))) == 2

@pytest.mark.parametrize(
    "dataset_id,expected_code",
    [
        ("demo_no_labels", None),
        ("invalid_demo", "invalid_dataset"),
    ],
)
def test_registered_edge_datasets(
    tmp_path,
    dataset_id,
    expected_code,
):
    settings = Settings(
        _env_file=None,
        base_url="http://localhost:11434/v1",
        model="test-model",
        api_key="test-placeholder",
        temperature=0.0,
        timeout_seconds=1,
    )

    runtime = AgentTools(
        client=object(),
        settings=settings,
        reports_dir=tmp_path / "reports",
    )

    loaded = call_tool(
        runtime,
        "load_dataset",
        dataset_id=dataset_id,
    )

    if expected_code is not None:
        assert loaded["status"] == "error"
        assert loaded["code"] == expected_code
        return

    assert loaded["status"] == "ok"
    assert loaded["label_source"] == "none"
    assert loaded["labelled_cases"] == 0
    assert loaded["generation_cases"] > 0

    comparison = call_tool(
        runtime,
        "compare_with_labels",
        data_id=loaded["data_id"],
    )

    assert comparison["status"] == "unavailable"
    assert comparison["code"] == "labels_unavailable"