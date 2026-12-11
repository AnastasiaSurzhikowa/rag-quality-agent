"""Проверки SGR без реальных обращений к модели."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.llm import LLMResponseError, LLMTrace
from app.schemas import EvaluationRequest
from app.sgr import evaluate_sgr
from app.sgr_schemas import SGREvaluation, validate_sgr_response


def request():
    return EvaluationRequest(
        question="Когда открывается сервис?", answer="В 09:00.",
        reference_context=["Сервис открывается в 09:00."],
        context=["Сервис открывается в 09:00."],
    )


def payload():
    return {
        "context_assessment": {
            "requested_information": ["Время открытия"],
            "sufficient": True, "relevant_context_indices": [0],
            "answer_is_refusal": False,
        },
        "checks": {
            name: {"finding": "Время 09:00 совпадает с контекстом.", "evidence": [], "passed": True}
            for name in ["accuracy", "grounding", "completeness", "relevance", "conciseness"]
        },
        "result": {"score": 1, "tags": [], "explanation": "Время подтверждено контекстом."},
    }


def failed_payload():
    data = payload()
    data["checks"]["accuracy"] = {
        "finding": "В ответе 10:00, в контексте 09:00: время искажено.",
        "passed": False,
        "evidence": [{"source": "context", "chunk_index": 0, "quote": "09:00"}],
    }
    data["result"] = {"score": 0, "tags": ["fact_distortion"], "explanation": "Искажен факт."}
    return data


def test_valid_sgr_roundtrip():
    result = validate_sgr_response(json.dumps(payload()), request())
    assert result.result.score == 1
    assert result.model_dump() == payload()


def test_failed_check_with_source_quote_is_valid():
    changed = request().model_copy(update={"answer": "В 10:00."})
    result = validate_sgr_response(json.dumps(failed_payload()), changed)
    assert result.result.tags == ["fact_distortion"]


@pytest.mark.parametrize("problem", [
    "wrong_tags", "missing_evidence", "invented_quote", "bad_chunk_index",
    "missing_stage", "unknown_field", "bad_relevant_index", "wrong_index_for_answer",
])
def test_invalid_structured_results_are_rejected(problem):
    data = failed_payload()
    if problem == "wrong_tags":
        data["result"]["tags"] = ["not_full"]
    elif problem == "missing_evidence":
        data["checks"]["accuracy"]["evidence"] = []
    elif problem == "invented_quote":
        data["checks"]["accuracy"]["evidence"][0]["quote"] = "Никогда не было такого текста."
    elif problem == "bad_chunk_index":
        data["checks"]["accuracy"]["evidence"][0]["chunk_index"] = 9
    elif problem == "missing_stage":
        del data["context_assessment"]
    elif problem == "unknown_field":
        data["extra"] = "not allowed"
    elif problem == "bad_relevant_index":
        data["context_assessment"]["relevant_context_indices"] = [9]
    elif problem == "wrong_index_for_answer":
        data["checks"]["accuracy"]["evidence"][0] = {
            "source": "answer", "chunk_index": 0, "quote": "09:00",
        }
    with pytest.raises(ValidationError):
        validate_sgr_response(json.dumps(data), request())


def test_correct_refusal_with_empty_context_is_valid():
    req = request().model_copy(update={"context": [], "answer": "Нет данных для ответа."})
    data = payload()
    data["context_assessment"].update({
        "sufficient": False, "relevant_context_indices": [], "answer_is_refusal": True,
    })
    assert validate_sgr_response(json.dumps(data), req).result.score == 1


def test_schema_has_required_stages_and_forbids_extra_fields():
    schema = SGREvaluation.model_json_schema()
    assert set(schema["required"]) == {"context_assessment", "checks", "result"}
    assert schema["additionalProperties"] is False
    criterion = schema["$defs"]["CriterionCheck"]
    assert set(criterion["required"]) == {"finding", "evidence", "passed"}


@pytest.mark.parametrize("problem", ["missing", "empty", "whitespace"])
def test_finding_is_required_even_for_passed_check(problem):
    data = payload()
    if problem == "missing":
        del data["checks"]["accuracy"]["finding"]
    else:
        data["checks"]["accuracy"]["finding"] = "" if problem == "empty" else " \n "
    with pytest.raises(ValidationError):
        validate_sgr_response(json.dumps(data), request())


@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_provider_receives_schema_and_trace_keeps_response(finish_reason):
    response = SimpleNamespace(
        model="test-model",
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=80, total_tokens=180),
        choices=[SimpleNamespace(
            finish_reason=finish_reason,
            message=SimpleNamespace(refusal=None, content=json.dumps(payload())),
        )],
    )
    create = AsyncMock(return_value=response)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    settings = Settings(
        _env_file=None, base_url="http://localhost:11434/v1",
        model="test-model", api_key="test-placeholder", timeout_seconds=1,
    )
    trace = LLMTrace()
    if finish_reason == "length":
        with pytest.raises(LLMResponseError):
            asyncio.run(evaluate_sgr(request(), client, settings, trace=trace))
    else:
        assert asyncio.run(evaluate_sgr(request(), client, settings, trace=trace)).result.score == 1
    sent = create.await_args.kwargs
    assert sent["response_format"]["type"] == "json_schema"
    assert sent["response_format"]["json_schema"]["strict"] is True
    assert json.dumps(SGREvaluation.model_json_schema(), ensure_ascii=False, separators=(",", ":")) in sent["messages"][0]["content"]
    assert set(json.loads(sent["messages"][1]["content"])) == {
        "question", "answer", "reference_context", "context",
    }
    assert trace.total_tokens == 180
    assert trace.raw_content == response.choices[0].message.content
    assert trace.finish_reason == finish_reason


def test_demo_preserves_invalid_response_for_audit(monkeypatch, tmp_path):
    from app import run_sgr_demo as demo

    invalid = failed_payload()
    invalid["checks"]["accuracy"]["evidence"][0]["quote"] = "Выдуманная цитата."
    raw = json.dumps(invalid)
    response = SimpleNamespace(
        model="test-model", usage=None,
        choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(refusal=None, content=raw),
        )],
    )
    client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=AsyncMock(return_value=response)),
    ))

    @asynccontextmanager
    async def fake_client(_settings):
        yield client

    test_settings = Settings(
        _env_file=None, base_url="http://localhost:11434/v1",
        model="test-model", api_key="test-placeholder", timeout_seconds=1,
    )
    monkeypatch.setattr(demo, "get_settings", lambda: test_settings)
    monkeypatch.setattr(demo, "create_llm_client", fake_client)
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps([{
        "id": "demo", "request": request().model_dump(mode="json"),
        "expected": {"score": 1, "tags": []},
    }]), encoding="utf-8")
    output = tmp_path / "audit"
    run = asyncio.run(demo.run_demo(dataset, output, ["demo"], "test-model"))
    saved = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    assert run["complete"] is True
    assert saved["rows"][0]["status"] == "validation_error"
    assert saved["rows"][0]["validated"] is None
    assert saved["rows"][0]["trace"]["raw_content"] == raw
    assert saved["rows"][0]["trace"]["total_tokens"] is None
    assert saved["rows"][0]["validation_errors"]
    assert (output / "schema.json").exists()
    assert (output / "prompt.txt").exists()
