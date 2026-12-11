"""Проверки измерений и сохранения результатов без реальной LLM."""

import asyncio
import json
from collections import Counter
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from httpx2 import Request as SDKRequest
from openai import APITimeoutError

from app import prompt_experiment as experiment
from app.config import Settings
from app.run_dataset import DatasetCase


def settings():
    return Settings(
        _env_file=None, base_url="http://localhost:11434/v1",
        model="test-model", api_key="test-placeholder",
        temperature=0, timeout_seconds=1,
    )


def example():
    return DatasetCase.model_validate({
        "id": "example",
        "request": {
            "question": "Когда открывается сервис?",
            "answer": "В 09:00.",
            "reference_context": ["Сервис открывается в 09:00."],
            "context": ["Сервис открывается в 09:00."],
        },
        "expected": {"score": 1, "tags": []},
    })


def response(*, usage=True, valid=True):
    result = SimpleNamespace(
        model="test-model",
        choices=[SimpleNamespace(
            finish_reason="stop",
            message=SimpleNamespace(
                refusal=None,
                content=json.dumps({
                    "score": 1 if valid else 0,
                    "tags": [],
                    "explanation": "Ответ подтвержден контекстом.",
                }),
            ),
        )],
    )
    if usage:
        result.usage = SimpleNamespace(
            prompt_tokens=10, completion_tokens=3, total_tokens=13,
            prompt_tokens_details=SimpleNamespace(cached_tokens=4),
        )
    return result


def client_for(*, returned=None, side_effect=None):
    create = AsyncMock(return_value=returned, side_effect=side_effect)
    client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create),
    ))
    return client, create


@pytest.mark.parametrize("has_usage", [True, False])
def test_formatted_input_and_available_usage_are_recorded(has_usage):
    client, create = client_for(returned=response(usage=has_usage))
    case = example()
    row = asyncio.run(experiment.evaluate_case(
        case, "v7_delimiters", 1, client, settings(),
    ))

    assert row["status"] == "ok"
    assert row["full_match"] is True
    assert row["response_model"] == "test-model"
    assert row["prompt_tokens"] == (10 if has_usage else None)
    assert row["completion_tokens"] == (3 if has_usage else None)
    assert row["total_tokens"] == (13 if has_usage else None)
    assert row["cached_prompt_tokens"] == (4 if has_usage else None)
    assert row["llm_elapsed_seconds"] >= 0
    sent = create.await_args.kwargs
    assert sent["temperature"] == 0
    assert sent["messages"][0]["content"] == experiment.get_prompt("v7_delimiters")
    message = sent["messages"][1]["content"]
    assert message == row["user_message"]
    restored = json.loads(message[len("<evaluation_input>\n"):-len("\n</evaluation_input>")])
    assert restored == case.request.model_dump(exclude={"temperature"})
    assert "expected" not in restored


def test_invalid_result_keeps_raw_response_and_usage():
    client, _ = client_for(returned=response(valid=False))
    row = asyncio.run(experiment.evaluate_case(
        example(), "v0_baseline", 1, client, settings(),
    ))
    assert row["status"] == "invalid_llm_response"
    assert row["body"] is None
    assert row["full_match"] is False
    assert row["total_tokens"] == 13
    assert json.loads(row["raw_content"])["score"] == 0


def test_timeout_has_no_fabricated_score_or_token_count():
    error = APITimeoutError(request=SDKRequest("POST", "http://localhost/test"))
    client, _ = client_for(side_effect=error)
    row = asyncio.run(experiment.evaluate_case(
        example(), "v0_baseline", 1, client, settings(),
    ))
    assert row["status"] == "llm_timeout"
    assert row["body"] is None
    assert row["total_tokens"] is None
    assert row["llm_elapsed_seconds"] >= 0


def test_partial_usage_is_not_reported_as_total_cost():
    summary = experiment.usage_summary([
        {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
        {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None},
    ])
    assert summary["total_tokens"]["measured_attempts"] == 1
    assert summary["total_tokens"]["measured_sum"] == 13
    assert summary["total_tokens"]["total_all_attempts"] is None


def test_schedule_covers_every_pair_once_per_repeat():
    schedule = experiment.make_schedule(["a", "b"], ["v0_baseline", "v1_goal"], 2, 42)
    counts = Counter((job["id"], job["variant"], job["repeat"]) for job in schedule)
    assert len(schedule) == len(counts) == 8
    assert set(counts.values()) == {1}
    assert schedule == experiment.make_schedule(["a", "b"], ["v0_baseline", "v1_goal"], 2, 42)


def prepare_run(monkeypatch, tmp_path, client):
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps([example().model_dump(mode="json")]), encoding="utf-8")

    @asynccontextmanager
    async def fake_client(_settings):
        yield client

    monkeypatch.setattr(experiment, "get_settings", settings)
    monkeypatch.setattr(experiment, "create_llm_client", fake_client)
    monkeypatch.setattr(experiment, "ollama_snapshot", AsyncMock(return_value={}))
    return dataset, tmp_path / "run"


def test_run_separates_warmup_and_keeps_failed_attempt(monkeypatch, tmp_path):
    client, create = client_for(side_effect=[
        response(), response(), response(), response(valid=False),
    ])
    dataset, output = prepare_run(monkeypatch, tmp_path, client)
    run = asyncio.run(experiment.run_experiment(
        dataset, output, ["v0_baseline", "v8_decomposition"], 1, "test-model",
    ))
    assert run["complete"] is True
    assert create.await_count == 4
    assert len(run["warmups"]) == len(run["rows"]) == 2
    assert sum(row["status"] == "ok" for row in run["rows"]) == 1
    assert run["summary"]["all_attempts_usage"]["total_tokens"]["total_all_attempts"] == 52
    assert run["summary"]["warmup_usage"]["total_tokens"]["total_all_attempts"] == 26
    saved = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert saved["complete"] is True
    assert len(saved["rows"]) == 2
    assert (output / "summary.csv").exists()


def test_interrupted_attempt_is_saved(monkeypatch, tmp_path):
    client, _ = client_for(side_effect=asyncio.CancelledError())
    dataset, output = prepare_run(monkeypatch, tmp_path, client)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(experiment.run_experiment(
            dataset, output, ["v0_baseline", "v8_decomposition"], 1, "test-model",
            warmup_per_variant=0,
        ))
    saved = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert saved["complete"] is False
    assert len(saved["rows"]) == 1
    assert saved["rows"][0]["status"] == "interrupted"
