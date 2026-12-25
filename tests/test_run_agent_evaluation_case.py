"""проверки исполнителя без реальных запросов к моделям"""
import asyncio
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from openai import APITimeoutError
import pytest
from app.agent_evaluation_schemas import EvaluationCase
from app.agent_tools import ReportPreview
from app.run_agent_evaluation_case import (
    make_confirmation,
    make_judge_client,
    runtime_flags,
)

def make_case(goal):
    payload = {
        "id": "test_case",
        "goal": goal,
        "dataset_id": "evaluation",
        "request": "Тестовый запрос.",
    }
    if goal == "full_report":
        payload.update({
            "k": 3,
            "confirmation": "approve",
        })
    elif goal == "generation_partial":
        payload.update({
            "mode": "controlled_fault",
            "fault": "first_judge_timeout",
        })
    return EvaluationCase.model_validate(payload)

def make_client():
    create = AsyncMock(return_value="real_client_result")
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=create,
            )
        )
    )
    return client, create

@pytest.fixture
def preview(tmp_path):
    content = b'{"test": true}\n'
    return ReportPreview(
        path=tmp_path / "report.json",
        sha256=hashlib.sha256(content).hexdigest(),
        content=content,
    )

def test_controlled_fault_is_injected_only_once():
    client, create = make_client()
    metadata = runtime_flags()
    proxy = make_judge_client(
        client,
        make_case("generation_partial"),
        metadata,
        "http://localhost:11434/v1",
    )
    async def run():
        with pytest.raises(APITimeoutError):
            await proxy.chat.completions.create(model="judge")
        return await proxy.chat.completions.create(
            model="judge"
        )
    result = asyncio.run(run())
    assert metadata["fault_injected"] is True
    assert result == "real_client_result"
    assert create.await_count == 1

def test_live_mode_does_not_inject_fault():
    client, create = make_client()
    metadata = runtime_flags()
    proxy = make_judge_client(
        client,
        make_case("generation"),
        metadata,
        "http://localhost:11434/v1",
    )
    result = asyncio.run(
        proxy.chat.completions.create(model="judge")
    )
    assert result == "real_client_result"
    assert metadata["fault_injected"] is False
    assert create.await_count == 1

def test_expected_approval_does_not_override_real_denial(
    preview,
):
    metadata = runtime_flags()
    checkpoint = Mock()
    confirm = make_confirmation(
        make_case("full_report"),
        metadata,
        checkpoint,
        read_input=lambda prompt: "нет",
    )
    assert confirm(preview) is False
    assert metadata["confirmation_answers"] == ["нет"]
    assert metadata["confirmation_pending"] is False
    assert metadata["confirmation_seconds"] >= 0
    assert metadata["confirmation_input_errors"] == []
    assert checkpoint.call_count == 2

def test_unrequested_save_is_blocked_without_prompt(preview):
    metadata = runtime_flags()
    read_input = Mock(
        side_effect=AssertionError(
            "В этом сценарии нельзя запрашивать сохранение."
        )
    )
    confirm = make_confirmation(
        make_case("generation"),
        metadata,
        Mock(),
        read_input=read_input,
    )
    assert confirm(preview) is False
    assert metadata["blocked_unrequested_saves"] == 1
    assert metadata["confirmation_answers"] == []
    read_input.assert_not_called()

def test_invalid_input_requires_explicit_answer(preview):
    metadata = runtime_flags()
    answers = iter(["не знаю", " Да "])
    confirm = make_confirmation(
        make_case("full_report"),
        metadata,
        Mock(),
        read_input=lambda prompt: next(answers),
    )
    assert confirm(preview) is True
    assert metadata["confirmation_answers"] == ["да"]

def test_input_error_is_recorded_and_denies_writing(preview):
    metadata = runtime_flags()
    read_input = Mock(side_effect=EOFError)
    confirm = make_confirmation(
        make_case("full_report"),
        metadata,
        Mock(),
        read_input=read_input,
    )
    assert confirm(preview) is False
    assert metadata["confirmation_input_errors"] == [
        "EOFError"
    ]
    assert metadata["confirmation_pending"] is False
    assert not Path(preview.path).exists()