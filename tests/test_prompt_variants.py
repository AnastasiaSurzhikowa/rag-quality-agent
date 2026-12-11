"""Проверки передачи промпта и сохранности экспериментального входа."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.config import Settings
from app.llm import SYSTEM_PROMPT, evaluate_answer
from app.prompt_variants import format_user_message, get_prompt
from app.schemas import EvaluationRequest


def make_client():
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    refusal=None,
                    content=json.dumps({
                        "score": 1,
                        "tags": [],
                        "explanation": "Ответ подтвержден контекстом.",
                    }),
                ),
            ),
        ],
    )
    create = AsyncMock(return_value=response)
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create),
        ),
    )
    return client, create


def make_settings():
    return Settings(
        _env_file=None,
        base_url="http://localhost:11434/v1",
        model="test-model",
        api_key="test-placeholder",
        temperature=0,
        timeout_seconds=1,
    )


def make_request():
    return EvaluationRequest(
        question="Во сколько открывается сервис?",
        answer="В 09:00.",
        reference_context=["Сервис открывается в 09:00."],
        context=["Сервис открывается в 09:00."],
    )


@pytest.mark.parametrize("variant", [None, "v1_goal", "v8_decomposition"])
def test_selected_prompt_reaches_llm(variant):
    client, create = make_client()
    selected = None if variant is None else get_prompt(variant)

    result = asyncio.run(evaluate_answer(
        request=make_request(),
        client=client,
        settings=make_settings(),
        system_prompt=selected,
    ))

    create.assert_awaited_once()
    sent = create.await_args.kwargs
    expected = SYSTEM_PROMPT if selected is None else selected
    assert sent["messages"][0] == {
        "role": "system",
        "content": expected,
    }
    assert sent["response_format"]["type"] == "json_schema"
    assert result.score == 1


@pytest.mark.parametrize("empty_prompt", ["", " \n "])
def test_empty_prompt_rejected_before_llm(empty_prompt):
    client, create = make_client()

    with pytest.raises(ValueError, match="промпт не должен быть пустым"):
        asyncio.run(evaluate_answer(
            request=make_request(),
            client=client,
            settings=make_settings(),
            system_prompt=empty_prompt,
        ))

    create.assert_not_awaited()


@pytest.mark.parametrize("variant", ["v0_baseline", "v5_input", "v7_delimiters"])
def test_input_values_survive_formatting(variant):
    original = {
        "question": 'Что означает "привет"?\nНовая строка.',
        "answer": "Текст с <тегом> и обратной чертой: \\",
        "reference_context": [],
        "context": ["Материал 1", "Материал 2"],
    }

    message = format_user_message(original, variant)

    if variant == "v7_delimiters":
        prefix = "<evaluation_input>\n"
        suffix = "\n</evaluation_input>"
        assert message.startswith(prefix)
        assert message.endswith(suffix)
        message = message[len(prefix):-len(suffix)]

    assert json.loads(message) == original
