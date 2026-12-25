"""проверки цикла Function Calling без реальной LLM"""
import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from httpx2 import Request as SDKRequest
from openai import APITimeoutError
import pytest
from app.agent_tools import ARGUMENT_MODELS
from app.config import Settings
from app.tool_agent import (
    ToolAgent,
    compact_tool_result,
)

class FakeTools:
    def __init__(self):
        self.events = []
    def tool_definitions(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": "Тестовый инструмент.",
                    "parameters": (
                        ARGUMENT_MODELS[
                            name
                        ].model_json_schema()
                    ),
                },
            }
            for name in (
                "load_dataset",
                "evaluate_retrieval",
            )
        ]
    
    async def execute(self, name, raw_arguments):
        if name == "load_dataset":
            result = {
                "status": "ok",
                "dataset_id": "demo",
                "data_id": "data_demo",
            }
        else:
            result = {
                "status": "ok",
                "data_id": "data_demo",
            }
        self.events.append(
            {
                "tool": name,
                "arguments": raw_arguments,
                "result": deepcopy(result),
            }
        )
        return result

    def audit_snapshot(self):
        return {
            "tool_events": deepcopy(self.events),
            "confirmations": [],
            "datasets": {},
        }

def tool_call(call_id, name, **arguments):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(arguments),
        ),
    )

def response(*, calls=None, text=None):
    return SimpleNamespace(
        model="fake-model",
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
        ),
        choices=[
            SimpleNamespace(
                finish_reason=(
                    "tool_calls"
                    if calls
                    else "stop"
                ),
                message=SimpleNamespace(
                    content=text,
                    tool_calls=calls,
                    refusal=None,
                ),
            )
        ],
    )

@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        base_url="http://localhost:11434/v1",
        model="test-model",
        api_key="test-placeholder",
        temperature=0.0,
        timeout_seconds=1,
    )

def make_client(side_effect):
    create = AsyncMock(side_effect=side_effect)
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=create,
            )
        )
    )
    return client, create

def test_results_are_sent_back_with_matching_ids(settings):
    tools = FakeTools()
    client, create = make_client(
        [
            response(
                calls=[
                    tool_call(
                        "call_1",
                        "load_dataset",
                        dataset_id="demo",
                    )
                ]
            ),
            response(
                calls=[
                    tool_call(
                        "call_2",
                        "evaluate_retrieval",
                        data_id="data_demo",
                        k=3,
                    )
                ]
            ),
            response(text="Расчет завершен."),
        ]
    )
    agent = ToolAgent(
        client=client,
        settings=settings,
        tools=tools,
    )
    result = asyncio.run(
        agent.run("Проверь только поиск.")
    )
    assert result["agent"]["status"] == "finished"
    assert result["agent"]["model_call_count"] == 3
    assert result["agent"]["executed_tool_call_count"] == 2
    assert [
        event["tool"]
        for event in tools.events
    ] == [
        "load_dataset",
        "evaluate_retrieval",
    ]
    second_request = create.await_args_list[1].kwargs
    messages = second_request["messages"]
    assert [
        message["role"]
        for message in messages
    ] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert messages[-1]["tool_call_id"] == "call_1"
    assert json.loads(
        messages[-1]["content"]
    )["data_id"] == "data_demo"
    assert all(
        item.kwargs["tool_choice"] == "auto"
        for item in create.await_args_list
    )
    assert result["usage"]["all_llm"]["total_tokens"][
        "total_all_attempts"
    ] == 360

def test_group_of_calls_keeps_all_results(settings):
    tools = FakeTools()
    client, create = make_client(
        [
            response(
                calls=[
                    tool_call(
                        "call_a",
                        "load_dataset",
                        dataset_id="demo",
                    ),
                    tool_call(
                        "call_b",
                        "evaluate_retrieval",
                        data_id="data_demo",
                        k=3,
                    ),
                ]
            ),
            response(text="Готово."),
        ]
    )
    agent = ToolAgent(
        client=client,
        settings=settings,
        tools=tools,
    )
    result = asyncio.run(agent.run("Проверка."))
    assert result["agent"]["status"] == "finished"
    messages = create.await_args_list[1].kwargs["messages"]
    assert [
        message["role"]
        for message in messages
    ] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert [
        message["tool_call_id"]
        for message in messages
        if message["role"] == "tool"
    ] == ["call_a", "call_b"]

def test_tool_limit_blocks_whole_group(settings):
    tools = FakeTools()
    client, create = make_client(
        [
            response(
                calls=[
                    tool_call(
                        "call_a",
                        "load_dataset",
                        dataset_id="demo",
                    ),
                    tool_call(
                        "call_b",
                        "evaluate_retrieval",
                        data_id="data_demo",
                        k=3,
                    ),
                ]
            )
        ]
    )
    agent = ToolAgent(
        client=client,
        settings=settings,
        tools=tools,
        max_tool_calls=1,
    )
    result = asyncio.run(agent.run("Проверка лимита."))
    assert result["agent"]["status"] == "tool_limit"
    assert result["agent"]["executed_tool_call_count"] == 0
    assert tools.events == []
    assert create.await_count == 1
    assert len(result["tool_dispatches"]) == 2
    assert all(
        item["executed"] is False
        for item in result["tool_dispatches"]
    )

def test_step_limit_stops_further_requests(settings):
    tools = FakeTools()
    client, create = make_client(
        [
            response(
                calls=[
                    tool_call(
                        "call_1",
                        "load_dataset",
                        dataset_id="demo",
                    )
                ]
            )
        ]
    )
    agent = ToolAgent(
        client=client,
        settings=settings,
        tools=tools,
        max_steps=1,
    )
    result = asyncio.run(agent.run("Проверка лимита."))
    assert result["agent"]["status"] == "step_limit"
    assert create.await_count == 1
    assert len(tools.events) == 1

def test_request_size_limit_stops_before_api(settings):
    tools = FakeTools()
    client, create = make_client([])
    agent = ToolAgent(
        client=client,
        settings=settings,
        tools=tools,
        max_request_chars=1,
    )
    result = asyncio.run(agent.run("Проверка размера."))
    assert result["agent"]["status"] == "request_size_limit"
    create.assert_not_awaited()

def test_timeout_is_recorded_without_invented_usage(settings):
    tools = FakeTools()
    error = APITimeoutError(
        request=SDKRequest(
            "POST",
            "http://localhost:11434/v1/chat/completions",
        )
    )
    client, create = make_client(error)
    agent = ToolAgent(
        client=client,
        settings=settings,
        tools=tools,
    )
    result = asyncio.run(agent.run("Проверка таймаута."))
    assert result["agent"]["status"] == "error"
    assert result["agent"]["error"]["code"] == (
        "agent_llm_timeout"
    )
    assert result["agent"]["model_call_count"] == 1
    assert tools.events == []
    assert result["usage"]["all_llm"]["total_tokens"][
        "total_all_attempts"
    ] is None

def test_generation_view_preserves_decision():
    original = {
        "status": "ok",
        "data_id": "data_demo",
        "rows": [
            {
                "id": "case_1",
                "status": "ok",
                "result": {
                    "score": 0,
                    "tags": ["not_full"],
                    "explanation": "Подробности. " * 100,
                },
                "error_code": None,
            }
        ],
    }
    view = compact_tool_result(
        "evaluate_generation",
        original,
    )
    assert view["rows"][0]["result"] == {
        "score": 0,
        "tags": ["not_full"],
    }
    assert view["full_result_in_audit"] is True
    assert "explanation" in original[
        "rows"
    ][0]["result"]

def test_final_checkpoint_contains_finished_run(settings):
    snapshots = []
    tools = FakeTools()
    client, create = make_client(
        [response(text="Проверочный ответ.")]
    )
    agent = ToolAgent(
        client=client,
        settings=settings,
        tools=tools,
        on_update=snapshots.append,
    )
    result = asyncio.run(agent.run("Проверка журнала."))
    last = snapshots[-1]["agent"]
    assert last["status"] == "finished"
    assert last["finished_at_utc"] is not None
    assert last["elapsed_seconds"] is not None
    assert last == result["agent"]

