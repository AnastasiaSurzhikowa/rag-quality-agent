"""запуск агента из терминала с сохранением журнала"""
import argparse
import asyncio
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from urllib.parse import urlsplit
from uuid import uuid4
from app.agent_tools import (
    AgentTools,
    console_confirm,
    utc_now,
)
from app.config import get_settings
from app.llm import create_llm_client
from app.prompt_experiment import ollama_snapshot
from app.run_dataset import git_value
from app.tool_agent import ToolAgent

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_FILES = (
    "app/agent_schemas.py",
    "app/agent_tools.py",
    "app/tool_agent.py",
    "app/run_agent.py",
    "app/config.py",
    "app/llm.py",
    "app/schemas.py",
    "app/retrieval_metrics.py",
    "app/run_dataset.py",
    "app/prompt_experiment.py",
    "requirements.txt",
)

def source_hashes() -> dict:
    return {
        name: hashlib.sha256(
            (PROJECT_ROOT / name).read_bytes()
        ).hexdigest()
        for name in SOURCE_FILES
    }

async def run_once(args) -> int:
    settings = get_settings()
    agent_model = (
        args.model
        if args.model is not None
        else settings.model
    ).strip()
    judge_model = (
        args.judge_model
        if args.judge_model is not None
        else settings.model
    ).strip()
    if not agent_model or not judge_model:
        raise ValueError(
            "Название модели не должно быть пустым."
        )
    url = urlsplit(str(settings.base_url))
    if (
        url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise ValueError(
            "Адрес LLM должен быть без учетных данных, "
            "query и fragment."
        )
    agent_settings = settings.model_copy(
        update={
            "model": agent_model,
            "temperature": 0.0,
        }
    )
    judge_settings = settings.model_copy(
        update={
            "model": judge_model,
            "temperature": 0.0,
        }
    )
    run_id = (
        utc_now()
        .replace(":", "")
        .replace(".", "")
        .replace("+", "_")
        + "_"
        + uuid4().hex[:8]
    )
    output_dir = (
        PROJECT_ROOT
        / "artifacts"
        / "agent-tools"
        / "runs"
        / run_id
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    journal_path = output_dir / "run.json"
    temporary_path = output_dir / "run.json.tmp"
    metadata = {
        "started_at_utc": utc_now(),
        "base_url": str(settings.base_url),
        "agent_model": agent_model,
        "judge_model": judge_model,
        "python_version": platform.python_version(),
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in (
                "openai",
                "pydantic",
                "pydantic-settings",
            )
        },
        "git_commit": git_value("rev-parse", "HEAD"),
        "git_status": git_value("status", "--porcelain"),
        "source_sha256": source_hashes(),
        "latency_scope": (
            "Цикл агента, инструменты, промежуточное "
            "журналирование и ожидание подтверждения."
        ),
        "money_cost": None,
        "money_cost_note": (
            "Денежная стоимость локальных вычислений "
            "не измерялась."
        ),
    }
    printed_dispatches = 0
    def save_checkpoint(snapshot: dict) -> None:
        nonlocal printed_dispatches
        payload = {
            "metadata": metadata,
            **snapshot,
        }
        temporary_path.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(journal_path)
        new_dispatches = snapshot["tool_dispatches"][
            printed_dispatches:
        ]
        for dispatch in new_dispatches:
            result = dispatch["result"]
            code = result.get("code")
            suffix = (
                f" ({code})"
                if code is not None
                else ""
            )
            print(
                f"{dispatch['index']}. "
                f"{dispatch['tool']}: "
                f"{result['status']}{suffix}",
                flush=True,
            )
        printed_dispatches = len(
            snapshot["tool_dispatches"]
        )
    print(f"Агент: {agent_model}", flush=True)
    print(f"Оценщик: {judge_model}", flush=True)
    print(f"Журнал: {journal_path}", flush=True)
    metadata["ollama_before"] = await ollama_snapshot(
        agent_settings
    )
    async with create_llm_client(settings) as client:
        tools = AgentTools(
            client=client,
            settings=judge_settings,
            confirm=console_confirm,
        )
        agent = ToolAgent(
            client=client,
            settings=agent_settings,
            tools=tools,
            max_steps=args.max_steps,
            max_tool_calls=args.max_tool_calls,
            on_update=save_checkpoint,
        )
        try:
            result = await agent.run(args.request)
        finally:
            metadata["ollama_after"] = (
                await ollama_snapshot(agent_settings)
            )
            save_checkpoint(agent.snapshot())
    summary = result["agent"]
    print(
        f"\nСтатус цикла: {summary['status']}",
        flush=True,
    )
    print(
        f"Обращений к модели: "
        f"{summary['model_call_count']}",
        flush=True,
    )
    print(
        f"Вызовов инструментов: "
        f"{summary['executed_tool_call_count']}",
        flush=True,
    )
    print(
        f"Время цикла: {summary['elapsed_seconds']} с",
        flush=True,
    )
    if summary["answer"] is not None:
        print(
            "\nОтвет агента:\n" + summary["answer"],
            flush=True,
        )
    if summary["error"] is not None:
        print(
            "\nПричина остановки:",
            summary["error"]["code"],
            summary["error"]["message"],
            flush=True,
        )
    print(f"\nЖурнал: {journal_path}", flush=True)
    return 0 if summary["status"] == "finished" else 1

def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
    )
    parser.add_argument(
        "--request",
        required=True,
        help="Запрос пользователя к агенту.",
    )
    parser.add_argument(
        "--model",
        help="Модель агента; по умолчанию из .env.",
    )
    parser.add_argument(
        "--judge-model",
        help="Модель оценщика; по умолчанию из .env.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=20,
    )
    args = parser.parse_args()
    if not args.request.strip():
        parser.error("Запрос не должен быть пустым.")
    if args.max_steps < 1 or args.max_tool_calls < 1:
        parser.error("Лимиты должны быть положительными.")
    try:
        return asyncio.run(run_once(args))
    except KeyboardInterrupt:
        print(
            "\nЗапуск прерван. Проверь сохраненный журнал.",
            file=sys.stderr,
        )
        return 130
    except Exception as error:
        print(
            f"Ошибка запуска: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 2

if __name__ == "__main__":
    raise SystemExit(main())