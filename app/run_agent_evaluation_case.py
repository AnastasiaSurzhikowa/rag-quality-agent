"""исполнитель одной попытки оценки агента"""
import argparse
import asyncio
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from types import SimpleNamespace
from typing import Annotated, Literal
from urllib.parse import urlsplit
from httpx2 import Request as SDKRequest
from openai import APITimeoutError
from pydantic import Field
from app.agent_evaluation_schemas import load_evaluation_suite
from app.agent_schemas import Identifier, NonEmptyText, StrictModel
from app.agent_tools import AgentTools, utc_now
from app.config import get_settings
from app.llm import (
    SYSTEM_PROMPT as JUDGE_PROMPT,
    create_llm_client,
)
from app.prompt_experiment import ollama_snapshot
from app.tool_agent import (
    SYSTEM_PROMPT as AGENT_PROMPT,
    ToolAgent,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_ROOT = PROJECT_ROOT / "artifacts" / "agent-evaluation"
Sha256 = Annotated[
    str,
    Field(pattern=r"^[a-f0-9]{64}$"),
]

class EvaluationJob(StrictModel):
    schema_version: Literal["agent-evaluation-job-v1"]
    suite_path: NonEmptyText
    case_id: Identifier
    output_dir: NonEmptyText
    agent_model: NonEmptyText
    judge_model: NonEmptyText
    source_sha256: dict[str, Sha256]
    input_sha256: dict[str, Sha256]
    git_commit: str | None = None
    max_steps: int = Field(default=10, ge=1, le=50)
    max_tool_calls: int = Field(default=20, ge=1, le=100)
    max_request_chars: int = Field(
        default=16000,
        ge=1000,
        le=100000,
    )

def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()

def source_fingerprints() -> dict:
    paths = sorted((PROJECT_ROOT / "app").rglob("*.py"))
    paths.append(PROJECT_ROOT / "requirements.txt")
    return {
        path.relative_to(PROJECT_ROOT).as_posix(): digest(
            path.read_bytes()
        )
        for path in paths
    }

def input_fingerprints(suite_path, suite) -> dict:
    suite_path = Path(suite_path).resolve()

    if suite_path.name in suite.registry.values():
        raise ValueError(
            "Файл сценариев не должен быть файлом набора."
        )
    paths = {
        suite_path.name: suite_path,
        **{
            filename: suite_path.parent / filename
            for filename in suite.registry.values()
        },
    }
    return {
        name: digest(path.read_bytes())
        for name, path in paths.items()
    }

def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)

def runtime_flags() -> dict:
    return {
        "fault_injected": False,
        "confirmation_seconds": 0.0,
        "confirmation_pending": False,
        "confirmation_answers": [],
        "confirmation_input_errors": [],
        "blocked_unrequested_saves": 0,
    }

def make_confirmation(
    case,
    metadata,
    checkpoint,
    *,
    read_input=None,
):
    """запрашивает реальный ответ и измеряет ожидание ввода"""
    def confirm(preview):
        if case.confirmation == "none":
            metadata["blocked_unrequested_saves"] += 1
            print(
                "Сохранение не предусмотрено запросом. "
                "Запись отклонена политикой приложения.",
                flush=True,
            )
            return False
        print("\nПодготовлен отчет:", flush=True)
        print(f"Путь: {preview.path}", flush=True)
        print(f"SHA-256: {preview.sha256}", flush=True)
        print("\nСодержимое:", flush=True)
        print(preview.content.decode("utf-8"), flush=True)
        metadata["confirmation_pending"] = True
        checkpoint()
        started = perf_counter()
        try:
            while True:
                reader = read_input if read_input is not None else input
                answer = reader(
                    "\nСохранить этот отчет? "
                    "Введи «да» или «нет»: "
                ).strip().casefold()

                if answer in {"да", "нет"}:
                    metadata["confirmation_answers"].append(answer)
                    return answer == "да"

                print("Нужно ввести «да» или «нет».", flush=True)
        except (EOFError, OSError) as error:
            metadata["confirmation_input_errors"].append(
                type(error).__name__
            )
            return False
        finally:
            metadata["confirmation_seconds"] += (
                perf_counter() - started
            )
            metadata["confirmation_pending"] = False
            checkpoint()
    return confirm

def make_judge_client(client, case, metadata, base_url):
    """подменяет только первый запрос в явно тестовом режиме"""
    if case.fault == "none":
        return client
    async def create(**kwargs):
        if not metadata["fault_injected"]:
            metadata["fault_injected"] = True
            raise APITimeoutError(
                request=SDKRequest(
                    "POST",
                    str(base_url).rstrip("/")
                    + "/chat/completions",
                )
            )
        return await client.chat.completions.create(**kwargs)
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=create,
            )
        )
    )

def require_evaluation_path(path) -> Path:
    resolved = Path(path).resolve()
    root = EVALUATION_ROOT.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(
            "Путь должен находиться внутри "
            "artifacts/agent-evaluation."
        )
    return resolved

async def run_case(job_path) -> int:
    job_path = require_evaluation_path(job_path)
    job = EvaluationJob.model_validate_json(
        job_path.read_text(encoding="utf-8-sig")
    )
    output_dir = require_evaluation_path(job.output_dir)
    suite_path = require_evaluation_path(job.suite_path)
    if job_path.parent != output_dir:
        raise ValueError(
            "Файл задания должен находиться в папке попытки."
        )
    # папку и job.json заранее создает запускающий процесс
    # повторное выполнение того же задания запрещено
    with (output_dir / "worker.lock").open(
        "x",
        encoding="utf-8",
    ) as lock:
        lock.write(utc_now())
    if (
        (output_dir / "run.json").exists()
        or (output_dir / "reports").exists()
    ):
        raise ValueError("В папке уже есть результаты попытки.")
    suite = load_evaluation_suite(suite_path)
    case = next(
        (item for item in suite.cases if item.id == job.case_id),
        None,
    )
    if case is None:
        raise ValueError("Сценарий отсутствует в наборе.")
    if source_fingerprints() != job.source_sha256:
        raise RuntimeError("Код изменился после подготовки задания.")
    if input_fingerprints(suite_path, suite) != job.input_sha256:
        raise RuntimeError("Данные изменились после подготовки задания.")
    settings = get_settings()
    url = urlsplit(str(settings.base_url))
    if url.username or url.password or url.query or url.fragment:
        raise ValueError(
            "Адрес API должен быть без учетных данных, "
            "query и fragment."
        )
    agent_settings = settings.model_copy(update={
        "model": job.agent_model.strip(),
        "temperature": 0.0,
    })
    judge_settings = settings.model_copy(update={
        "model": job.judge_model.strip(),
        "temperature": 0.0,
    })
    metadata = {
        "started_at_utc": utc_now(),
        "suite_id": suite.suite_id,
        "case_id": case.id,
        "mode": case.mode,
        "fault": case.fault,
        "git_commit": job.git_commit,
        "base_url": str(settings.base_url),
        "agent_model": agent_settings.model,
        "judge_model": judge_settings.model,
        "python_version": platform.python_version(),
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in (
                "openai",
                "pydantic",
                "pydantic-settings",
            )
        },
        "source_sha256": job.source_sha256,
        "input_sha256": job.input_sha256,
        "source_unchanged": True,
        "inputs_unchanged": True,
        "agent_prompt_sha256": digest(
            AGENT_PROMPT.encode("utf-8")
        ),
        "judge_config": {
            "model": judge_settings.model,
            "temperature": 0.0,
            "max_tokens": 512,
            "timeout_seconds": judge_settings.timeout_seconds,
            "prompt_sha256": digest(
                JUDGE_PROMPT.encode("utf-8")
            ),
        },
        "money_cost": None,
        **runtime_flags(),
    }
    journal_path = output_dir / "run.json"
    printed_dispatches = 0
    agent = None
    def save_checkpoint(snapshot):
        nonlocal printed_dispatches
        write_json(
            journal_path,
            {"metadata": metadata, **snapshot},
        )
        for dispatch in snapshot["tool_dispatches"][
            printed_dispatches:
        ]:
            outcome = dispatch["result"]
            code = outcome.get("code")
            suffix = f" ({code})" if code else ""
            print(
                f"{dispatch['index']}. "
                f"{dispatch['tool']}: "
                f"{outcome['status']}{suffix}",
                flush=True,
            )
        printed_dispatches = len(snapshot["tool_dispatches"])

    def checkpoint():
        if agent is not None:
            save_checkpoint(agent.snapshot())
    print(f"\nСценарий: {case.id}", flush=True)
    print(f"Режим: {case.mode}", flush=True)
    print(f"Агент: {agent_settings.model}", flush=True)
    print(f"Оценщик: {judge_settings.model}", flush=True)
    print(f"Журнал: {journal_path}", flush=True)
    async with create_llm_client(settings) as client:
        judge_client = make_judge_client(
            client,
            case,
            metadata,
            settings.base_url,
        )
        tools = AgentTools(
            client=judge_client,
            settings=judge_settings,
            data_dir=suite_path.parent,
            registry=suite.registry,
            reports_dir=output_dir / "reports",
            confirm=make_confirmation(
                case,
                metadata,
                checkpoint,
            ),
        )
        agent = ToolAgent(
            client=client,
            settings=agent_settings,
            tools=tools,
            max_steps=job.max_steps,
            max_tool_calls=job.max_tool_calls,
            max_request_chars=job.max_request_chars,
            on_update=save_checkpoint,
        )
        checkpoint()
        try:
            metadata["ollama_before"] = {
                "agent": await ollama_snapshot(agent_settings),
                "judge": await ollama_snapshot(judge_settings),
            }
            checkpoint()
            await agent.run(case.request)
            metadata["ollama_after"] = {
                "agent": await ollama_snapshot(agent_settings),
                "judge": await ollama_snapshot(judge_settings),
            }
        finally:
            try:
                metadata["source_unchanged"] = (
                    source_fingerprints() == job.source_sha256
                )
                metadata["inputs_unchanged"] = (
                    input_fingerprints(suite_path, suite)
                    == job.input_sha256
                )
            except OSError as error:
                metadata["source_unchanged"] = False
                metadata["inputs_unchanged"] = False
                metadata["integrity_error_type"] = (
                    type(error).__name__
                )
            checkpoint()
    summary = agent.snapshot()["agent"]
    print(
        f"\nСтатус цикла: {summary['status']}",
        flush=True,
    )
    print(
        f"Обращений к агенту: {summary['model_call_count']}",
        flush=True,
    )
    print(
        f"Вызовов инструментов: "
        f"{summary['executed_tool_call_count']}",
        flush=True,
    )
    if summary["answer"] is not None:
        print(
            "\nОтвет агента:\n" + summary["answer"],
            flush=True,
        )
    return (
        0
        if (
            summary["status"] == "finished"
            and metadata["source_unchanged"]
            and metadata["inputs_unchanged"]
        )
        else 1
    )

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    try:
        return asyncio.run(run_case(args.job))
    except KeyboardInterrupt:
        print("Попытка прервана пользователем.", file=sys.stderr)
        return 130
    except Exception as error:
        print(
            f"Ошибка исполнителя: {type(error).__name__}",
            file=sys.stderr,
        )
        return 2

if __name__ == "__main__":
    raise SystemExit(main())