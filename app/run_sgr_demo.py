"""Короткий реальный прогон SGR с полным сохранением проверяемого вывода."""

import argparse
import asyncio
import csv
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from openai import APIConnectionError, APIError, APITimeoutError
from pydantic import ValidationError

from app.config import get_settings
from app.llm import LLMResponseError, LLMTrace, create_llm_client
from app.run_dataset import load_dataset, save_run
from app.sgr import SGR_MAX_TOKENS, SGR_SYSTEM_PROMPT, evaluate_sgr
from app.sgr_schemas import SGREvaluation


DEFAULT_IDS = [
    "hours_correct", "hours_distortion", "hours_incomplete",
    "hours_addition", "missing_context_refusal",
]


def persist(output: Path, run: dict) -> None:
    valid = [row for row in run["rows"] if row["status"] == "ok"]
    run["summary"] = {
        "planned": run["planned_cases"], "attempted": len(run["rows"]),
        "valid": len(valid), "failures": len(run["rows"]) - len(valid),
        "full_matches": sum(row["full_match"] for row in run["rows"]),
        "full_match_all": (
            sum(row["full_match"] for row in run["rows"]) / len(run["rows"])
            if run["rows"] else None
        ),
    }
    save_run(output / "audit.json", run)
    with (output / "summary.csv.tmp").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow([
            "id", "status", "full_match", "elapsed_seconds",
            "prompt_tokens", "completion_tokens", "total_tokens",
        ])
        for row in run["rows"]:
            writer.writerow([
                row["id"], row["status"], row["full_match"], row["elapsed_seconds"],
                row["trace"]["prompt_tokens"], row["trace"]["completion_tokens"],
                row["trace"]["total_tokens"],
            ])
    (output / "summary.csv.tmp").replace(output / "summary.csv")


async def run_demo(dataset: Path, output: Path, ids: list[str], model: str) -> dict:
    cases = {case.id: case for case in load_dataset(dataset)}
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Нужен непустой список ID без повторов.")
    missing = [case_id for case_id in ids if case_id not in cases]
    if missing:
        raise ValueError(f"ID не найдены в наборе: {', '.join(missing)}")
    if not model.strip():
        raise ValueError("Нужно название модели.")
    settings = get_settings().model_copy(update={"model": model, "temperature": 0.0})
    url = urlsplit(str(settings.base_url))
    if url.username or url.password or url.query or url.fragment:
        raise ValueError("Для сохраняемого base_url не допускаются учетные данные, query и fragment.")

    output.mkdir(parents=True, exist_ok=False)
    schema = SGREvaluation.model_json_schema()
    (output / "schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "prompt.txt").write_text(
        SGR_SYSTEM_PROMPT + "\n\nJSON Schema:\n" + json.dumps(
            schema, ensure_ascii=False, separators=(",", ":"),
        ), encoding="utf-8",
    )
    run = {
        "format_version": "sgr-audit-v1",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "finished_at_utc": None, "complete": False,
        "planned_cases": len(ids),
        "metadata": {
            "model_requested": model, "base_url": str(settings.base_url),
            "temperature": 0.0, "max_tokens": SGR_MAX_TOKENS,
            "timeout_seconds": settings.timeout_seconds, "retries": 0,
            "dataset_name": dataset.name, "selected_ids": ids,
            "schema_version": "sgr-v2", "prompt_version": "sgr-v2",
            "python_version": sys.version.split()[0],
            "validation_scope": "Структура, связи этапов и точность цитат; не доказательство правильности оценки.",
        },
        "rows": [],
    }
    persist(output, run)
    try:
        async with create_llm_client(settings) as client:
            for case_id in ids:
                case = cases[case_id]
                request = case.request.model_copy(update={"temperature": 0.0})
                trace = LLMTrace()
                row = {
                    "id": case_id, "request": request.model_dump(mode="json"),
                    "expected": case.expected.model_dump(),
                    "status": "not_completed", "validated": None,
                    "validation_errors": [], "error_type": None,
                    "full_match": False,
                }
                started = perf_counter()
                interrupted = False
                try:
                    result = await evaluate_sgr(request, client, settings, trace=trace)
                    row["validated"] = result.model_dump(mode="json")
                    row["status"] = "ok"
                    row["full_match"] = (
                        result.result.score == case.expected.score
                        and set(result.result.tags) == set(case.expected.tags)
                    )
                except asyncio.CancelledError:
                    row["status"] = "interrupted"
                    interrupted = True
                except ValidationError as error:
                    row["status"] = "validation_error"
                    row["error_type"] = type(error).__name__
                    row["validation_errors"] = error.errors(
                        include_input=False, include_context=False, include_url=False,
                    )
                except APITimeoutError as error:
                    row["status"] = "llm_timeout"
                    row["error_type"] = type(error).__name__
                except APIConnectionError as error:
                    row["status"] = "llm_unavailable"
                    row["error_type"] = type(error).__name__
                except LLMResponseError as error:
                    row["status"] = "invalid_llm_response"
                    row["error_type"] = type(error).__name__
                    row["error_message"] = str(error)
                except APIError as error:
                    row["status"] = "llm_api_error"
                    row["error_type"] = type(error).__name__
                row["elapsed_seconds"] = round(perf_counter() - started, 6)
                row["trace"] = asdict(trace)
                run["rows"].append(row)
                persist(output, run)
                print(
                    f"{len(run['rows'])}/{len(ids)} {case_id}: {row['status']}, "
                    f"match={row['full_match']}, {row['elapsed_seconds']:.2f}s, "
                    f"tokens={trace.total_tokens}", flush=True,
                )
                if interrupted:
                    raise asyncio.CancelledError
        run["complete"] = len(run["rows"]) == len(ids)
    finally:
        run["finished_at_utc"] = datetime.now(UTC).isoformat()
        persist(output, run)
    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/evaluation_dev.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--ids", nargs="+", default=DEFAULT_IDS)
    args = parser.parse_args()
    try:
        run = asyncio.run(run_demo(args.dataset, args.output_dir, args.ids, args.model))
    except KeyboardInterrupt:
        print("Прогон прерван; завершенные попытки сохранены.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Ошибка запуска: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(json.dumps(run["summary"], ensure_ascii=False, indent=2))
    print(f"Результаты: {args.output_dir}")
    return int(run["summary"]["failures"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
