"""Последовательный прогон проверочного набора через HTTP API приложения."""

import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import math
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Self
from urllib.parse import urlsplit

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    model_validator,
)

from app.schemas import (
    ErrorTag,
    EvaluationRequest,
    EvaluationResult,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ExpectedResult(BaseModel):
    """Разметка решения; качество свободного текста не проверяется."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    score: int = Field(ge=0, le=1)
    tags: list[ErrorTag]

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        # используем уже существующие правила score и tags
        # служебное explanation нужно только для проверки схемы
        EvaluationResult(
            score=self.score,
            tags=self.tags,
            explanation="Проверка разметки.",
        )
        return self


class DatasetCase(BaseModel):
    """Один пример проверочного набора."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    id: str = Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"
    )
    request: EvaluationRequest
    expected: ExpectedResult


def reject_nonfinite(value: str) -> None:
    """Запрещает нестандартные значения JSON: NaN и Infinity."""
    raise ValueError(f"Недопустимое значение JSON: {value}")


def load_dataset(path: Path) -> list[DatasetCase]:
    """Загружает и проверяет весь набор до обращения к API."""
    data = json.loads(
        path.read_text(encoding="utf-8-sig"),
        parse_constant=reject_nonfinite,
    )

    cases = TypeAdapter(
        list[DatasetCase]
    ).validate_python(data)

    if not cases:
        raise ValueError(
            "Проверочный набор не должен быть пустым."
        )

    ids = [case.id for case in cases]

    if len(ids) != len(set(ids)):
        raise ValueError(
            "ID примеров должны быть уникальными."
        )

    return cases


def ratio(
    numerator: int,
    denominator: int,
) -> float | None:
    """Возвращает None, если отношение не определено."""
    return numerator / denominator if denominator else None


def summarize(rows: list[dict]) -> dict:
    """Рассчитывает показатели по сохраненным результатам."""
    valid = [
        row for row in rows
        if row["status"] == "ok"
    ]

    tp = fp = fn = tn = 0

    for row in valid:
        expected_error = row["expected"]["score"] == 0
        predicted_error = row["body"]["score"] == 0

        tp += int(expected_error and predicted_error)
        fp += int(not expected_error and predicted_error)
        fn += int(expected_error and not predicted_error)
        tn += int(not expected_error and not predicted_error)

    times = sorted(
        row["elapsed_seconds"] for row in rows
    )
    valid_times = [
        row["elapsed_seconds"] for row in valid
    ]

    per_tag = {}

    for tag in [
        "wrong_chunks",
        "not_full",
        "hallucination",
        "fact_distortion",
        "verbose",
    ]:
        tag_tp = sum(
            tag in row["expected"]["tags"]
            and tag in row["body"]["tags"]
            for row in valid
        )
        tag_fp = sum(
            tag not in row["expected"]["tags"]
            and tag in row["body"]["tags"]
            for row in valid
        )
        tag_fn = sum(
            tag in row["expected"]["tags"]
            and tag not in row["body"]["tags"]
            for row in valid
        )

        per_tag[tag] = {
            "support_all": sum(
                tag in row["expected"]["tags"]
                for row in rows
            ),
            "precision": ratio(
                tag_tp,
                tag_tp + tag_fp,
            ),
            "recall": ratio(
                tag_tp,
                tag_tp + tag_fn,
            ),
            "f1": ratio(
                2 * tag_tp,
                2 * tag_tp + tag_fp + tag_fn,
            ),
        }

    return {
        "total": len(rows),
        "valid": len(valid),
        "failures": len(rows) - len(valid),
        "statuses": dict(
            Counter(row["status"] for row in rows)
        ),
        "coverage": ratio(
            len(valid),
            len(rows),
        ),
        "score_accuracy_valid": ratio(
            sum(row["score_matches"] for row in valid),
            len(valid),
        ),
        "tags_exact_match_valid": ratio(
            sum(row["tags_match"] for row in valid),
            len(valid),
        ),
        "full_match_all": ratio(
            sum(row["full_match"] for row in rows),
            len(rows),
        ),
        "confusion_matrix_valid": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        },
        "error_precision_valid": ratio(
            tp,
            tp + fp,
        ),
        "error_recall_valid": ratio(
            tp,
            tp + fn,
        ),
        "error_f1_valid": ratio(
            2 * tp,
            2 * tp + fp + fn,
        ),
        "error_recall_all": ratio(
            tp,
            sum(
                row["expected"]["score"] == 0
                for row in rows
            ),
        ),
        "per_tag_valid": per_tag,
        "elapsed_total_seconds": sum(times),
        "elapsed_median_seconds": (
            median(times) if times else None
        ),
        "elapsed_p95_seconds": (
            times[math.ceil(0.95 * len(times)) - 1]
            if times else None
        ),
        "elapsed_median_valid_seconds": (
            median(valid_times)
            if valid_times else None
        ),
    }


def evaluate_case(
    client: httpx.Client,
    endpoint: str,
    case: DatasetCase,
) -> dict:
    """Отправляет один пример и сохраняет ответ либо сбой."""
    # если температура отсутствовала в JSON, оставляем ее
    # выбор серверному приложению
    payload = case.request.model_dump(
        mode="json",
        exclude_unset=True,
    )

    row = {
        "id": case.id,
        "request": payload,
        "expected": case.expected.model_dump(),
        "status": "transport_error",
        "http_status": None,
        "body": None,
        "error_type": None,
        "score_matches": False,
        "tags_match": False,
        "full_match": False,
    }

    started = perf_counter()

    try:
        response = client.post(
            endpoint,
            json=payload,
        )
        row["http_status"] = response.status_code

        try:
            row["body"] = json.loads(
                response.text,
                parse_constant=reject_nonfinite,
            )
        except ValueError:
            row["body"] = response.text
            row["status"] = (
                "invalid_json"
                if response.status_code == 200
                else "http_error"
            )
        else:
            if response.status_code != 200:
                row["status"] = "http_error"
            else:
                try:
                    result = EvaluationResult.model_validate(
                        row["body"]
                    )
                except ValueError:
                    row["status"] = "invalid_result"
                else:
                    row["status"] = "ok"

                    row["score_matches"] = (
                        result.score == case.expected.score
                    )
                    row["tags_match"] = (
                        set(result.tags)
                        == set(case.expected.tags)
                    )
                    row["full_match"] = (
                        row["score_matches"]
                        and row["tags_match"]
                    )

    except httpx.TimeoutException as error:
        row["status"] = "client_timeout"
        row["error_type"] = type(error).__name__

    except httpx.RequestError as error:
        row["status"] = "transport_error"
        row["error_type"] = type(error).__name__

    row["elapsed_seconds"] = round(
        perf_counter() - started,
        6,
    )

    return row


def git_value(*args: str) -> str | None:
    """Читает сведения Git без изменения репозитория."""
    try:
        return subprocess.check_output(
            [
                "git",
                "-C",
                str(PROJECT_ROOT),
                *args,
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_metadata() -> dict:
    """Сохраняет версию клиентского кода и исходного промпта."""
    paths = [
        "app/llm.py",
        "app/schemas.py",
        "app/config.py",
        "app/main.py",
        "app/run_dataset.py",
    ]

    hashes = {
        path: hashlib.sha256(
            (PROJECT_ROOT / path).read_bytes()
        ).hexdigest()
        for path in paths
    }

    prompt_hash = None

    tree = ast.parse(
        (PROJECT_ROOT / "app/llm.py").read_text(
            encoding="utf-8-sig"
        )
    )

    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name)
            and target.id == "SYSTEM_PROMPT"
            for target in node.targets
        ):
            value = node.value

            if (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Attribute)
                and value.func.attr == "strip"
            ):
                prompt = ast.literal_eval(
                    value.func.value
                ).strip()
            else:
                prompt = ast.literal_eval(value)

            prompt_hash = hashlib.sha256(
                prompt.encode("utf-8")
            ).hexdigest()

    status = git_value("status", "--porcelain")

    return {
        "client_git_commit": git_value(
            "rev-parse",
            "HEAD",
        ),
        "client_git_dirty": (
            None if status is None else bool(status)
        ),
        "client_source_sha256": hashes,
        "client_prompt_sha256": prompt_hash,
        "server_identity_verified": False,
    }


def save_run(path: Path, run: dict) -> None:
    """Обновляет JSON через временный файл."""
    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            run,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


def run_dataset(
    dataset: Path,
    output_dir: Path,
    endpoint: str,
    model_label: str,
    run_label: str,
    timeout: float = 150,
    transport: httpx.BaseTransport | None = None,
) -> dict:
    """Выполняет прогон и сохраняет результаты после каждого примера."""
    run_started = perf_counter()

    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(
            "Тайм-аут должен быть конечным положительным числом."
        )

    url = urlsplit(endpoint)

    if (
        url.scheme not in {"http", "https"}
        or not url.netloc
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise ValueError(
            "Нужен HTTP(S)-адрес endpoint без учетных данных, "
            "query и fragment."
        )

    # Проверяем весь набор до первого запроса.
    cases = load_dataset(dataset)

    metadata = {
        "dataset_path": str(dataset),
        "dataset_sha256": hashlib.sha256(
            dataset.read_bytes()
        ).hexdigest(),
        "endpoint": endpoint,
        "model_label": model_label,
        "run_label": run_label,
        "model_label_source": (
            "user_provided_not_verified_by_api"
        ),
        "client_timeout_seconds": timeout,
        "retries": 0,
        "python_version": sys.version.split()[0],
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in ["httpx", "pydantic"]
        },
        **source_metadata(),
    }

    # существующие результаты не перезаписываем
    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    run = {
        "format_version": 1,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "finished_at_utc": None,
        "complete": False,
        "wall_elapsed_seconds": None,
        "planned_cases": len(cases),
        "metadata": metadata,
        "rows": [],
        "summary": summarize([]),
    }

    save_run(output_dir / "run.json", run)

    with httpx.Client(
        timeout=timeout,
        transport=transport,
        follow_redirects=False,
        trust_env=False,
    ) as client:
        with (output_dir / "table.csv").open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as handle:
            writer = csv.writer(
                handle,
                delimiter=";",
            )
            writer.writerow(["запрос", "результат"])
            handle.flush()

            for case in cases:
                row = evaluate_case(
                    client,
                    endpoint,
                    case,
                )
                run["rows"].append(row)

                result = {
                    key: row[key]
                    for key in [
                        "status",
                        "http_status",
                        "body",
                        "error_type",
                    ]
                }

                writer.writerow([
                    json.dumps(
                        row["request"],
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                    json.dumps(
                        result,
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                ])
                handle.flush()

                run["summary"] = summarize(run["rows"])
                save_run(output_dir / "run.json", run)

                print(
                    f"{len(run['rows'])}/{len(cases)} "
                    f"{case.id}: {row['status']}"
                )

    run["complete"] = True
    run["finished_at_utc"] = datetime.now(UTC).isoformat()
    run["wall_elapsed_seconds"] = round(
        perf_counter() - run_started,
        6,
    )

    save_run(output_dir / "run.json", run)

    return run


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:8000/evaluate",
    )
    parser.add_argument(
        "--model-label",
        required=True,
        help=(
            "Метка фактической настройки сервера; "
            "API её не подтверждает."
        ),
    )
    parser.add_argument(
        "--run-label",
        required=True,
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=150,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
    )

    args = parser.parse_args()

    output = (
        args.output_dir
        or PROJECT_ROOT
        / "artifacts/iterative-evaluation/runs"
        / datetime.now(UTC).strftime(
            "%Y%m%dT%H%M%S%fZ"
        )
    )

    try:
        run = run_dataset(
            args.dataset,
            output,
            args.endpoint,
            args.model_label,
            args.run_label,
            args.timeout,
        )
    except (OSError, ValueError) as error:
        print(
            "Ошибка подготовки/сохранения прогона: "
            f"{type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 2

    print(
        json.dumps(
            run["summary"],
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Результаты: {output}")

    # несовпадение с разметкой - результат эксперимента
    # технические сбои обозначаются кодом завершения 1
    return 1 if run["summary"]["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())