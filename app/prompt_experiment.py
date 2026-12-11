"""Последовательный эксперимент с версиями промпта через ту же evaluate_answer."""

import argparse
import asyncio
import csv
import hashlib
import importlib.metadata
import json
import random
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median, pstdev
from time import perf_counter
from urllib.parse import urlsplit

import httpx
from openai import APIConnectionError, APIError, APITimeoutError

from app.config import get_settings
from app.llm import LLMResponseError, LLMTrace, create_llm_client, evaluate_answer
from app.prompt_variants import (
    VARIANT_DESCRIPTIONS,
    VARIANT_ORDER,
    format_user_message,
    get_prompt,
)
from app.run_dataset import load_dataset, save_run, summarize
from app.schemas import EvaluationResult


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_read(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), *args],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def usage_summary(rows: list[dict]) -> dict:
    """Не выдает сумму известных значений за расход всех попыток."""
    summary = {"attempts": len(rows)}
    for field in TOKEN_FIELDS:
        values = [row[field] for row in rows if row.get(field) is not None]
        summary[field] = {
            "measured_attempts": len(values),
            "measured_sum": sum(values) if values else None,
            "total_all_attempts": (
                sum(values) if rows and len(values) == len(rows) else None
            ),
            "mean_measured": mean(values) if values else None,
        }
    return summary


def summarize_variant(rows: list[dict]) -> dict:
    result = summarize(rows)
    times = [row["elapsed_seconds"] for row in rows]
    result["latency_min_seconds"] = min(times) if times else None
    result["latency_max_seconds"] = max(times) if times else None
    result["latency_mean_seconds"] = mean(times) if times else None
    result["latency_std_seconds"] = pstdev(times) if len(times) > 1 else None
    result["usage"] = usage_summary(rows)
    result["response_models"] = sorted({
        row["response_model"] for row in rows if row.get("response_model")
    })
    result["per_repeat"] = {
        str(repeat): summarize([
            row for row in rows if row["repeat"] == repeat
        ])
        for repeat in sorted({row["repeat"] for row in rows})
    }
    return result


def compare_variants(rows: list[dict], before: str, after: str) -> dict:
    old = {
        (row["id"], row["repeat"]): row
        for row in rows if row["variant"] == before
    }
    new = {
        (row["id"], row["repeat"]): row
        for row in rows if row["variant"] == after
    }
    cases = []
    for key in sorted(old.keys() & new.keys()):
        was = old[key]["full_match"]
        now = new[key]["full_match"]
        transition = (
            "improved" if not was and now
            else "regressed" if was and not now
            else "unchanged_correct" if now
            else "unchanged_incorrect"
        )
        cases.append({"id": key[0], "repeat": key[1], "transition": transition})
    return {
        "baseline": before,
        "candidate": after,
        "paired_attempts": len(cases),
        "improved": sum(c["transition"] == "improved" for c in cases),
        "regressed": sum(c["transition"] == "regressed" for c in cases),
        "cases": cases,
    }


def build_summary(run: dict) -> dict:
    variants = run["metadata"]["variants"]
    rows = run["rows"]
    baseline = "v0_baseline" if "v0_baseline" in variants else variants[0]
    return {
        "complete": run["complete"],
        "by_variant": {
            variant: summarize_variant([
                row for row in rows if row["variant"] == variant
            ])
            for variant in variants
        },
        "versus_baseline": [
            compare_variants(rows, baseline, variant)
            for variant in variants if variant != baseline
        ],
        "versus_previous_selected": [
            compare_variants(rows, previous, current)
            for previous, current in zip(variants, variants[1:])
        ],
        "warmup_usage": usage_summary(run["warmups"]),
        "all_attempts_usage": usage_summary(run["warmups"] + rows),
        "money_cost": None,
        "money_cost_note": "Стоимость оборудования и электроэнергии не измерялась.",
    }


def persist(output: Path, run: dict) -> None:
    run["summary"] = build_summary(run)
    save_run(output / "run.json", run)
    save_run(output / "summary.json", run["summary"])

    temporary = output / "summary.csv.tmp"
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow([
            "variant", "attempts", "valid", "failures", "score_accuracy_valid",
            "tags_exact_match_valid", "full_match_all", "error_precision_valid",
            "error_recall_valid", "error_f1_valid", "median_seconds",
            "p95_seconds", "prompt_tokens_total", "completion_tokens_total",
            "usage_measured_attempts",
        ])
        for variant, stats in run["summary"]["by_variant"].items():
            writer.writerow([
                variant, stats["total"], stats["valid"], stats["failures"],
                stats["score_accuracy_valid"], stats["tags_exact_match_valid"],
                stats["full_match_all"], stats["error_precision_valid"],
                stats["error_recall_valid"], stats["error_f1_valid"],
                stats["elapsed_median_seconds"], stats["elapsed_p95_seconds"],
                stats["usage"]["prompt_tokens"]["total_all_attempts"],
                stats["usage"]["completion_tokens"]["total_all_attempts"],
                stats["usage"]["total_tokens"]["measured_attempts"],
            ])
    temporary.replace(output / "summary.csv")


async def ollama_snapshot(settings) -> dict:
    """Читает метаданные локальной Ollama; не загружает и не меняет модели."""
    url = urlsplit(str(settings.base_url))
    if url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        return {"status": "not_local_ollama"}
    origin = url._replace(path="", query="", fragment="").geturl()
    result = {}
    async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
        for endpoint in ("version", "tags", "ps"):
            try:
                response = await client.get(f"{origin}/api/{endpoint}")
                response.raise_for_status()
                data = response.json()
                if endpoint == "tags":
                    result["selected_model"] = next((
                        item for item in data.get("models", [])
                        if settings.model in {item.get("name"), item.get("model")}
                    ), None)
                else:
                    result[endpoint] = data
            except (httpx.HTTPError, ValueError) as error:
                result[endpoint] = {"error_type": type(error).__name__}
    return result


def make_schedule(case_ids: list[str], variants: list[str], repeats: int, seed: int) -> list[dict]:
    """Перемешивает пары "пример - версия" внутри каждого повтора."""
    rng = random.Random(seed)
    schedule = []
    for repeat in range(1, repeats + 1):
        batch = [
            {"id": case_id, "variant": variant, "repeat": repeat}
            for case_id in case_ids for variant in variants
        ]
        rng.shuffle(batch)
        schedule.extend(batch)
    return schedule


async def evaluate_case(case, variant: str, repeat: int, client, settings) -> dict:
    request = case.request.model_copy(update={"temperature": 0.0})
    input_data = request.model_dump(exclude={"temperature"})
    message = format_user_message(input_data, variant)
    trace = LLMTrace()
    row = {
        "id": case.id, "variant": variant, "repeat": repeat,
        "request": request.model_dump(mode="json"),
        "expected": case.expected.model_dump(),
        "user_message": message,
        "user_message_sha256": sha256(message),
        "status": "not_completed", "body": None, "error_type": None,
        "score_matches": False, "tags_match": False, "full_match": False,
    }
    started = perf_counter()
    try:
        result = await evaluate_answer(
            request=request, client=client, settings=settings,
            system_prompt=get_prompt(variant), user_message=message, trace=trace,
        )
        row["body"] = result.model_dump()
        row["status"] = "ok"
        row["score_matches"] = result.score == case.expected.score
        row["tags_match"] = set(result.tags) == set(case.expected.tags)
        row["full_match"] = row["score_matches"] and row["tags_match"]
    except asyncio.CancelledError:
        row["status"] = "interrupted"
    except APITimeoutError as error:
        row["status"] = "llm_timeout"
        row["error_type"] = type(error).__name__
    except APIConnectionError as error:
        row["status"] = "llm_unavailable"
        row["error_type"] = type(error).__name__
    except LLMResponseError as error:
        row["status"] = "invalid_llm_response"
        row["error_type"] = type(error).__name__
    except APIError as error:
        row["status"] = "llm_api_error"
        row["error_type"] = type(error).__name__
    row["elapsed_seconds"] = round(perf_counter() - started, 6)
    row.update(asdict(trace))
    return row


async def run_experiment(
    dataset: Path,
    output: Path,
    variants: list[str],
    repeats: int,
    model: str,
    *,
    limit: int | None = None,
    warmup_per_variant: int = 1,
    order_seed: int = 20261211,
) -> dict:
    if repeats < 1 or warmup_per_variant < 0 or (limit is not None and limit < 1):
        raise ValueError("Повторы и limit должны быть положительными; прогрев - неотрицательным.")
    if not variants or len(set(variants)) != len(variants):
        raise ValueError("Нужен непустой список версий без повторов.")
    for variant in variants:
        get_prompt(variant)
    if not model.strip():
        raise ValueError("Нужно название модели.")

    all_cases = load_dataset(dataset)
    cases = all_cases if limit is None else all_cases[:limit]
    by_id = {case.id: case for case in cases}
    settings = get_settings().model_copy(update={"model": model, "temperature": 0.0})
    schedule = make_schedule(list(by_id), variants, repeats, order_seed)
    source_files = [
        "app/llm.py", "app/config.py", "app/schemas.py",
        "app/prompt_variants.py", "app/prompt_experiment.py", "app/run_dataset.py",
    ]
    source_hashes = {
        name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
        for name in source_files
    }
    safe_url = urlsplit(str(settings.base_url))
    if safe_url.username or safe_url.password or safe_url.query or safe_url.fragment:
        raise ValueError("Используйте base_url без учетных данных, query и fragment.")

    output.mkdir(parents=True, exist_ok=False)
    run = {
        "format_version": "prompt-experiment-v1",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "finished_at_utc": None, "complete": False,
        "wall_elapsed_seconds": None,
        "metadata": {
            "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
            "dataset_name": dataset.name, "dataset_total_cases": len(all_cases),
            "selected_case_ids": list(by_id), "variants": variants,
            "repeats": repeats, "warmup_per_variant": warmup_per_variant,
            "planned_measured_attempts": len(schedule),
            "planned_warmup_attempts": len(variants) * warmup_per_variant,
            "model_requested": model, "base_url": str(settings.base_url),
            "temperature": 0.0, "max_tokens": 512, "stream": False,
            "timeout_seconds": settings.timeout_seconds, "retries": 0,
            "order_seed": order_seed, "generation_seed": None,
            "python_version": sys.version.split()[0],
            "package_versions": {
                name: importlib.metadata.version(name)
                for name in ("openai", "pydantic", "httpx", "pydantic-settings")
            },
            "git_commit": git_read("rev-parse", "HEAD"),
            "git_status": git_read("status", "--porcelain"),
            "source_sha256": source_hashes,
            "output_schema": EvaluationResult.model_json_schema(),
            "prompt_snapshots": {
                variant: {
                    "description": VARIANT_DESCRIPTIONS[variant],
                    "system_prompt": get_prompt(variant),
                    "sha256": sha256(get_prompt(variant)),
                }
                for variant in variants
            },
            "latency_scope": "Прямой вызов evaluate_answer; HTTP FastAPI не включен.",
            "limitations": [
                "Прогрев исключен из качества и сравнительной задержки; его расход сохранен отдельно.",
                "Кэш префиксов, фоновая нагрузка и температура CPU не контролируются.",
                "Отсутствующее usage не заменяется нулями; денежная стоимость не измеряется.",
            ],
        },
        "schedule": schedule, "warmups": [], "rows": [],
    }
    persist(output, run)
    started = perf_counter()
    try:
        run["metadata"]["ollama_before"] = await ollama_snapshot(settings)
        persist(output, run)
        async with create_llm_client(settings) as client:
            for variant in variants:
                for _ in range(warmup_per_variant):
                    row = await evaluate_case(cases[0], variant, 0, client, settings)
                    run["warmups"].append(row)
                    persist(output, run)
                    print(f"warmup {variant}: {row['status']}", flush=True)
                    if row["status"] == "interrupted":
                        raise asyncio.CancelledError
                    if row["status"] in {"llm_timeout", "llm_unavailable", "llm_api_error"}:
                        raise RuntimeError("Ошибка связи с моделью при прогреве; результаты сохранены.")

            for job in schedule:
                row = await evaluate_case(
                    by_id[job["id"]], job["variant"], job["repeat"], client, settings,
                )
                run["rows"].append(row)
                persist(output, run)
                print(
                    f"{len(run['rows'])}/{len(schedule)} "
                    f"{row['variant']} repeat={row['repeat']} {row['id']}: "
                    f"{row['status']}, {row['elapsed_seconds']:.2f}s, "
                    f"tokens={row['total_tokens']}",
                    flush=True,
                )
                if row["status"] == "interrupted":
                    raise asyncio.CancelledError
        run["metadata"]["ollama_after"] = await ollama_snapshot(settings)
        run["complete"] = len(run["rows"]) == len(schedule)
    finally:
        run["finished_at_utc"] = datetime.now(UTC).isoformat()
        run["wall_elapsed_seconds"] = round(perf_counter() - started, 6)
        persist(output, run)
    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--variants", nargs="+", choices=VARIANT_ORDER, default=list(VARIANT_ORDER))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup-per-variant", type=int, default=1)
    parser.add_argument("--order-seed", type=int, default=20261211)
    args = parser.parse_args()
    try:
        run = asyncio.run(run_experiment(
            args.dataset, args.output_dir, args.variants, args.repeats, args.model,
            limit=args.limit, warmup_per_variant=args.warmup_per_variant,
            order_seed=args.order_seed,
        ))
    except KeyboardInterrupt:
        print("Прогон прерван. Завершенные попытки сохранены.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Прогон не завершен: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(f"Результаты: {args.output_dir}")
    for variant, stats in run["summary"]["by_variant"].items():
        tokens = stats["usage"]["total_tokens"]
        print(
            f"{variant}: valid={stats['valid']}/{stats['total']}, "
            f"full_match={stats['full_match_all']}, "
            f"median={stats['elapsed_median_seconds']}s, "
            f"usage={tokens['measured_attempts']}/{stats['total']}"
        )
    return int(any(row["status"] != "ok" for row in run["warmups"] + run["rows"]))


if __name__ == "__main__":
    raise SystemExit(main())
