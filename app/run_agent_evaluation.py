"""запуск серии оценки агента и пересчет результатов"""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile
from app.agent_evaluation import (
    aggregate_attempts,
    evaluate_attempt,
)
from app.agent_evaluation_schemas import (
    DEFAULT_SUITE_PATH,
    EvaluationSuite,
    load_evaluation_suite,
)
from app.agent_schemas import (
    AgentDataset,
    Identifier,
    StrictModel,
)
from app.agent_tools import utc_now
from app.config import get_settings
from app.run_agent_evaluation_case import (
    EVALUATION_ROOT,
    PROJECT_ROOT,
    EvaluationJob,
    digest,
    input_fingerprints,
    source_fingerprints,
    write_json,
)
from app.run_dataset import git_value

class AnswerReview(StrictModel):
    answer_ok: bool | None = None
    note: str = ""

class AnswerReviews(StrictModel):
    schema_version: Literal["agent-evaluation-reviews-v1"]
    reviews: dict[Identifier, AnswerReview]

def require_series_path(path) -> Path:
    path = Path(path).resolve()
    root = EVALUATION_ROOT.resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(
            "Серия должна находиться внутри "
            "artifacts/agent-evaluation."
        )
    return path

def prepare_snapshot(series_dir, suite_path, suite):
    inputs = series_dir / "inputs"
    inputs.mkdir()
    if "scenarios.json" in suite.registry.values():
        raise ValueError(
            "Имя scenarios.json зарезервировано для сценариев."
        )
    (inputs / "scenarios.json").write_bytes(
        suite_path.read_bytes()
    )
    for filename in suite.registry.values():
        (inputs / filename).write_bytes(
            (suite_path.parent / filename).read_bytes()
        )
    frozen_path = inputs / "scenarios.json"
    frozen_suite = load_evaluation_suite(frozen_path)
    sources = source_fingerprints()
    input_hashes = input_fingerprints(
        frozen_path,
        frozen_suite,
    )
    archive_path = series_dir / "snapshot.zip"
    with ZipFile(archive_path, "x", ZIP_DEFLATED) as archive:
        for name, expected_hash in sources.items():
            raw = (PROJECT_ROOT / name).read_bytes()
            if digest(raw) != expected_hash:
                raise RuntimeError(
                    "Код изменился при подготовке снимка."
                )
            archive.writestr("code/" + name, raw)
        for name, expected_hash in input_hashes.items():
            raw = (inputs / name).read_bytes()
            if digest(raw) != expected_hash:
                raise RuntimeError(
                    "Данные изменились при подготовке снимка."
                )
            archive.writestr("inputs/" + name, raw)
    return {
        "source_sha256": sources,
        "input_sha256": input_hashes,
        "snapshot_sha256": digest(archive_path.read_bytes()),
    }

def archive_attempt(directory):
    archive_path = directory / "evidence.zip"
    with ZipFile(archive_path, "x", ZIP_DEFLATED) as archive:
        for name in ("job.json", "run.json", "stderr.txt"):
            path = directory / name
            if path.is_file():
                archive.write(path, name)
        reports = directory / "reports"
        if reports.exists():
            if reports.is_symlink() or not reports.is_dir():
                raise ValueError("Некорректная папка отчетов.")
            for path in sorted(reports.iterdir()):
                if (
                    path.is_symlink()
                    or not path.is_file()
                    or not path.resolve().is_relative_to(
                        directory.resolve()
                    )
                ):
                    raise ValueError(
                        "Неожиданный объект в папке отчетов."
                    )
                archive.write(
                    path,
                    "reports/" + path.name,
                )
    return digest(archive_path.read_bytes())

def launch_worker(job_path, stderr_path, timeout, env):
    command = [
        sys.executable,
        "-B",
        "-u",
        "-X",
        "faulthandler",
        "-m",
        "app.run_agent_evaluation_case",
        "--job",
        str(job_path),
    ]
    with stderr_path.open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stderr=stderr,
        )
        try:
            return process.wait(timeout=timeout)
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise

def rebase_report_paths(journal, original_output, reports_root):
    """создает копию для проверки архива на другой машине"""
    projected = deepcopy(journal)
    path_type = (
        PureWindowsPath
        if PureWindowsPath(original_output).is_absolute()
        else PurePosixPath
    )
    original_root = path_type(original_output) / "reports"
    def remap(value):
        relative = path_type(value).relative_to(original_root)
        if ".." in relative.parts:
            raise ValueError(
                "Путь отчета выходит за исходную папку."
            )
        target = reports_root.joinpath(*relative.parts).resolve()
        if not target.is_relative_to(reports_root.resolve()):
            raise ValueError("Недопустимый путь проверки.")
        return str(target)
    for dispatch in projected["tool_dispatches"]:
        outcome = dispatch.get("result", {})
        if (
            dispatch.get("tool") == "save_report"
            and outcome.get("status") == "ok"
        ):
            outcome["report_path"] = remap(
                outcome["report_path"]
            )
    for receipt in projected["tools"]["confirmations"]:
        receipt["path"] = remap(receipt["path"])
    return projected

def restore_reports(archive, temporary_root):
    for name in archive.namelist():
        if not name.startswith("reports/"):
            continue
        relative = PurePosixPath(name)
        target = temporary_root.joinpath(
            *relative.parts
        ).resolve()
        if (
            "\\" in name
            or ".." in relative.parts
            or not target.is_relative_to(
                temporary_root.resolve()
            )
        ):
            raise ValueError(
                "Недопустимый путь внутри архива."
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(name))

def score_attempt(
    series_dir,
    row,
    case,
    suite,
    raw_inputs,
    manifest,
    answer_ok,
):
    directory = (
        series_dir / "runs" / row["attempt_id"]
    ).resolve()
    if not directory.is_relative_to(
        (series_dir / "runs").resolve()
    ):
        raise ValueError("Недопустимая папка попытки.")
    dataset = None
    source_hash = None
    if case.goal not in {"invalid_dataset", "unknown_dataset"}:
        raw = raw_inputs[suite.registry[case.dataset_id]]
        dataset = AgentDataset.model_validate_json(
            raw.decode("utf-8-sig")
        )
        source_hash = digest(raw)
    arguments = {
        "dataset": dataset,
        "source_sha256": source_hash,
        "retrieval_reference": suite.retrieval_reference,
        "wall_seconds": row.get("wall_seconds"),
        "answer_ok": answer_ok,
    }
    answer = None
    journal = None
    with TemporaryDirectory(prefix="rag-agent-evaluation-") as temp:
        temporary_root = Path(temp)
        reports_root = temporary_root / "reports"
        try:
            evidence_path = directory / "evidence.zip"
            raw_evidence = evidence_path.read_bytes()
            if digest(raw_evidence) != row.get("evidence_sha256"):
                raise ValueError("Хеш архива попытки не совпал.")

            with ZipFile(evidence_path) as archive:
                job = EvaluationJob.model_validate_json(
                    archive.read("job.json").decode("utf-8-sig")
                )
                if (
                    job.case_id != case.id
                    or job.source_sha256
                    != manifest["source_sha256"]
                    or job.input_sha256
                    != manifest["input_sha256"]
                    or job.agent_model
                    != manifest["config"]["agent_model"]
                    or job.judge_model
                    != manifest["config"]["judge_model"]
                ):
                    raise ValueError(
                        "Задание не соответствует серии."
                    )

                if "run.json" in archive.namelist():
                    journal = json.loads(
                        archive.read("run.json").decode("utf-8-sig")
                    )
                    answer = journal["agent"].get("answer")
                    restore_reports(archive, temporary_root)
                    journal = rebase_report_paths(
                        journal,
                        job.output_dir,
                        reports_root,
                    )
            score = evaluate_attempt(
                case,
                journal,
                reports_dir=reports_root,
                **arguments,
            )
        except Exception as error:
            score = evaluate_attempt(
                case,
                None,
                reports_dir=reports_root,
                **arguments,
            )
            score["issues"].append(
                f"assessment_error:{type(error).__name__}"
            )
    process_completed = (
        row.get("process_status") == "exited"
        and row.get("exit_code") == 0
    )
    score["checks"]["process_completed"] = process_completed
    if not process_completed:
        score["automatic_checks_passed"] = False
        score["goal_achieved"] = False
        score["issues"].append("worker_process_not_completed")
    score.update({
        "attempt_id": row["attempt_id"],
        "repeat": row["repeat"],
        "process_status": row["process_status"],
        "exit_code": row["exit_code"],
        "answer": answer,
    })
    return score

def summarize_series(series_dir, reviews_path=None):
    series_dir = require_series_path(series_dir)
    manifest = json.loads(
        (series_dir / "manifest.json").read_text(
            encoding="utf-8-sig"
        )
    )
    if manifest["schema_version"] != "agent-evaluation-series-v1":
        raise ValueError("Неподдерживаемая версия серии.")
    snapshot_path = series_dir / "snapshot.zip"
    if (
        digest(snapshot_path.read_bytes())
        != manifest["snapshot_sha256"]
    ):
        raise ValueError("Хеш снимка серии не совпал.")
    with ZipFile(snapshot_path) as archive:
        raw_inputs = {
            name: archive.read("inputs/" + name)
            for name in manifest["input_sha256"]
        }
        for name, expected_hash in manifest["input_sha256"].items():
            if digest(raw_inputs[name]) != expected_hash:
                raise ValueError("Поврежден снимок данных.")
        for name, expected_hash in manifest["source_sha256"].items():
            if digest(archive.read("code/" + name)) != expected_hash:
                raise ValueError("Поврежден снимок кода.")
    suite = EvaluationSuite.model_validate_json(
        raw_inputs["scenarios.json"].decode("utf-8-sig")
    )
    cases = {case.id: case for case in suite.cases}
    reviews = {}
    reviews_hash = None
    if reviews_path is not None:
        raw_reviews = Path(reviews_path).read_bytes()
        reviews_hash = digest(raw_reviews)
        parsed = AnswerReviews.model_validate_json(
            raw_reviews.decode("utf-8-sig")
        )
        reviews = parsed.reviews
        known_ids = {
            row["attempt_id"]
            for row in manifest["attempts"]
        }
        if set(reviews) - known_ids:
            raise ValueError(
                "В проверке ответов есть неизвестные попытки."
            )
    scores = []
    for row in manifest["attempts"]:
        review = reviews.get(row["attempt_id"])
        score = score_attempt(
            series_dir,
            row,
            cases[row["case_id"]],
            suite,
            raw_inputs,
            manifest,
            review.answer_ok if review else None,
        )
        score["review_note"] = review.note if review else ""
        scores.append(score)
    summary = {
        "schema_version": "agent-evaluation-summary-v1",
        "series_id": manifest["series_id"],
        "series_complete": manifest["complete"],
        "planned_runs": manifest["planned_runs"],
        "started_runs": len(manifest["attempts"]),
        "reviews_sha256": reviews_hash,
        "assessment_source_sha256": source_fingerprints(),
        "results": scores,
        "by_mode": {
            mode: aggregate_attempts([
                row for row in scores if row["mode"] == mode
            ])
            for mode in sorted({
                row["mode"] for row in scores
            })
        },
        "by_case": {
            case_id: aggregate_attempts([
                row for row in scores
                if row["case_id"] == case_id
            ])
            for case_id in sorted({
                row["case_id"] for row in scores
            })
        },
    }
    write_json(series_dir / "summary.json", summary)
    template_path = series_dir / "reviews_template.json"
    if not template_path.exists():
        write_json(template_path, {
            "schema_version": "agent-evaluation-reviews-v1",
            "reviews": {
                row["attempt_id"]: {
                    "answer_ok": None,
                    "note": "",
                }
                for row in scores
                if row["automatic_checks_passed"]
            },
        })
    print("\nРезультаты:", flush=True)
    for row in scores:
        goal = (
            "review"
            if row["goal_achieved"] is None
            else str(row["goal_achieved"])
        )
        print(
            f"{row['attempt_id']} | "
            f"{row['case_id']} | "
            f"auto={row['automatic_checks_passed']} | "
            f"plan={row['planning']['planning_correct']} | "
            f"goal={goal}",
            flush=True,
        )
    print(
        f"\nНачато: {len(scores)} из "
        f"{manifest['planned_runs']}",
        flush=True,
    )
    print(
        f"Серия завершена: {manifest['complete']}",
        flush=True,
    )
    print(
        f"Сводка: {series_dir / 'summary.json'}",
        flush=True,
    )
    print(
        f"Проверка ответов: {template_path}",
        flush=True,
    )
    return summary

def run_series(
    *,
    suite_path=DEFAULT_SUITE_PATH,
    agent_model="qwen2.5:7b-instruct-q4_K_M",
    judge_model="qwen2.5:3b",
    mode="live",
    case_ids=None,
    repeats=None,
    attempt_timeout=900.0,
):
    suite_path = Path(suite_path).resolve()
    suite = load_evaluation_suite(suite_path)
    repeats = suite.repeats if repeats is None else repeats
    if type(repeats) is not int or not 1 <= repeats <= 10:
        raise ValueError("Количество повторов: от 1 до 10.")
    if mode not in {"live", "controlled_fault", "all"}:
        raise ValueError("Неизвестный режим.")
    if (
        type(attempt_timeout) not in (int, float)
        or not math.isfinite(attempt_timeout)
        or attempt_timeout <= 0
    ):
        raise ValueError("Нужно положительное время ожидания.")
    known_ids = {case.id for case in suite.cases}
    if case_ids is not None and set(case_ids) - known_ids:
        raise ValueError("Указан неизвестный сценарий.")
    selected = [
        case
        for case in suite.cases
        if (
            (mode == "all" or case.mode == mode)
            and (case_ids is None or case.id in case_ids)
        )
    ]
    if not selected:
        raise ValueError(
            "Нет выбранных сценариев. Проверь --mode и --cases."
        )
    if case_ids is not None:
        if set(case_ids) != {case.id for case in selected}:
            raise ValueError(
                "Некоторые сценарии не соответствуют --mode."
            )
    settings = get_settings()
    url = urlsplit(str(settings.base_url))
    if url.username or url.password or url.query or url.fragment:
        raise ValueError("Адрес API содержит недопустимые поля.")
    env = os.environ.copy()
    env.update({
        "LLM_BASE_URL": str(settings.base_url),
        "LLM_MODEL": settings.model,
        "LLM_API_KEY": settings.api_key.get_secret_value(),
        "LLM_TEMPERATURE": "0",
        "LLM_TIMEOUT_SECONDS": str(settings.timeout_seconds),
    })
    agent_model = agent_model.strip()
    judge_model = judge_model.strip()
    if not agent_model or not judge_model:
        raise ValueError("Нужны названия обеих моделей.")
    git_commit = git_value("rev-parse", "HEAD")
    git_status = git_value("status", "--porcelain")
    series_id = (
        utc_now()
        .replace(":", "")
        .replace(".", "")
        .replace("+", "_")
        + "_"
        + uuid4().hex[:8]
    )
    series_dir = EVALUATION_ROOT / "series" / series_id
    series_dir.mkdir(parents=True, exist_ok=False)
    (series_dir / "runs").mkdir()
    snapshot = prepare_snapshot(
        series_dir,
        suite_path,
        suite,
    )
    frozen_path = series_dir / "inputs" / "scenarios.json"
    manifest = {
        "schema_version": "agent-evaluation-series-v1",
        "series_id": series_id,
        "started_at_utc": utc_now(),
        "finished_at_utc": None,
        "complete": False,
        "stop_reason": None,
        "suite_id": suite.suite_id,
        "git_commit": git_commit,
        "git_status": git_status,
        **snapshot,
        "config": {
            "agent_model": agent_model,
            "judge_model": judge_model,
            "mode": mode,
            "case_ids": [case.id for case in selected],
            "repeats": repeats,
            "attempt_timeout": attempt_timeout,
            "base_url": str(settings.base_url),
            "llm_timeout_seconds": settings.timeout_seconds,
        },
        "planned_runs": len(selected) * repeats,
        "attempts": [],
    }
    manifest_path = series_dir / "manifest.json"
    write_json(manifest_path, manifest)
    print(f"Серия: {series_dir}", flush=True)
    schedule = [
        (repeat, case)
        for repeat in range(1, repeats + 1)
        for case in selected
    ]
    try:
        for number, (repeat, case) in enumerate(schedule, start=1):
            if source_fingerprints() != manifest["source_sha256"]:
                manifest["stop_reason"] = "source_changed"
                break
            if (
                input_fingerprints(frozen_path, suite)
                != manifest["input_sha256"]
            ):
                manifest["stop_reason"] = "inputs_changed"
                break
            attempt_id = f"attempt-{number:03d}"
            directory = series_dir / "runs" / attempt_id
            directory.mkdir()
            job = EvaluationJob(
                schema_version="agent-evaluation-job-v1",
                suite_path=str(frozen_path.resolve()),
                case_id=case.id,
                output_dir=str(directory.resolve()),
                agent_model=agent_model,
                judge_model=judge_model,
                source_sha256=manifest["source_sha256"],
                input_sha256=manifest["input_sha256"],
                git_commit=git_commit,
            )
            job_path = directory / "job.json"
            write_json(job_path, job.model_dump(mode="json"))
            row = {
                "attempt_id": attempt_id,
                "case_id": case.id,
                "mode": case.mode,
                "repeat": repeat,
                "started_at_utc": utc_now(),
                "finished_at_utc": None,
                "process_status": "running",
                "exit_code": None,
                "wall_seconds": None,
                "error_type": None,
                "evidence_sha256": None,
            }
            manifest["attempts"].append(row)
            write_json(manifest_path, manifest)
            print(
                f"\nПопытка {number}/{len(schedule)}: "
                f"{case.id}, повтор {repeat}",
                flush=True,
            )
            started = perf_counter()
            try:
                row["exit_code"] = launch_worker(
                    job_path,
                    directory / "stderr.txt",
                    attempt_timeout,
                    env,
                )
                row["process_status"] = "exited"
            except subprocess.TimeoutExpired:
                row["process_status"] = "timeout"
                row["error_type"] = "TimeoutExpired"
            except KeyboardInterrupt:
                row["process_status"] = "interrupted"
                row["error_type"] = "KeyboardInterrupt"
            except OSError as error:
                row["process_status"] = "spawn_error"
                row["error_type"] = type(error).__name__
            finally:
                row["wall_seconds"] = perf_counter() - started
                row["finished_at_utc"] = utc_now()
                try:
                    row["evidence_sha256"] = archive_attempt(directory)
                except Exception as error:
                    row["evidence_error_type"] = type(error).__name__
                write_json(manifest_path, manifest)
            print(
                f"Процесс: {row['process_status']}, "
                f"код: {row['exit_code']}",
                flush=True,
            )
            if (
                row["process_status"] == "interrupted"
                or row["exit_code"] == 130
            ):
                manifest["stop_reason"] = "interrupted"
                break
        manifest["complete"] = (
            manifest["stop_reason"] is None
            and len(manifest["attempts"]) == len(schedule)
        )
    finally:
        manifest["finished_at_utc"] = utc_now()
        write_json(manifest_path, manifest)
        summarize_series(series_dir)
    return series_dir

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--suite", default=str(DEFAULT_SUITE_PATH))
    run.add_argument(
        "--model",
        default="qwen2.5:7b-instruct-q4_K_M",
    )
    run.add_argument("--judge-model", default="qwen2.5:3b")
    run.add_argument(
        "--mode",
        choices=["live", "controlled_fault", "all"],
        default="live",
    )
    run.add_argument("--cases", nargs="+")
    run.add_argument("--repeats", type=int)
    run.add_argument("--attempt-timeout", type=float, default=900.0)
    summarize = commands.add_parser("summarize")
    summarize.add_argument("--series", required=True)
    summarize.add_argument("--reviews")
    args = parser.parse_args()
    try:
        if args.command == "run":
            run_series(
                suite_path=args.suite,
                agent_model=args.model,
                judge_model=args.judge_model,
                mode=args.mode,
                case_ids=args.cases,
                repeats=args.repeats,
                attempt_timeout=args.attempt_timeout,
            )
        else:
            summarize_series(args.series, args.reviews)
        return 0
    except KeyboardInterrupt:
        print("Пайплайн прерван пользователем.", file=sys.stderr)
        return 130
    except Exception as error:
        print(
            f"Ошибка пайплайна: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 2

if __name__ == "__main__":
    raise SystemExit(main())