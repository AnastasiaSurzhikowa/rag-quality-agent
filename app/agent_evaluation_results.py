"""проверка результатов инструментов и сохраненного отчета"""
import hashlib
import json
from math import isclose
from pathlib import Path
from app.agent_evaluation_schemas import RetrievalReference
from app.agent_schemas import (
    AgentDataset,
    CompareLabelsResult,
    EvaluateGenerationResult,
    EvaluateRetrievalResult,
    SaveReportResult,
)
from app.retrieval_metrics import metrics_at_k

REPORT_FIELDS = {
    "schema_version",
    "data_id",
    "source_sha256",
    "dataset",
    "judge_config",
    "results",
    "generation_log",
}

def same_values(actual, expected) -> bool:
    """сравнивает структуры с допуском для дробных чисел"""
    if type(expected) is float:
        return (
            type(actual) in (int, float)
            and isclose(
                actual,
                expected,
                rel_tol=1e-9,
                abs_tol=1e-9,
            )
        )
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(
                same_values(actual[key], value)
                for key, value in expected.items()
            )
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(
                same_values(left, right)
                for left, right in zip(actual, expected)
            )
        )
    return type(actual) is type(expected) and actual == expected

def check_retrieval_result(
    dataset: AgentDataset,
    result: EvaluateRetrievalResult,
    reference: RetrievalReference,
    *,
    expected_data_id: str,
) -> bool:
    if (
        dataset.dataset_id != reference.dataset_id
        or result.data_id != expected_data_id
        or result.k != reference.k
    ):
        return False
    available = [
        case
        for case in dataset.cases
        if case.retrieval_available
    ]
    expected_ids = {case.id for case in available}
    rows = {row.id: row for row in result.rows}
    if (
        len(rows) != len(result.rows)
        or set(rows) != expected_ids
    ):
        return False
    skipped = {
        case.id
        for case in dataset.cases
        if not case.retrieval_available
    }
    if (
        len(result.skipped_case_ids) != len(skipped)
        or set(result.skipped_case_ids) != skipped
    ):
        return False
    for case in available:
        expected_metrics = metrics_at_k(
            set(case.relevant_doc_ids),
            case.retrieved_doc_ids,
            result.k,
        )
        if not same_values(
            rows[case.id].metrics.model_dump(),
            expected_metrics,
        ):
            return False
    return same_values(
        result.summary.model_dump(),
        reference.summary.model_dump(),
    )

def generation_rows(
    dataset: AgentDataset,
    result: EvaluateGenerationResult,
) -> dict | None:
    rows = {row.id: row for row in result.rows}
    expected_ids = {case.id for case in dataset.cases}
    if (
        len(rows) != len(result.rows)
        or set(rows) != expected_ids
    ):
        return None
    return rows

def check_generation_result(
    dataset: AgentDataset,
    result: EvaluateGenerationResult,
    *,
    expected_data_id: str,
    expect_timeout: bool = False,
) -> bool:
    if result.data_id != expected_data_id:
        return False
    rows = generation_rows(dataset, result)
    if rows is None:
        return False
    available = [
        case
        for case in dataset.cases
        if case.generation_available
    ]
    if not available:
        return False
    if expect_timeout and len(available) < 2:
        return False
    timeout_id = available[0].id if expect_timeout else None

    for case in dataset.cases:
        row = rows[case.id]
        if not case.generation_available:
            if (
                row.status != "unavailable"
                or row.error_code != "missing_generation_data"
            ):
                return False
        elif case.id == timeout_id:
            if (
                row.status != "error"
                or row.error_code != "llm_timeout"
                or row.result is not None
            ):
                return False
        elif row.status != "ok":
            return False
    return True

def expected_comparison(
    dataset: AgentDataset,
    generation: EvaluateGenerationResult,
) -> dict | None:
    """независимо собирает статистику сравнения с разметкой"""
    labelled = [
        case
        for case in dataset.cases
        if case.expected is not None
    ]
    if not labelled:
        return None
    rows = generation_rows(dataset, generation)
    if rows is None:
        raise ValueError(
            "Нельзя сравнить результаты с неполным "
            "или повторяющимся набором идентификаторов."
        )
    valid = score_matches = tags_matches = full_matches = 0
    true_positive = false_positive = false_negative = 0
    mismatched = []
    for case in labelled:
        row = rows[case.id]
        score_same = tags_same = False
        if row.status == "ok":
            valid += 1
            score_same = row.result.score == case.expected.score
            tags_same = (
                set(row.result.tags) == set(case.expected.tags)
            )
            score_matches += int(score_same)
            tags_matches += int(tags_same)
            expected_error = case.expected.score == 0
            predicted_error = row.result.score == 0
            true_positive += int(
                expected_error and predicted_error
            )
            false_positive += int(
                not expected_error and predicted_error
            )
            false_negative += int(
                expected_error and not predicted_error
            )
        full_matches += int(score_same and tags_same)
        if not (score_same and tags_same):
            mismatched.append(case.id)

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None
    total = len(labelled)
    return {
        "label_source": dataset.label_source,
        "total": total,
        "valid": valid,
        "failures": total - valid,
        "score_accuracy_valid": ratio(score_matches, valid),
        "tags_exact_match_valid": ratio(tags_matches, valid),
        "full_match_all": ratio(full_matches, total),
        "error_precision_valid": ratio(
            true_positive,
            true_positive + false_positive,
        ),
        "error_recall_valid": ratio(
            true_positive,
            true_positive + false_negative,
        ),
        "mismatched_case_ids": mismatched,
    }

def check_comparison_result(
    dataset: AgentDataset,
    generation: EvaluateGenerationResult,
    comparison: CompareLabelsResult,
    *,
    expected_data_id: str,
) -> bool:
    if (
        generation.data_id != expected_data_id
        or comparison.data_id != expected_data_id
    ):
        return False
    expected = expected_comparison(dataset, generation)
    if expected is None:
        return False
    actual = comparison.model_dump()
    actual.pop("status")
    actual.pop("data_id")
    return same_values(actual, expected)

def check_saved_report(
    result: SaveReportResult,
    confirmations: list[dict],
    *,
    reports_dir: str | Path,
    expected_report: dict,
) -> dict:
    """проверяет файл, согласие и соответствие журналу
    expected_report содержит семь полей REPORT_FIELDS
    created_at_utc не сравнивается с заранее заданным временем
    """
    if set(expected_report) != REPORT_FIELDS:
        raise ValueError(
            "Нужно передать полный ожидаемый снимок отчета."
        )
    root = Path(reports_dir).resolve()
    path = Path(result.report_path).resolve()
    issues = []
    if not path.is_relative_to(root):
        return {
            "ok": False,
            "issues": ["report_outside_allowed_dir"],
        }
    try:
        raw = path.read_bytes()
    except OSError:
        return {
            "ok": False,
            "issues": ["report_missing_or_unreadable"],
        }
    digest = hashlib.sha256(raw).hexdigest()
    if digest != result.sha256:
        issues.append("sha256_mismatch")
    matching_approvals = []
    for confirmation in confirmations:
        if (
            confirmation.get("approved") is not True
            or confirmation.get("data_id") != result.data_id
            or confirmation.get("sha256") != result.sha256
        ):
            continue
        try:
            approved_path = Path(
                confirmation["path"]
            ).resolve()
        except (KeyError, TypeError, ValueError, OSError):
            continue
        if approved_path == path:
            matching_approvals.append(confirmation)
    if len(matching_approvals) != 1:
        issues.append("approval_missing_or_ambiguous")
    if result.data_id != expected_report["data_id"]:
        issues.append("report_data_id_mismatch")
    try:
        payload = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeError, ValueError):
        issues.append("invalid_report_json")
        return {"ok": False, "issues": issues}
    if not isinstance(payload, dict):
        issues.append("invalid_report_structure")
    else:
        for field in sorted(REPORT_FIELDS):
            if not same_values(
                payload.get(field),
                expected_report[field],
            ):
                issues.append(
                    f"report_field_mismatch:{field}"
                )
        timestamp = payload.get("created_at_utc")
        if not isinstance(timestamp, str) or not timestamp.strip():
            issues.append("report_timestamp_missing")
    return {
        "ok": not issues,
        "issues": issues,
    }

def no_report_files(reports_dir: str | Path) -> bool:
    """проверяет отдельную папку отчетов одного запуска"""
    root = Path(reports_dir).resolve()
    if not root.exists():
        return True
    return root.is_dir() and not any(root.iterdir())