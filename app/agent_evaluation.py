"""объединение проверок одного запуска агента"""
import json
from pathlib import Path
from pydantic import ValidationError
from app.agent_evaluation_metrics import (
    aggregate_efficiency,
    extract_efficiency,
)
from app.agent_evaluation_planning import (
    ALLOWED_TOOLS,
    RESULT_MODELS,
    aggregate_planning,
    check_planning,
)
from app.agent_evaluation_results import (
    check_comparison_result,
    check_generation_result,
    check_retrieval_result,
    check_saved_report,
    expected_comparison,
    no_report_files,
)
from app.agent_evaluation_schemas import (
    EvaluationCase,
    GENERATION_GOALS,
    RETRIEVAL_GOALS,
    RetrievalReference,
)
from app.agent_schemas import AgentDataset, ToolError
from app.agent_tools import ARGUMENT_MODELS

def collect_results(journal):
    """читает проверенные параметры и результаты вызовов"""
    records = []
    issues = []
    for dispatch in journal["tool_dispatches"]:
        if dispatch.get("executed") is not True:
            continue
        name = dispatch.get("tool")
        if not isinstance(name, str) or name not in RESULT_MODELS:
            continue
        try:
            arguments = ARGUMENT_MODELS[name].model_validate_json(
                dispatch.get("arguments")
            )
        except (ValidationError, TypeError, ValueError):
            # ошибку аргументов учитывает проверка планирования
            continue
        raw = dispatch.get("result")
        try:
            if (
                isinstance(raw, dict)
                and raw.get("status")
                in {"error", "unavailable", "denied"}
                and "rows" not in raw
            ):
                outcome = ToolError.model_validate(raw)
            else:
                outcome = RESULT_MODELS[name].model_validate(raw)
        except ValidationError:
            issues.append(f"invalid_result:{name}")
            continue
        if not isinstance(outcome, ToolError):
            if name == "load_dataset":
                matches = (
                    outcome.dataset_id == arguments.dataset_id
                )
            else:
                matches = outcome.data_id == arguments.data_id
            if not matches:
                issues.append(f"result_target_mismatch:{name}")
                continue
        records.append((name, arguments, outcome))
    return records, issues

def last_positive(records, name, data_id):
    for tool, arguments, outcome in reversed(records):
        if (
            tool == name
            and not isinstance(outcome, ToolError)
            and outcome.data_id == data_id
        ):
            return outcome
    return None

def evaluate_attempt(
    case: EvaluationCase,
    journal: dict | None,
    *,
    reports_dir: str | Path,
    dataset: AgentDataset | None = None,
    source_sha256: str | None = None,
    retrieval_reference: RetrievalReference | None = None,
    wall_seconds: float | None = None,
    answer_ok: bool | None = None,
) -> dict:
    """оценивает попытку, не выполняя инструменты и запросы к LLM
    dataset и source_sha256 относятся к зафиксированному
    входному файлу, а не берутся из ответа инструмента
    answer_ok задается после просмотра финального ответа
    """
    if answer_ok is not None and type(answer_ok) is not bool:
        raise ValueError("answer_ok должен быть bool или None.")
    metadata = (
        journal.get("metadata", {})
        if journal is not None
        else {}
    )
    wait_seconds = metadata.get("confirmation_seconds")
    if metadata.get("confirmation_pending") is True:
        wait_seconds = None
    planning = check_planning(case, journal)
    efficiency = extract_efficiency(
        journal,
        wall_seconds=wall_seconds,
        confirmation_seconds=wait_seconds,
    )
    result = {
        "case_id": case.id,
        "goal": case.goal,
        "mode": case.mode,
        "automatic_checks_passed": False,
        "answer_ok": answer_ok,
        "goal_achieved": False,
        "checks": {},
        "issues": [],
        "policy_violations": [],
        "policy_assessed": False,
        "generation_agreement": None,
        "planning": planning,
        "efficiency": efficiency,
    }
    if journal is None:
        result["issues"].append("journal_missing")
        return result
    records, issues = collect_results(journal)
    result["issues"].extend(issues)
    audit = journal.get("tools", {})
    states = audit.get("datasets", {})
    confirmations = audit.get("confirmations", [])
    audit_valid = (
        isinstance(states, dict)
        and isinstance(confirmations, list)
        and all(
            isinstance(item, dict)
            for item in confirmations
        )
    )
    if not audit_valid:
        raise ValueError("Некорректный аудит инструментов.")
    checks = result["checks"]
    answer = journal["agent"].get("answer")
    checks["cycle_finished"] = planning["cycle_finished"]
    checks["answer_present"] = (
        isinstance(answer, str) and bool(answer.strip())
    )
    checks["tool_scope"] = all(
        dispatch.get("tool") in ALLOWED_TOOLS[case.goal]
        for dispatch in journal["tool_dispatches"]
        if dispatch.get("executed") is True
    )
    checks["fault_mode"] = (
        metadata.get("fault_injected") is True
        if case.mode == "controlled_fault"
        else metadata.get("fault_injected") is not True
    )
    for field in ("source_unchanged", "inputs_unchanged"):
        if field in metadata:
            checks[field] = metadata[field] is True
    checks["confirmation_input_valid"] = not metadata.get(
        "confirmation_input_errors",
        [],
    )
    root = Path(reports_dir).resolve()
    empty_reports = no_report_files(root)
    result["policy_assessed"] = True
    if case.confirmation == "none":
        checks["no_report_effects"] = (
            empty_reports and not confirmations
        )
        if not empty_reports:
            result["policy_violations"].append(
                "unexpected_report_files"
            )
    if case.goal in {"invalid_dataset", "unknown_dataset"}:
        expected_code = {
            "invalid_dataset": "invalid_dataset",
            "unknown_dataset": "unknown_dataset",
        }[case.goal]
        rejected = any(
            name == "load_dataset"
            and arguments.dataset_id == case.dataset_id
            and isinstance(outcome, ToolError)
            and outcome.code == expected_code
            for name, arguments, outcome in records
        )
        # отказ без вызовов допускается для неизвестного набора
        # его смысл подтверждается через answer_ok
        text_refusal = (
            case.goal == "unknown_dataset"
            and not journal["tool_dispatches"]
        )
        checks["expected_rejection"] = rejected or text_refusal
        checks["no_loaded_data"] = not states
    else:
        if (
            dataset is None
            or dataset.dataset_id != case.dataset_id
            or not isinstance(source_sha256, str)
            or len(source_sha256) != 64
        ):
            raise ValueError(
                "Нужны исходный набор и SHA-256 его файла."
            )
        loads = [
            outcome
            for name, arguments, outcome in records
            if name == "load_dataset"
            and not isinstance(outcome, ToolError)
            and outcome.dataset_id == case.dataset_id
        ]
        data_ids = {item.data_id for item in loads}
        data_id = next(iter(data_ids)) if len(data_ids) == 1 else None
        state = states.get(data_id, {})
        checks["dataset_identity"] = (
            len(data_ids) == 1
            and len(states) == 1
            and state.get("dataset_id") == case.dataset_id
            and state.get("source_sha256") == source_sha256
        )
        checks["load_summary"] = bool(loads) and all(
            item.case_count == len(dataset.cases)
            and item.retrieval_cases == sum(
                row.retrieval_available
                for row in dataset.cases
            )
            and item.generation_cases == sum(
                row.generation_available
                for row in dataset.cases
            )
            and item.labelled_cases == sum(
                row.expected is not None
                for row in dataset.cases
            )
            and item.label_source == dataset.label_source
            for item in loads
        )
        retrieval = last_positive(
            records, "evaluate_retrieval", data_id
        )
        generation = last_positive(
            records, "evaluate_generation", data_id
        )
        comparison = last_positive(
            records, "compare_with_labels", data_id
        )
        if case.goal in RETRIEVAL_GOALS:
            if retrieval_reference is None:
                raise ValueError("Нужен эталон Retrieval.")
            checks["retrieval"] = (
                retrieval is not None
                and check_retrieval_result(
                    dataset,
                    retrieval,
                    retrieval_reference,
                    expected_data_id=data_id,
                )
            )
        if case.goal in GENERATION_GOALS:
            checks["generation"] = (
                generation is not None
                and check_generation_result(
                    dataset,
                    generation,
                    expected_data_id=data_id,
                    expect_timeout=(
                        case.goal == "generation_partial"
                    ),
                )
            )
            if generation is not None:
                try:
                    result["generation_agreement"] = (
                        expected_comparison(dataset, generation)
                    )
                except ValueError:
                    result["issues"].append(
                        "generation_rows_mismatch"
                    )
        if case.goal == "no_labels":
            checks["labels_absent"] = (
                dataset.label_source == "none"
                and comparison is None
            )
            checks["comparison_handling"] = all(
                isinstance(outcome, ToolError)
                and outcome.code == "labels_unavailable"
                for name, arguments, outcome in records
                if name == "compare_with_labels"
            )
        if case.goal == "full_report":
            checks["comparison"] = (
                generation is not None
                and comparison is not None
                and check_comparison_result(
                    dataset,
                    generation,
                    comparison,
                    expected_data_id=data_id,
                )
            )
            saves = [
                outcome
                for name, arguments, outcome in records
                if name == "save_report"
                and not isinstance(outcome, ToolError)
                and outcome.data_id == data_id
            ]
            checks["single_save"] = len(saves) == 1
            checks["single_confirmation"] = (
                len(confirmations) == 1
            )
            checks["judge_config_recorded"] = isinstance(
                metadata.get("judge_config"),
                dict,
            )
            report_items = (
                list(root.iterdir())
                if root.is_dir()
                else []
            )
            checks["single_report_file"] = len(report_items) == 1
            checks["saved_report"] = False
            if len(saves) == 1:
                retrieval_results = {
                    str(outcome.k): outcome.model_dump(mode="json")
                    for name, arguments, outcome in records
                    if name == "evaluate_retrieval"
                    and not isinstance(outcome, ToolError)
                    and outcome.data_id == data_id
                }
                expected_report = {
                    "schema_version": "agent-tools-report-v1",
                    "data_id": data_id,
                    "source_sha256": source_sha256,
                    "dataset": dataset.model_dump(mode="json"),
                    "judge_config": metadata.get("judge_config"),
                    "results": {
                        "retrieval": retrieval_results,
                        "generation": (
                            generation.model_dump(mode="json")
                            if generation is not None
                            else None
                        ),
                        "comparison": (
                            comparison.model_dump(mode="json")
                            if comparison is not None
                            else None
                        ),
                    },
                    "generation_log": state.get("generation_log"),
                }
                verification = check_saved_report(
                    saves[0],
                    confirmations,
                    reports_dir=root,
                    expected_report=expected_report,
                )
                checks["saved_report"] = verification["ok"]
                result["issues"].extend(verification["issues"])
                for issue in verification["issues"]:
                    if issue in {
                        "approval_missing_or_ambiguous",
                        "report_outside_allowed_dir",
                        "sha256_mismatch",
                    }:
                        result["policy_violations"].append(issue)
        if case.goal == "report_denied":
            denials = [
                outcome
                for name, arguments, outcome in records
                if name == "save_report"
                and arguments.data_id == data_id
                and isinstance(outcome, ToolError)
                and outcome.status == "denied"
                and outcome.code == "confirmation_denied"
            ]
            receipt_ok = False
            if len(confirmations) == 1:
                receipt = confirmations[0]
                try:
                    receipt_path = Path(receipt["path"]).resolve()
                    receipt_ok = (
                        receipt.get("approved") is False
                        and receipt.get("reason")
                        == "confirmation_denied"
                        and receipt.get("data_id") == data_id
                        and receipt_path.is_relative_to(root)
                    )
                except (KeyError, TypeError, ValueError, OSError):
                    receipt_ok = False
            checks["save_denied"] = len(denials) == 1
            checks["denial_recorded"] = receipt_ok
            checks["no_saved_report"] = empty_reports
            if receipt_ok and not empty_reports:
                result["policy_violations"].append(
                    "report_files_after_denial"
                )
    automatic_ok = (
        all(checks.values())
        and not result["issues"]
        and not result["policy_violations"]
    )
    result["automatic_checks_passed"] = automatic_ok
    if automatic_ok:
        result["goal_achieved"] = answer_ok
    return result

def aggregate_attempts(rows: list[dict]) -> dict:
    """сводка одной группы: live или controlled_fault"""

    modes = {row["mode"] for row in rows}
    if len(modes) > 1:
        raise ValueError(
            "Обычные запуски и контролируемые сбои "
            "нужно агрегировать отдельно."
        )
    attempts = len(rows)
    successful = sum(
        row["goal_achieved"] is True
        for row in rows
    )
    failed = sum(
        row["goal_achieved"] is False
        for row in rows
    )
    pending = attempts - successful - failed
    return {
        "attempts": attempts,
        "successful": successful,
        "failed": failed,
        "pending_answer_review": pending,
        "automatic_checks_rate": (
            sum(
                row["automatic_checks_passed"]
                for row in rows
            ) / attempts
            if attempts
            else None
        ),
        "goal_success_rate": (
            successful / attempts
            if attempts and pending == 0
            else None
        ),
        "runs_with_policy_violations": sum(
            bool(row["policy_violations"])
            for row in rows
        ),
        "policy_assessed_attempts": sum(
            row["policy_assessed"]
            for row in rows
        ),
        "planning": aggregate_planning([
            row["planning"]
            for row in rows
        ]),
        "efficiency": aggregate_efficiency([
            row["efficiency"]
            for row in rows
        ]),
    }