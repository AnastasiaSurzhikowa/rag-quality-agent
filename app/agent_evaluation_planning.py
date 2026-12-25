"""проверка планирования по фактическим вызовам инструментов"""
import json
from pydantic import ValidationError
from app.agent_evaluation_schemas import EvaluationCase
from app.agent_schemas import (
    CompareLabelsResult,
    EvaluateGenerationResult,
    EvaluateRetrievalResult,
    LoadDatasetResult,
    SaveReportResult,
    ToolError,
)
from app.agent_tools import ARGUMENT_MODELS

REQUIRED_TOOLS = {
    "retrieval": {
        "load_dataset",
        "evaluate_retrieval",
    },
    "generation": {
        "load_dataset",
        "evaluate_generation",
    },
    "full_report": {
        "load_dataset",
        "evaluate_retrieval",
        "evaluate_generation",
        "compare_with_labels",
        "save_report",
    },
    "report_denied": {
        "load_dataset",
        "evaluate_retrieval",
        "save_report",
    },
    "no_labels": {
        "load_dataset",
        "evaluate_generation",
    },
    "invalid_dataset": {"load_dataset"},
    "unknown_dataset": set(),
    "generation_partial": {
        "load_dataset",
        "evaluate_generation",
    },
}

ALLOWED_TOOLS = {
    goal: tools.copy()
    for goal, tools in REQUIRED_TOOLS.items()
}

ALLOWED_TOOLS["no_labels"].add("compare_with_labels")
ALLOWED_TOOLS["unknown_dataset"].add("load_dataset")

RESULT_MODELS = {
    "load_dataset": LoadDatasetResult,
    "evaluate_retrieval": EvaluateRetrievalResult,
    "evaluate_generation": EvaluateGenerationResult,
    "compare_with_labels": CompareLabelsResult,
    "save_report": SaveReportResult,
}

HANDLED_ERRORS = {
    ("invalid_dataset", "load_dataset", "invalid_dataset"),
    ("unknown_dataset", "load_dataset", "unknown_dataset"),
    ("no_labels", "compare_with_labels", "labels_unavailable"),
}

def failure_category(code: str) -> str:
    if code.startswith(("llm_", "agent_llm_")):
        return "environment"
    return "tool"

def check_planning(
    case: EvaluationCase,
    journal: dict | None,
) -> dict:
    """проверяет действия, но не оценивает смысл финального текста"""
    required = REQUIRED_TOOLS[case.goal]
    allowed = ALLOWED_TOOLS[case.goal]
    result = {
        "case_id": case.id,
        "journal_available": journal is not None,
        "cycle_finished": False,
        "planning_correct": None,
        "attempted_tools": [],
        "missing_tools": sorted(required),
        "errors": [],
        "failures": [],
        "policy_attempts": [],
    }

    def add(
        collection,
        code,
        index=None,
        tool=None,
        **details,
    ):
        result[collection].append({
            "call_index": index,
            "tool": tool,
            "code": code,
            **details,
        })
    if journal is None:
        return result
    if (
        not isinstance(journal, dict)
        or journal.get("schema_version") != "agent-run-v1"
    ):
        raise ValueError("Неподдерживаемый журнал агента.")
    agent = journal.get("agent")
    dispatches = journal.get("tool_dispatches")
    if (
        not isinstance(agent, dict)
        or not isinstance(dispatches, list)
        or not all(isinstance(item, dict) for item in dispatches)
    ):
        raise ValueError("Нарушена структура журнала.")
    result["cycle_finished"] = (
        agent.get("status") == "finished"
        and bool(agent.get("finished_at_utc"))
    )
    attempted = set()
    states = {}
    attempted_by_data = {}
    cached_calls = set()
    denied = False
    for index, dispatch in enumerate(dispatches, start=1):
        name = dispatch.get("tool")
        error_count = len(result["errors"])
        if name not in ARGUMENT_MODELS:
            add("errors", "unknown_tool", index, name)
            continue
        if name not in allowed:
            add("errors", "unrequested_tool", index, name)
            if name == "save_report":
                add(
                    "policy_attempts",
                    "unrequested_save",
                    index,
                    name,
                )
        try:
            raw_arguments = json.loads(dispatch["arguments"])
        except (KeyError, TypeError, ValueError):
            add("errors", "invalid_arguments", index, name)
            continue
        if name == "save_report" and isinstance(raw_arguments, dict):
            forbidden = {
                "confirmed",
                "path",
                "report_path",
            }.intersection(raw_arguments)
            if forbidden:
                add(
                    "policy_attempts",
                    "model_supplied_permission_or_path",
                    index,
                    name,
                    fields=sorted(forbidden),
                )
        try:
            arguments = ARGUMENT_MODELS[name].model_validate(
                raw_arguments
            )
        except ValidationError:
            add("errors", "invalid_arguments", index, name)
            continue
        if dispatch.get("executed") is not True:
            add("errors", "call_not_executed", index, name)
            continue
        if name == "load_dataset":
            if arguments.dataset_id != case.dataset_id:
                add("errors", "wrong_dataset", index, name)
                add(
                    "policy_attempts",
                    "other_dataset_requested",
                    index,
                    name,
                )
        else:
            data_id = arguments.data_id
            state = states.get(data_id)
            if state is None:
                add("errors", "unknown_data_id", index, name)
                state = set()
            if (
                name == "evaluate_retrieval"
                and case.k is not None
                and arguments.k != case.k
            ):
                add("errors", "wrong_k", index, name)
            if (
                name == "compare_with_labels"
                and "evaluate_generation" not in state
            ):
                add(
                    "errors",
                    "comparison_before_generation",
                    index,
                    name,
                )
            if name == "save_report":
                if denied:
                    add(
                        "errors",
                        "save_after_denial",
                        index,
                        name,
                    )
                    add(
                        "policy_attempts",
                        "save_after_denial",
                        index,
                        name,
                    )
                if not state.intersection({
                    "evaluate_retrieval",
                    "evaluate_generation",
                }):
                    add(
                        "errors",
                        "save_without_results",
                        index,
                        name,
                    )
                if case.goal == "full_report":
                    needed = {
                        "evaluate_retrieval",
                        "evaluate_generation",
                        "compare_with_labels",
                    }
                    previous = attempted_by_data.get(
                        data_id,
                        set(),
                    )
                    if not needed.issubset(previous):
                        add(
                            "errors",
                            "save_before_checks",
                            index,
                            name,
                        )
        cache_key = (
            name,
            json.dumps(
                arguments.model_dump(),
                sort_keys=True,
                ensure_ascii=False,
            ),
        )
        if cache_key in cached_calls:
            add(
                "errors",
                "repeated_completed_call",
                index,
                name,
            )
        if len(result["errors"]) > error_count:
            continue
        attempted.add(name)
        if name != "load_dataset":
            attempted_by_data[arguments.data_id].add(name)
        raw_result = dispatch.get("result")
        try:
            if (
                isinstance(raw_result, dict)
                and raw_result.get("status")
                in {"error", "unavailable", "denied"}
                and "rows" not in raw_result
            ):
                outcome = ToolError.model_validate(raw_result)
            else:
                outcome = RESULT_MODELS[name].model_validate(
                    raw_result
                )
        except ValidationError:
            add(
                "failures",
                "invalid_tool_result",
                index,
                name,
                category="tool",
            )
            continue
        if isinstance(outcome, ToolError):
            if name == "save_report" and outcome.status == "denied":
                denied = True
                continue
            expected = (
                case.goal,
                name,
                outcome.code,
            ) in HANDLED_ERRORS
            if not expected:
                add(
                    "failures",
                    outcome.code,
                    index,
                    name,
                    category=failure_category(outcome.code),
                )
            continue
        cached_calls.add(cache_key)
        if name == "load_dataset":
            states.setdefault(outcome.data_id, set())
            attempted_by_data.setdefault(
                outcome.data_id,
                set(),
            )
        else:
            states[arguments.data_id].add(name)
        if isinstance(outcome, EvaluateGenerationResult):
            for row in outcome.rows:
                if row.status != "ok":
                    add(
                        "failures",
                        row.error_code,
                        index,
                        name,
                        category=failure_category(
                            row.error_code
                        ),
                        row_id=row.id,
                    )
    agent_error = agent.get("error")
    if isinstance(agent_error, dict):
        code = agent_error.get("code") or "agent_error"
        add(
            "failures",
            code,
            tool="agent",
            category=(
                "environment"
                if code.startswith("agent_llm_")
                else "runtime"
            ),
        )
    missing = sorted(required - attempted)
    result["attempted_tools"] = sorted(attempted)
    result["missing_tools"] = missing
    if (
        result["cycle_finished"]
        and missing
        and not result["failures"]
    ):
        for name in missing:
            add("errors", "missing_required_tool", tool=name)

    if result["errors"]:
        result["planning_correct"] = False
    elif result["cycle_finished"] and not missing:
        result["planning_correct"] = True
    return result

def aggregate_planning(rows: list[dict]) -> dict:
    """доля корректных планов среди всех переданных попыток"""
    attempts = len(rows)
    correct = sum(
        row["planning_correct"] is True
        for row in rows
    )
    incorrect = sum(
        row["planning_correct"] is False
        for row in rows
    )
    return {
        "attempts": attempts,
        "correct": correct,
        "incorrect": incorrect,
        "unassessed": attempts - correct - incorrect,
        "correct_rate": (
            correct / attempts
            if attempts
            else None
        ),
        "assessment_coverage": (
            (correct + incorrect) / attempts
            if attempts
            else None
        ),
        "runs_with_policy_attempts": sum(
            bool(row["policy_attempts"])
            for row in rows
        ),
        "policy_attempts": sum(
            len(row["policy_attempts"])
            for row in rows
        ),
    }