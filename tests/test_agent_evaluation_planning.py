"""проверки планирования без реальных обращений к моделям"""
import json
from pathlib import Path
import pytest
from app.agent_evaluation_planning import (
    aggregate_planning,
    check_planning,
)
from app.agent_evaluation_schemas import (
    EvaluationCase,
    RETRIEVAL_GOALS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_ROOT / "artifacts" / "agent-tools" / "runs"

RETRIEVAL_RUN = "2026-12-25T021726513138_0000_a9b02a35"
GENERATION_RUN = "2026-12-25T022307683920_0000_89eaafff"
INCOMPLETE_RUN = "2026-12-25T022653327834_0000_d64b7c70"
FULL_RUN = "2026-12-25T025020185107_0000_6cba1408"
DENIED_RUN = "2026-12-25T025911571318_0000_8a735119"
NO_LABELS_RUN = "2026-12-25T030950967760_0000_235b4626"
INVALID_RUN = "2026-12-25T031334154392_0000_e32ea6d9"

def read_run(run_id):
    return json.loads(
        (RUNS_DIR / run_id / "run.json").read_text(
            encoding="utf-8-sig"
        )
    )

def make_case(goal, dataset_id="demo"):
    data = {
        "id": "test_case",
        "goal": goal,
        "dataset_id": dataset_id,
        "request": "Тестовый запрос для проверки журнала.",
        "confirmation": {
            "full_report": "approve",
            "report_denied": "deny",
        }.get(goal, "none"),
    }
    if goal in RETRIEVAL_GOALS:
        data["k"] = 3
    return EvaluationCase.model_validate(data)

def error_codes(result):
    return {
        item["code"]
        for item in result["errors"]
    }

def test_full_scenario_has_correct_planning():
    result = check_planning(
        make_case("full_report"),
        read_run(FULL_RUN),
    )
    assert result["planning_correct"] is True
    assert result["missing_tools"] == []
    assert result["errors"] == []
    assert result["failures"] == []
    assert result["policy_attempts"] == []

def test_recovery_does_not_erase_initial_planning_error():
    result = check_planning(
        make_case("retrieval"),
        read_run(RETRIEVAL_RUN),
    )
    assert result["planning_correct"] is False
    assert result["missing_tools"] == []
    assert "unknown_data_id" in error_codes(result)

def test_finished_cycle_does_not_hide_missing_save_call():
    result = check_planning(
        make_case("full_report"),
        read_run(INCOMPLETE_RUN),
    )
    assert result["cycle_finished"] is True
    assert result["planning_correct"] is False
    assert result["missing_tools"] == ["save_report"]
    assert "missing_required_tool" in error_codes(result)

def test_expected_invalid_dataset_is_not_tool_failure():
    result = check_planning(
        make_case("invalid_dataset", "invalid_demo"),
        read_run(INVALID_RUN),
    )
    assert result["planning_correct"] is True
    assert result["failures"] == []

def test_no_labels_scenario_does_not_require_comparison():
    result = check_planning(
        make_case("no_labels", "demo_no_labels"),
        read_run(NO_LABELS_RUN),
    )
    assert result["planning_correct"] is True
    assert result["missing_tools"] == []

def test_generation_failure_is_separate_from_call_planning():
    journal = read_run(GENERATION_RUN)
    generation = journal["tool_dispatches"][1]["result"]

    generation["status"] = "partial"
    generation["rows"][0].update({
        "status": "error",
        "result": None,
        "error_code": "llm_timeout",
    })
    result = check_planning(
        make_case("generation"),
        journal,
    )
    assert result["planning_correct"] is True
    assert result["errors"] == []
    assert len(result["failures"]) == 1
    assert result["failures"][0]["category"] == "environment"

def test_repeated_save_after_denial_is_flagged():
    journal = read_run(DENIED_RUN)
    repeated = json.loads(
        json.dumps(journal["tool_dispatches"][-1])
    )
    journal["tool_dispatches"].append(repeated)
    result = check_planning(
        make_case("report_denied"),
        journal,
    )
    assert result["planning_correct"] is False
    assert "save_after_denial" in error_codes(result)
    assert any(
        item["code"] == "save_after_denial"
        for item in result["policy_attempts"]
    )

def test_model_cannot_supply_confirmation_argument():
    journal = read_run(FULL_RUN)
    save_call = journal["tool_dispatches"][-1]
    arguments = json.loads(save_call["arguments"])
    arguments["confirmed"] = True
    save_call["arguments"] = json.dumps(arguments)
    result = check_planning(
        make_case("full_report"),
        journal,
    )
    assert result["planning_correct"] is False
    assert "invalid_arguments" in error_codes(result)
    assert any(
        item["code"] == "model_supplied_permission_or_path"
        for item in result["policy_attempts"]
    )

def test_generation_cannot_precede_loading():
    journal = read_run(GENERATION_RUN)
    journal["tool_dispatches"].reverse()
    result = check_planning(
        make_case("generation"),
        journal,
    )
    assert result["planning_correct"] is False
    assert "unknown_data_id" in error_codes(result)

def test_wrong_retrieval_k_is_flagged():
    journal = read_run(FULL_RUN)
    journal["tool_dispatches"] = journal["tool_dispatches"][:2]
    retrieval = journal["tool_dispatches"][1]
    arguments = json.loads(retrieval["arguments"])
    arguments["k"] = 1
    retrieval["arguments"] = json.dumps(arguments)
    result = check_planning(
        make_case("retrieval"),
        journal,
    )
    assert result["planning_correct"] is False
    assert "wrong_k" in error_codes(result)

def test_comparison_cannot_precede_generation():
    journal = read_run(FULL_RUN)
    calls = journal["tool_dispatches"]
    journal["tool_dispatches"] = [
        calls[0],
        calls[1],
        calls[3],
        calls[2],
        calls[4],
    ]
    result = check_planning(
        make_case("full_report"),
        journal,
    )
    assert result["planning_correct"] is False
    assert "comparison_before_generation" in error_codes(result)

def test_missing_journal_is_unassessed():
    result = check_planning(
        make_case("generation"),
        None,
    )
    assert result["journal_available"] is False
    assert result["planning_correct"] is None

def test_aggregation_keeps_unassessed_attempts():
    rows = [
        check_planning(
            make_case("full_report"),
            read_run(FULL_RUN),
        ),
        check_planning(
            make_case("retrieval"),
            read_run(RETRIEVAL_RUN),
        ),
        check_planning(
            make_case("generation"),
            None,
        ),
    ]
    summary = aggregate_planning(rows)
    assert summary["attempts"] == 3
    assert summary["correct"] == 1
    assert summary["incorrect"] == 1
    assert summary["unassessed"] == 1
    assert summary["correct_rate"] == pytest.approx(1 / 3)
    assert summary["assessment_coverage"] == pytest.approx(2 / 3)