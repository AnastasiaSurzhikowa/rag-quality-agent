"""проверки измерений на журналах и известных примерах"""
import json
from pathlib import Path
import pytest
from app.agent_evaluation_metrics import (
    aggregate_efficiency,
    extract_efficiency,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_ROOT / "artifacts" / "agent-tools" / "runs"

FULL_RUN = "2026-12-25T025020185107_0000_6cba1408"
PARTIAL_RUN = "2026-12-25T033600517368_0000_6424b7cd"

def read_run(run_id):
    return json.loads(
        (RUNS_DIR / run_id / "run.json").read_text(
            encoding="utf-8-sig"
        )
    )

def test_full_run_counts_agent_and_nested_judge_calls():
    result = extract_efficiency(read_run(FULL_RUN))
    assert result["journal_finalized"] is True
    assert result["agent_steps"] == 6
    assert result["judge_calls"] == 3
    assert result["llm_calls"] == 9
    assert result["tool_calls"] == 5
    assert result["executed_tool_calls"] == 5
    assert result["total_tokens"] == 12854
    assert result["known_total_tokens"] == 12854
    assert result["llm_calls_with_usage"] == 9

def test_failed_judge_call_is_counted_without_invented_usage():
    result = extract_efficiency(read_run(PARTIAL_RUN))
    assert result["agent_steps"] == 5
    assert result["judge_calls"] == 3
    assert result["llm_calls"] == 8
    assert result["llm_calls_with_usage"] == 7
    assert result["total_tokens"] is None
    assert result["known_total_tokens"] == 9902

def test_missing_journal_does_not_create_zero_measurements():
    result = extract_efficiency(
        None,
        wall_seconds=12.5,
    )
    assert result["journal_finalized"] is False
    assert result["wall_seconds"] == 12.5
    assert result["agent_steps"] is None
    assert result["tool_calls"] is None
    assert result["total_tokens"] is None
    assert result["money_cost"] is None

def test_unfinished_journal_is_not_used_as_final_measurement():
    journal = read_run(FULL_RUN)
    journal["agent"]["status"] = "running"
    journal["agent"]["finished_at_utc"] = None
    result = extract_efficiency(journal)
    assert result["journal_finalized"] is False
    assert result["agent_steps"] is None
    assert result["judge_calls"] is None
    assert result["total_tokens"] is None

def test_measured_confirmation_time_is_subtracted():
    result = extract_efficiency(
        read_run(FULL_RUN),
        wall_seconds=195.0,
        confirmation_seconds=10.0,
    )
    assert result["cycle_seconds"] == pytest.approx(
        190.672574
    )
    assert result["confirmation_seconds"] == 10.0
    assert result[
        "cycle_seconds_without_confirmation"
    ] == pytest.approx(180.672574)
    assert result["wall_seconds"] == 195.0

def test_legacy_journal_does_not_invent_confirmation_time():
    result = extract_efficiency(read_run(FULL_RUN))

    assert result["confirmation_seconds"] is None
    assert result[
        "cycle_seconds_without_confirmation"
    ] is None

def test_impossible_confirmation_duration_is_rejected():
    with pytest.raises(ValueError):
        extract_efficiency(
            read_run(FULL_RUN),
            confirmation_seconds=200.0,
        )

def test_rejected_dispatch_is_not_counted_as_executed():
    journal = {
        "schema_version": "agent-run-v1",
        "agent": {
            "finished_at_utc": "2026-12-25T00:00:02+00:00",
            "elapsed_seconds": 2.0,
            "model_calls": [
                {"total_tokens": 10},
            ],
        },
        "tool_dispatches": [
            {"executed": True},
            {"executed": False},
        ],
        "tools": {
            "datasets": {},
        },
    }
    result = extract_efficiency(journal)
    assert result["tool_calls"] == 2
    assert result["executed_tool_calls"] == 1
    assert result["agent_steps"] == 1
    assert result["judge_calls"] == 0

def test_aggregation_preserves_missing_measurements():
    rows = [
        extract_efficiency(read_run(FULL_RUN)),
        extract_efficiency(read_run(PARTIAL_RUN)),
        extract_efficiency(None, wall_seconds=2.0),
    ]
    summary = aggregate_efficiency(rows)
    assert summary["attempts"] == 3
    assert summary["finalized_journals"] == 2
    steps = summary["metrics"]["agent_steps"]
    assert steps["measured"] == 2
    assert steps["missing"] == 1
    assert steps["mean"] == pytest.approx(5.5)
    assert steps["min"] == 5
    assert steps["max"] == 6
    tokens = summary["metrics"]["total_tokens"]
    assert tokens["measured"] == 1
    assert tokens["missing"] == 2
    assert tokens["mean"] == 12854

def test_empty_group_has_no_invented_average():
    summary = aggregate_efficiency([])
    assert summary["attempts"] == 0
    assert summary["metrics"]["agent_steps"]["mean"] is None
    assert summary["metrics"]["total_tokens"]["mean"] is None

@pytest.mark.parametrize(
    "invalid_value",
    [-1, True, "1", float("nan"), float("inf")],
)
def test_invalid_measurements_are_rejected(invalid_value):
    with pytest.raises(ValueError):
        extract_efficiency(
            None,
            wall_seconds=invalid_value,
        )