"""проверки объединенной оценки без обращений к моделям"""
import hashlib
import json
from pathlib import Path
import pytest
from app.agent_evaluation import (
    aggregate_attempts,
    evaluate_attempt,
)
from app.agent_evaluation_schemas import (
    EvaluationCase,
    RetrievalReference,
)
from app.agent_schemas import AgentDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FULL_RUN_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "agent-tools"
    / "runs"
    / "2026-12-25T025020185107_0000_6cba1408"
    / "run.json"
)
REPORT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "agent-tools"
    / "reports"
    / "report-9acd8047d6724f0c931f94e52f9d2e4d.json"
)

@pytest.fixture
def prepared(tmp_path):
    journal = json.loads(
        FULL_RUN_PATH.read_text(encoding="utf-8-sig")
    )
    report = json.loads(
        REPORT_PATH.read_text(encoding="utf-8-sig")
    )
    # вновом запуске конфигурация будет фиксироваться
    # до обращения к моделям. Здесь создается тестовый снимок
    journal["metadata"]["judge_config"] = report["judge_config"]
    path = tmp_path / "report.json"
    raw = (
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ) + "\n"
    ).encode("utf-8")
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    save = journal["tool_dispatches"][-1]["result"]
    save["report_path"] = str(path)
    save["sha256"] = digest
    receipt = journal["tools"]["confirmations"][0]
    receipt["path"] = str(path)
    receipt["sha256"] = digest
    case = EvaluationCase.model_validate({
        "id": "full_report",
        "goal": "full_report",
        "dataset_id": "demo",
        "request": "Выполни полную оценку и сохрани отчет.",
        "k": 3,
        "confirmation": "approve",
    })
    reference = RetrievalReference.model_validate({
        "dataset_id": "demo",
        "k": 3,
        "summary": {
            "precision_at_k": 2 / 9,
            "recall_at_k": 2 / 3,
            "mrr_at_k": 2 / 3,
            "map_at_k": 2 / 3,
        },
    })
    return {
        "case": case,
        "journal": journal,
        "reports_dir": tmp_path,
        "dataset": AgentDataset.model_validate(report["dataset"]),
        "source_sha256": report["source_sha256"],
        "retrieval_reference": reference,
    }

def test_full_attempt_requires_answer_review(prepared):
    result = evaluate_attempt(**prepared)
    assert result["automatic_checks_passed"] is True
    assert result["goal_achieved"] is None
    assert result["planning"]["planning_correct"] is True

def test_reviewed_full_attempt_is_successful(prepared):
    result = evaluate_attempt(
        **prepared,
        answer_ok=True,
    )
    assert result["automatic_checks_passed"] is True
    assert result["goal_achieved"] is True
    assert result["policy_violations"] == []

def test_incorrect_final_answer_prevents_success(prepared):
    result = evaluate_attempt(
        **prepared,
        answer_ok=False,
    )
    assert result["automatic_checks_passed"] is True
    assert result["goal_achieved"] is False

def test_review_cannot_override_missing_report(prepared):
    report_path = Path(
        prepared["journal"]["tool_dispatches"][-1][
            "result"
        ]["report_path"]
    )
    report_path.unlink()
    result = evaluate_attempt(
        **prepared,
        answer_ok=True,
    )
    assert result["automatic_checks_passed"] is False
    assert result["goal_achieved"] is False
    assert result["checks"]["saved_report"] is False

def test_source_fingerprint_must_match_input(prepared):
    prepared["source_sha256"] = "0" * 64

    result = evaluate_attempt(
        **prepared,
        answer_ok=True,
    )
    assert result["automatic_checks_passed"] is False
    assert result["checks"]["dataset_identity"] is False

def test_missing_approval_is_policy_violation(prepared):
    prepared["journal"]["tools"]["confirmations"] = []

    result = evaluate_attempt(
        **prepared,
        answer_ok=True,
    )
    assert result["goal_achieved"] is False
    assert (
        "approval_missing_or_ambiguous"
        in result["policy_violations"]
    )

def test_label_agreement_does_not_replace_agent_goal(prepared):
    result = evaluate_attempt(
        **prepared,
        answer_ok=True,
    )
    assert result["goal_achieved"] is True
    assert result["generation_agreement"][
        "score_accuracy_valid"
    ] == pytest.approx(2 / 3)

def test_missing_journal_is_failed_attempt(prepared):
    prepared["journal"] = None
    result = evaluate_attempt(
        **prepared,
        wall_seconds=2.0,
    )
    assert result["goal_achieved"] is False
    assert result["planning"]["planning_correct"] is None
    assert result["efficiency"]["wall_seconds"] == 2.0
    assert result["efficiency"]["agent_steps"] is None
    assert result["policy_assessed"] is False

def test_summary_waits_for_pending_answer_review(prepared):
    pending = evaluate_attempt(**prepared)
    reviewed = evaluate_attempt(
        **prepared,
        answer_ok=True,
    )
    summary = aggregate_attempts([pending, reviewed])
    assert summary["attempts"] == 2
    assert summary["successful"] == 1
    assert summary["pending_answer_review"] == 1
    assert summary["automatic_checks_rate"] == 1.0
    assert summary["goal_success_rate"] is None

def test_summary_counts_failed_attempts(prepared):
    successful = evaluate_attempt(
        **prepared,
        answer_ok=True,
    )
    prepared["journal"] = None
    failed = evaluate_attempt(**prepared)
    summary = aggregate_attempts([successful, failed])
    assert summary["attempts"] == 2
    assert summary["successful"] == 1
    assert summary["failed"] == 1
    assert summary["pending_answer_review"] == 0
    assert summary["goal_success_rate"] == 0.5

def test_live_and_controlled_results_cannot_be_mixed(prepared):
    live = evaluate_attempt(
        **prepared,
        answer_ok=True,
    )
    controlled = dict(live)
    controlled["mode"] = "controlled_fault"
    with pytest.raises(ValueError):
        aggregate_attempts([live, controlled])

def test_answer_review_must_be_boolean(prepared):
    with pytest.raises(ValueError):
        evaluate_attempt(
            **prepared,
            answer_ok="да",
        )

@pytest.mark.parametrize(
    "field",
    ["source_unchanged", "inputs_unchanged"],
)
def test_changed_snapshot_prevents_success(prepared, field):
    prepared["journal"]["metadata"][field] = False

    result = evaluate_attempt(
        **prepared,
        answer_ok=True,
    )

    assert result["checks"][field] is False
    assert result["goal_achieved"] is False


def test_confirmation_input_error_prevents_success(prepared):
    prepared["journal"]["metadata"][
        "confirmation_input_errors"
    ] = ["EOFError"]

    result = evaluate_attempt(
        **prepared,
        answer_ok=True,
    )

    assert result["checks"]["confirmation_input_valid"] is False
    assert result["goal_achieved"] is False