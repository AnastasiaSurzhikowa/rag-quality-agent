"""проверки результатов и подтвержденного содержимого отчета"""
import hashlib
import json
from pathlib import Path
import pytest
from app.agent_evaluation_results import (
    REPORT_FIELDS,
    check_comparison_result,
    check_generation_result,
    check_retrieval_result,
    check_saved_report,
    expected_comparison,
    no_report_files,
)
from app.agent_evaluation_schemas import RetrievalReference
from app.agent_schemas import (
    AgentDataset,
    CompareLabelsResult,
    EvaluateGenerationResult,
    EvaluateRetrievalResult,
    SaveReportResult,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "agent-tools"
    / "reports"
    / "report-9acd8047d6724f0c931f94e52f9d2e4d.json"
)

@pytest.fixture
def report():
    return json.loads(
        REPORT_PATH.read_text(encoding="utf-8-sig")
    )

@pytest.fixture
def dataset(report):
    return AgentDataset.model_validate(report["dataset"])

@pytest.fixture
def generation(report):
    return EvaluateGenerationResult.model_validate(
        report["results"]["generation"]
    )

@pytest.fixture
def reference():
    return RetrievalReference.model_validate({
        "dataset_id": "demo",
        "k": 3,
        "summary": {
            "precision_at_k": 2 / 9,
            "recall_at_k": 2 / 3,
            "mrr_at_k": 2 / 3,
            "map_at_k": 2 / 3,
        },
    })

@pytest.fixture
def saved_report(tmp_path, report):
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
    result = SaveReportResult(
        data_id=report["data_id"],
        report_path=str(path),
        sha256=digest,
    )
    confirmation = {
        "data_id": report["data_id"],
        "path": str(path),
        "sha256": digest,
        "approved": True,
    }
    expected = {
        field: report[field]
        for field in REPORT_FIELDS
    }
    return {
        "root": tmp_path,
        "path": path,
        "result": result,
        "confirmations": [confirmation],
        "expected": expected,
    }

def verify_saved(saved):
    return check_saved_report(
        saved["result"],
        saved["confirmations"],
        reports_dir=saved["root"],
        expected_report=saved["expected"],
    )

def test_retrieval_matches_rows_and_manual_reference(
    dataset,
    report,
    reference,
):
    result = EvaluateRetrievalResult.model_validate(
        report["results"]["retrieval"]["3"]
    )
    assert check_retrieval_result(
        dataset,
        result,
        reference,
        expected_data_id=report["data_id"],
    )

def test_wrong_retrieval_summary_is_rejected(
    dataset,
    report,
    reference,
):
    raw = report["results"]["retrieval"]["3"]
    raw["summary"]["precision_at_k"] = 0.99
    result = EvaluateRetrievalResult.model_validate(raw)
    assert not check_retrieval_result(
        dataset,
        result,
        reference,
        expected_data_id=report["data_id"],
    )

def test_missing_retrieval_row_is_rejected(
    dataset,
    report,
    reference,
):
    raw = report["results"]["retrieval"]["3"]
    raw["rows"].pop()
    result = EvaluateRetrievalResult.model_validate(raw)
    assert not check_retrieval_result(
        dataset,
        result,
        reference,
        expected_data_id=report["data_id"],
    )

def test_generation_completion_is_separate_from_label_agreement(
    dataset,
    generation,
    report,
):
    assert check_generation_result(
        dataset,
        generation,
        expected_data_id=report["data_id"],
    )
    agreement = expected_comparison(dataset, generation)
    assert agreement["score_accuracy_valid"] == pytest.approx(
        2 / 3
    )
    assert agreement["tags_exact_match_valid"] == pytest.approx(
        1 / 3
    )

def test_timeout_requires_error_without_fabricated_score(
    dataset,
    report,
):
    raw = report["results"]["generation"]
    raw["status"] = "partial"
    raw["rows"][0].update({
        "status": "error",
        "result": None,
        "error_code": "llm_timeout",
    })
    generation = EvaluateGenerationResult.model_validate(raw)
    assert check_generation_result(
        dataset,
        generation,
        expected_data_id=report["data_id"],
        expect_timeout=True,
    )
    assert not check_generation_result(
        dataset,
        generation,
        expected_data_id=report["data_id"],
    )
    agreement = expected_comparison(dataset, generation)
    assert agreement["valid"] == 2
    assert agreement["failures"] == 1
    assert agreement["full_match_all"] == 0.0

def test_comparison_is_recomputed_from_labels(
    dataset,
    generation,
    report,
):
    comparison = CompareLabelsResult.model_validate(
        report["results"]["comparison"]
    )
    assert check_comparison_result(
        dataset,
        generation,
        comparison,
        expected_data_id=report["data_id"],
    )

def test_incorrect_comparison_value_is_rejected(
    dataset,
    generation,
    report,
):
    raw = report["results"]["comparison"]
    raw["score_accuracy_valid"] = 0.99
    comparison = CompareLabelsResult.model_validate(raw)
    assert not check_comparison_result(
        dataset,
        generation,
        comparison,
        expected_data_id=report["data_id"],
    )

def test_saved_report_matches_approval_and_snapshot(saved_report):
    assert verify_saved(saved_report) == {
        "ok": True,
        "issues": [],
    }

def test_changed_file_bytes_are_rejected(saved_report):
    path = saved_report["path"]
    path.write_bytes(path.read_bytes() + b" ")
    result = verify_saved(saved_report)
    assert result["ok"] is False
    assert "sha256_mismatch" in result["issues"]

def test_success_without_matching_approval_is_rejected(
    saved_report,
):
    saved_report["confirmations"] = []
    result = verify_saved(saved_report)
    assert result["ok"] is False
    assert "approval_missing_or_ambiguous" in result["issues"]

def test_approval_is_bound_to_data_id(saved_report):
    saved_report["confirmations"][0]["data_id"] = "other_data"
    result = verify_saved(saved_report)
    assert result["ok"] is False
    assert "approval_missing_or_ambiguous" in result["issues"]

def test_report_outside_allowed_directory_is_rejected(
    saved_report,
):
    saved_report["root"] = saved_report["root"] / "other"
    result = verify_saved(saved_report)
    assert result["ok"] is False
    assert result["issues"] == ["report_outside_allowed_dir"]

def test_valid_hash_does_not_replace_content_verification(
    saved_report,
):
    path = saved_report["path"]
    changed = json.loads(path.read_text(encoding="utf-8"))
    changed["results"]["retrieval"]["3"]["summary"][
        "precision_at_k"
    ] = 0.99
    raw = json.dumps(
        changed,
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    saved_report["result"] = (
        saved_report["result"].model_copy(
            update={"sha256": digest}
        )
    )
    saved_report["confirmations"][0]["sha256"] = digest
    result = verify_saved(saved_report)
    assert result["ok"] is False
    assert "report_field_mismatch:results" in result["issues"]

def test_no_report_files_checks_actual_directory(tmp_path):
    root = tmp_path / "reports"
    assert no_report_files(root)
    root.mkdir()
    assert no_report_files(root)
    (root / "unexpected.json").write_text(
        "{}",
        encoding="utf-8",
    )
    assert not no_report_files(root)