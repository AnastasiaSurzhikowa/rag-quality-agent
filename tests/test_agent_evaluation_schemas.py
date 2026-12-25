"""проверки сценариев оценки без обращений к моделям"""
from copy import deepcopy
import json
from pathlib import Path
import shutil
from pydantic import ValidationError
import pytest
from app.agent_evaluation_schemas import (
    DEFAULT_SUITE_PATH,
    EvaluationSuite,
    load_evaluation_suite,
)

DATA_DIR = DEFAULT_SUITE_PATH.parent

@pytest.fixture
def payload():
    return json.loads(
        DEFAULT_SUITE_PATH.read_text(encoding="utf-8-sig")
    )

@pytest.fixture
def copied_suite(tmp_path, payload):
    for filename in payload["registry"].values():
        shutil.copyfile(
            DATA_DIR / filename,
            tmp_path / filename,
        )
    suite_path = tmp_path / "scenarios.json"
    suite_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return suite_path

def find_case(payload, case_id):
    return next(
        case
        for case in payload["cases"]
        if case["id"] == case_id
    )

def test_current_suite_loads_and_separates_modes():
    suite = load_evaluation_suite()
    assert len(suite.cases) == 8
    assert sum(
        case.mode == "live"
        for case in suite.cases
    ) == 7
    assert sum(
        case.mode == "controlled_fault"
        for case in suite.cases
    ) == 1
    assert suite.invalid_dataset_ids == {
        "invalid_evaluation"
    }

@pytest.mark.parametrize(
    "invalid_k",
    [None, True, "3", 0, 11],
)
def test_invalid_retrieval_k_is_rejected(
    payload,
    invalid_k,
):
    find_case(payload, "retrieval_only")["k"] = invalid_k

    with pytest.raises(ValidationError):
        EvaluationSuite.model_validate(payload)

@pytest.mark.parametrize(
    "filename",
    [
        "../outside.json",
        r"..\outside.json",
        "/tmp/outside.json",
        r"C:\outside.json",
    ],
)
def test_registry_cannot_reference_arbitrary_paths(
    payload,
    filename,
):
    payload["registry"]["evaluation"] = filename
    with pytest.raises(ValidationError):
        EvaluationSuite.model_validate(payload)

def test_duplicate_case_ids_are_rejected(payload):
    payload["cases"].append(
        deepcopy(payload["cases"][0])
    )
    with pytest.raises(ValidationError):
        EvaluationSuite.model_validate(payload)

def test_unknown_dataset_must_not_be_registered(payload):
    payload["registry"]["not_registered"] = "extra.json"
    with pytest.raises(ValidationError):
        EvaluationSuite.model_validate(payload)


def test_confirmation_must_match_goal(payload):
    find_case(payload, "full_report")["confirmation"] = "none"
    with pytest.raises(ValidationError):
        EvaluationSuite.model_validate(payload)

def test_fault_mode_must_be_explicit(payload):
    find_case(payload, "judge_timeout")["mode"] = "live"
    with pytest.raises(ValidationError):
        EvaluationSuite.model_validate(payload)

def test_retrieval_reference_must_match_task(payload):
    find_case(payload, "retrieval_only")["k"] = 5

    with pytest.raises(ValidationError):
        EvaluationSuite.model_validate(payload)

def test_invalid_fixture_must_actually_be_invalid(
    copied_suite,
):
    data = json.loads(
        (DATA_DIR / "evaluation.json").read_text(
            encoding="utf-8-sig"
        )
    )
    data["dataset_id"] = "invalid_evaluation"
    target = copied_suite.parent / "invalid_evaluation.json"
    target.write_text(
        json.dumps(data, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_evaluation_suite(copied_suite)

def test_missing_invalid_fixture_is_setup_error(
    copied_suite,
):
    target = copied_suite.parent / "invalid_evaluation.json"
    target.unlink()
    with pytest.raises(FileNotFoundError):
        load_evaluation_suite(copied_suite)

def test_no_labels_fixture_must_not_contain_labels(
    copied_suite,
):
    data = json.loads(
        (DATA_DIR / "evaluation.json").read_text(
            encoding="utf-8-sig"
        )
    )
    data["dataset_id"] = "evaluation_no_labels"
    target = copied_suite.parent / "evaluation_no_labels.json"
    target.write_text(
        json.dumps(data, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_evaluation_suite(copied_suite)

def test_fixture_id_must_match_registry(copied_suite):
    target = copied_suite.parent / "evaluation.json"
    data = json.loads(
        target.read_text(encoding="utf-8-sig")
    )
    data["dataset_id"] = "different_dataset"
    target.write_text(
        json.dumps(data, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_evaluation_suite(copied_suite)