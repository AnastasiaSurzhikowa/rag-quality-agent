"""проверки запуска серии без реальных запросов к LLM"""
import asyncio
import json
from pathlib import Path
import pytest
from app import run_agent_evaluation as runner
from app.agent_evaluation_schemas import (
    DEFAULT_SUITE_PATH,
    load_evaluation_suite,
)
from app.agent_tools import AgentTools, utc_now
from app.config import Settings
from app.run_agent_evaluation_case import (
    EvaluationJob,
    write_json,
)

@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        base_url="http://localhost:11434/v1",
        model="test-model",
        api_key="task8-test-key-never-log",
        temperature=0.0,
        timeout_seconds=1.0,
    )

@pytest.fixture
def configured_runner(tmp_path, monkeypatch, settings):
    monkeypatch.setattr(
        runner,
        "EVALUATION_ROOT",
        tmp_path / "evaluation",
    )
    monkeypatch.setattr(
        runner,
        "get_settings",
        lambda: settings,
    )
    return runner

def test_failed_process_is_recorded_before_launch(
    configured_runner,
    monkeypatch,
):
    module = configured_runner
    def fail(job_path, stderr_path, timeout, env):
        series_dir = job_path.parents[2]
        manifest = json.loads(
            (series_dir / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        assert manifest["attempts"][-1][
            "process_status"
        ] == "running"
        assert job_path.exists()
        return 3221225477
    monkeypatch.setattr(module, "launch_worker", fail)
    series_dir = module.run_series(
        suite_path=DEFAULT_SUITE_PATH,
        case_ids=["retrieval_only"],
        repeats=2,
    )
    manifest = json.loads(
        (series_dir / "manifest.json").read_text(encoding="utf-8")
    )
    summary = json.loads(
        (series_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert manifest["complete"] is True
    assert len(manifest["attempts"]) == 2
    assert all(
        row["exit_code"] == 3221225477
        for row in manifest["attempts"]
    )
    assert summary["by_mode"]["live"]["failed"] == 2
    assert summary["by_mode"]["live"][
        "efficiency"
    ]["metrics"]["agent_steps"]["missing"] == 2
    assert "task8-test-key-never-log" not in (
        series_dir / "manifest.json"
    ).read_text(encoding="utf-8")

def test_offline_summary_uses_archived_evidence_and_reviews(
    configured_runner,
    monkeypatch,
    settings,
):
    module = configured_runner
    def successful_python_fixture(
        job_path,
        stderr_path,
        timeout,
        env,
    ):
        job = EvaluationJob.model_validate_json(
            job_path.read_text(encoding="utf-8")
        )
        suite_path = Path(job.suite_path)
        suite = load_evaluation_suite(suite_path)
        tools = AgentTools(
            client=object(),
            settings=settings,
            data_dir=suite_path.parent,
            registry=suite.registry,
            reports_dir=job_path.parent / "reports",
        )
        async def execute():
            loaded = await tools.execute(
                "load_dataset",
                json.dumps({"dataset_id": "evaluation"}),
            )
            arguments = {
                "data_id": loaded["data_id"],
                "k": 3,
            }
            retrieval = await tools.execute(
                "evaluate_retrieval",
                json.dumps(arguments),
            )
            return loaded, arguments, retrieval
        loaded, arguments, retrieval = asyncio.run(execute())
        journal = {
            "schema_version": "agent-run-v1",
            "metadata": {
                "unit_test_fixture": True,
                "source_unchanged": True,
                "inputs_unchanged": True,
                "confirmation_seconds": 0.0,
                "fault_injected": False,
            },
            "agent": {
                "status": "finished",
                "finished_at_utc": utc_now(),
                "elapsed_seconds": 1.0,
                "answer": "Метрики рассчитаны: MRR@3=0.5.",
                "error": None,
                "model_calls": [
                    {"total_tokens": 10},
                    {"total_tokens": 20},
                    {"total_tokens": 30},
                ],
            },
            "tool_dispatches": [
                {
                    "tool": "load_dataset",
                    "arguments": json.dumps({
                        "dataset_id": "evaluation",
                    }),
                    "executed": True,
                    "result": loaded,
                },
                {
                    "tool": "evaluate_retrieval",
                    "arguments": json.dumps(arguments),
                    "executed": True,
                    "result": retrieval,
                },
            ],
            "tools": tools.audit_snapshot(),
        }
        write_json(job_path.parent / "run.json", journal)
        return 0

    monkeypatch.setattr(
        module,
        "launch_worker",
        successful_python_fixture,
    )
    series_dir = module.run_series(
        case_ids=["retrieval_only"],
        repeats=1,
    )
    initial = json.loads(
        (series_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert initial["results"][0]["automatic_checks_passed"] is True
    assert initial["results"][0]["goal_achieved"] is None
    # изменения рабочих копий после серии не меняют архив
    (series_dir / "inputs" / "evaluation.json").write_text(
        "{}",
        encoding="utf-8",
    )
    (
        series_dir / "runs" / "attempt-001" / "run.json"
    ).write_text("{}", encoding="utf-8")
    reviews_path = series_dir / "reviews.json"
    write_json(reviews_path, {
        "schema_version": "agent-evaluation-reviews-v1",
        "reviews": {
            "attempt-001": {
                "answer_ok": True,
                "note": "Тестовая отметка для проверки пересчета.",
            },
        },
    })
    updated = module.summarize_series(
        series_dir,
        reviews_path,
    )
    assert updated["results"][0]["goal_achieved"] is True
    assert updated["by_mode"]["live"]["goal_success_rate"] == 1.0
    assert updated["reviews_sha256"] is not None

def test_rebased_paths_must_belong_to_original_reports(tmp_path):
    journal = {
        "tool_dispatches": [
            {
                "tool": "save_report",
                "result": {
                    "status": "ok",
                    "report_path": (
                        r"C:\old-series\attempt-001"
                        r"\reports\report.json"
                    ),
                },
            },
        ],
        "tools": {
            "confirmations": [
                {
                    "path": (
                        r"C:\old-series\attempt-001"
                        r"\reports\report.json"
                    ),
                },
            ],
        },
    }
    projected = runner.rebase_report_paths(
        journal,
        r"C:\old-series\attempt-001",
        tmp_path / "reports",
    )
    expected = str(
        (tmp_path / "reports" / "report.json").resolve()
    )
    assert projected["tool_dispatches"][0]["result"][
        "report_path"
    ] == expected
    assert projected["tools"]["confirmations"][0]["path"] == expected
    # исходный журнал не переписывается
    assert journal["tool_dispatches"][0]["result"][
        "report_path"
    ].startswith("C:")
    journal["tools"]["confirmations"][0][
        "path"
    ] = r"C:\outside\report.json"
    with pytest.raises(ValueError):
        runner.rebase_report_paths(
            journal,
            r"C:\old-series\attempt-001",
            tmp_path / "reports",
        )