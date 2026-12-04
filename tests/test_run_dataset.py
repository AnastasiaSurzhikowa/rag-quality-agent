import csv
import json
from copy import deepcopy
from pathlib import Path
import httpx
import pytest
from app.compare_runs import compare_runs
from app.run_dataset import (
    load_dataset,
    run_dataset,
    summarize,
)

ROOT = Path(__file__).resolve().parent.parent


def example(
    case_id="case_1",
    expected_score=1,
    expected_tags=None,
):
    """Создает небольшой пример для технических тестов."""
    return {
        "id": case_id,
        "request": {
            "question": "Когда открывается сервис?",
            "answer": "В 09:00",
            "reference_context": [
                "Сервис открывается в 09:00"
            ],
            "context": [
                "Сервис открывается в 09:00"
            ],
            "temperature": 0.0,
        },
        "expected": {
            "score": expected_score,
            "tags": expected_tags or [],
        },
    }


def write_dataset(path, cases):
    """Сохраняет временный набор для теста."""
    path.write_text(
        json.dumps(cases, ensure_ascii=False),
        encoding="utf-8-sig",
    )
    return path


def good_response(
    request,
    score=1,
    tags=None,
):
    """Имитирует структурно корректный ответ API."""
    return httpx.Response(
        200,
        json={
            "score": score,
            "tags": tags or [],
            "explanation": (
                "Имитация ответа для теста транспорта."
            ),
        },
        request=request,
    )


def test_datasets_have_disjoint_ids_sources_and_cover_tags():
    dev = load_dataset(
        ROOT / "datasets/evaluation_dev.json"
    )
    test = load_dataset(
        ROOT / "datasets/evaluation_test.json"
    )

    assert not (
        {case.id for case in dev}
        & {case.id for case in test}
    )

    def sources(cases):
        return {
            text
            for case in cases
            for text in (
                case.request.reference_context
                + case.request.context
            )
        }

    assert not sources(dev) & sources(test)

    for cases in (dev, test):
        assert {
            case.expected.score
            for case in cases
        } == {0, 1}

        assert {
            tag
            for case in cases
            for tag in case.expected.tags
        } == {
            "wrong_chunks",
            "not_full",
            "hallucination",
            "fact_distortion",
            "verbose",
        }


@pytest.mark.parametrize(
    "kind",
    [
        "empty",
        "duplicate",
        "request",
        "expected",
        "extra",
        "nan",
        "syntax",
    ],
)
def test_bad_dataset_rejected_before_network(
    tmp_path,
    kind,
):
    cases = [example()]

    if kind == "empty":
        cases = []

    elif kind == "duplicate":
        cases *= 2

    elif kind == "request":
        cases[0]["request"]["temperature"] = 3

    elif kind == "expected":
        cases[0]["expected"]["score"] = True

    elif kind == "extra":
        cases[0]["expected"]["explanation"] = (
            "не входит в разметку"
        )

    elif kind == "nan":
        cases[0]["request"]["temperature"] = float("nan")

    dataset = write_dataset(
        tmp_path / "data.json",
        cases,
    )

    if kind == "syntax":
        dataset.write_text(
            "{",
            encoding="utf-8",
        )

    called = []

    def handler(request):
        called.append(request)
        return good_response(request)

    with pytest.raises(ValueError):
        run_dataset(
            dataset,
            tmp_path / "run",
            "http://test/evaluate",
            "test",
            "test",
            transport=httpx.MockTransport(handler),
        )

    assert not called
    assert not (tmp_path / "run").exists()


def test_only_request_sent_and_unset_temperature_preserved(
    tmp_path,
):
    case = example()
    del case["request"]["temperature"]

    sent = []

    def handler(request):
        sent.append(
            json.loads(request.content)
        )

        assert request.method == "POST"
        assert request.url.path == "/evaluate"

        return good_response(request)

    run = run_dataset(
        write_dataset(
            tmp_path / "data.json",
            [case],
        ),
        tmp_path / "run",
        "http://test/evaluate",
        "test",
        "test",
        transport=httpx.MockTransport(handler),
    )

    assert sent == [case["request"]]
    assert "expected" not in sent[0]
    assert "id" not in sent[0]

    assert run["complete"]
    assert run["summary"]["full_match_all"] == 1
    assert (
        run["metadata"]["server_identity_verified"]
        is False
    )


def test_failures_do_not_drop_rows_and_csv_roundtrips(
    tmp_path,
):
    cases = [
        example(f"case_{index}")
        for index in range(7)
    ]

    cases[0]["request"]["answer"] = (
        'Текст; "цитата"\nновая строка'
    )

    calls = []

    def handler(request):
        index = len(calls)
        calls.append(request)

        if index == 1:
            return httpx.Response(
                504,
                json={
                    "detail": {
                        "code": "llm_timeout"
                    }
                },
            )

        if index == 2:
            return httpx.Response(
                200,
                text="not json",
            )

        if index == 3:
            return httpx.Response(
                200,
                json={
                    "score": 1,
                    "tags": ["not_full"],
                    "explanation": "ошибка",
                },
            )

        if index == 4:
            raise httpx.ReadTimeout(
                "test",
                request=request,
            )

        if index == 5:
            raise httpx.ConnectError(
                "test",
                request=request,
            )

        return good_response(request)

    output = tmp_path / "run"

    run = run_dataset(
        write_dataset(
            tmp_path / "data.json",
            cases,
        ),
        output,
        "http://test/evaluate",
        "test",
        "test",
        transport=httpx.MockTransport(handler),
    )

    assert len(calls) == 7

    assert [
        row["status"] for row in run["rows"]
    ] == [
        "ok",
        "http_error",
        "invalid_json",
        "invalid_result",
        "client_timeout",
        "transport_error",
        "ok",
    ]

    assert run["summary"]["valid"] == 2
    assert (
        run["summary"]["full_match_all"]
        == 2 / 7
    )

    assert [
        row["id"] for row in run["rows"]
    ] == [
        case["id"] for case in cases
    ]

    assert run["rows"][4]["body"] is None
    assert not run["rows"][4]["full_match"]

    with (output / "table.csv").open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(
            handle,
            delimiter=";",
        )

        assert reader.fieldnames == [
            "запрос",
            "результат",
        ]

        table = list(reader)

    assert len(table) == 7

    assert (
        json.loads(table[0]["запрос"])
        == cases[0]["request"]
    )

    assert (
        json.loads(table[1]["результат"])["http_status"]
        == 504
    )

    saved = json.loads(
        (output / "run.json").read_text(
            encoding="utf-8"
        )
    )
    assert saved["complete"]

    with pytest.raises(FileExistsError):
        run_dataset(
            tmp_path / "data.json",
            output,
            "http://test/evaluate",
            "test",
            "test",
        )


def metric_row(
    case_id,
    expected,
    predicted,
    status="ok",
):
    """Создает строку для проверки формул метрик."""

    def tags(score):
        return ["not_full"] if score == 0 else []

    return {
        "id": case_id,
        "request": example()["request"],
        "expected": {
            "score": expected,
            "tags": tags(expected),
        },
        "body": (
            {
                "score": predicted,
                "tags": tags(predicted),
            }
            if status == "ok"
            else None
        ),
        "status": status,
        "elapsed_seconds": 1,
        "score_matches": (
            status == "ok"
            and expected == predicted
        ),
        "tags_match": (
            status == "ok"
            and expected == predicted
        ),
        "full_match": (
            status == "ok"
            and expected == predicted
        ),
    }


def test_metrics_against_hand_calculated_confusion_matrix():
    rows = [
        metric_row("tp", 0, 0),
        metric_row("fp", 1, 0),
        metric_row("fn", 0, 1),
        metric_row("tn", 1, 1),
        metric_row(
            "failure",
            0,
            None,
            "http_error",
        ),
    ]

    metrics = summarize(rows)

    assert metrics["confusion_matrix_valid"] == {
        "tp": 1,
        "fp": 1,
        "fn": 1,
        "tn": 1,
    }

    assert metrics["score_accuracy_valid"] == 0.5
    assert metrics["coverage"] == 4 / 5
    assert metrics["full_match_all"] == 2 / 5
    assert metrics["error_precision_valid"] == 0.5
    assert metrics["error_recall_valid"] == 0.5
    assert metrics["error_recall_all"] == 1 / 3

    assert (
        metrics["per_tag_valid"]["not_full"]["support_all"]
        == 3
    )
    assert (
        metrics["per_tag_valid"]["not_full"]["recall"]
        == 0.5
    )


def test_undefined_metrics_are_null():
    assert (
        summarize([])["score_accuracy_valid"]
        is None
    )

    metrics = summarize([
        metric_row("ok", 1, 1)
    ])

    assert metrics["error_precision_valid"] is None
    assert metrics["error_recall_all"] is None


def test_tags_compared_without_order(tmp_path):
    case = example(
        expected_score=0,
        expected_tags=[
            "not_full",
            "hallucination",
        ],
    )

    def handler(request):
        return good_response(
            request,
            0,
            ["hallucination", "not_full"],
        )

    run = run_dataset(
        write_dataset(
            tmp_path / "data.json",
            [case],
        ),
        tmp_path / "run",
        "http://test/evaluate",
        "test",
        "test",
        transport=httpx.MockTransport(handler),
    )

    assert run["rows"][0]["full_match"]


def test_interrupted_run_keeps_completed_rows(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)

        if len(calls) == 2:
            raise KeyboardInterrupt

        return good_response(request)

    output = tmp_path / "run"

    dataset = write_dataset(
        tmp_path / "data.json",
        [
            example("first"),
            example("second"),
        ],
    )

    with pytest.raises(KeyboardInterrupt):
        run_dataset(
            dataset,
            output,
            "http://test/evaluate",
            "test",
            "test",
            transport=httpx.MockTransport(handler),
        )

    saved = json.loads(
        (output / "run.json").read_text(
            encoding="utf-8"
        )
    )

    assert saved["complete"] is False
    assert [
        row["id"] for row in saved["rows"]
    ] == ["first"]

    with (output / "table.csv").open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(
            handle,
            delimiter=";",
        )

        assert len(list(reader)) == 1


def sample_run(rows):
    """Создает структуру прогона для проверки сравнения."""
    return {
        "format_version": 1,
        "complete": True,
        "planned_cases": len(rows),
        "rows": rows,
        "metadata": {
            "dataset_sha256": "same",
            "model_label": "test",
            "run_label": "test",
        },
    }


def test_compare_pairs_by_id_and_detects_regressions():
    baseline = sample_run([
        metric_row("a", 0, 1),
        metric_row("b", 1, 1),
    ])

    candidate = sample_run([
        metric_row("b", 1, 0),
        metric_row("a", 0, 0),
    ])

    compared = compare_runs(
        baseline,
        candidate,
    )

    assert compared["improved"] == 1
    assert compared["regressed"] == 1

    assert (
        compared["metrics"]["full_match_all"]["delta"]
        == 0
    )


@pytest.mark.parametrize(
    "kind",
    [
        "incomplete",
        "hash",
        "labels",
        "ids",
        "duplicate",
    ],
)
def test_compare_rejects_incompatible_runs(kind):
    baseline = sample_run([
        metric_row("a", 0, 1)
    ])

    candidate = deepcopy(baseline)

    if kind == "incomplete":
        candidate["complete"] = False

    elif kind == "hash":
        candidate["metadata"]["dataset_sha256"] = (
            "different"
        )

    elif kind == "labels":
        candidate["rows"][0]["expected"]["tags"] = [
            "hallucination"
        ]

    elif kind == "ids":
        candidate["rows"][0]["id"] = "other"

    else:
        candidate["rows"] *= 2
        candidate["planned_cases"] = 2

    with pytest.raises(ValueError):
        compare_runs(
            baseline,
            candidate,
        )