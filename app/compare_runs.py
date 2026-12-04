"""Сравнение двух завершенных прогонов на одном и том же наборе."""
import argparse
import json
import sys
from pathlib import Path

def compare_runs(
    baseline: dict,
    candidate: dict,
) -> dict:
    """Сравнивает показатели и результаты отдельных примеров."""
    for run in (baseline, candidate):
        if (
            run.get("format_version") != 1
            or not run.get("complete")
        ):
            raise ValueError(
                "Нужны завершенные прогоны формата 1."
            )

        rows = run["rows"]

        if not rows or len(rows) != run["planned_cases"]:
            raise ValueError(
                "Число результатов не совпадает с размером набора."
            )

        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError(
                "В прогоне повторяются ID."
            )

    if (
        baseline["metadata"]["dataset_sha256"]
        != candidate["metadata"]["dataset_sha256"]
    ):
        raise ValueError(
            "Разные версии набора: сравнение отклонено."
        )

    before = {
        row["id"]: row
        for row in baseline["rows"]
    }
    after = {
        row["id"]: row
        for row in candidate["rows"]
    }

    if before.keys() != after.keys():
        raise ValueError(
            "Списки ID не совпадают."
        )

    cases = []

    for case_id, old in before.items():
        new = after[case_id]

        if (
            old["request"] != new["request"]
            or old["expected"] != new["expected"]
        ):
            raise ValueError(
                "Изменены запрос или разметка "
                f"примера {case_id}."
            )

        if not old["full_match"] and new["full_match"]:
            transition = "improved"

        elif old["full_match"] and not new["full_match"]:
            transition = "regressed"

        elif new["full_match"]:
            transition = "unchanged_correct"

        else:
            transition = "unchanged_incorrect"

        cases.append({
            "id": case_id,
            "transition": transition,
            "baseline_status": old["status"],
            "candidate_status": new["status"],
        })

    metrics = [
        "coverage",
        "score_accuracy_valid",
        "tags_exact_match_valid",
        "full_match_all",
        "error_precision_valid",
        "error_recall_valid",
        "error_recall_all",
        "elapsed_median_seconds",
    ]

    # пересчитываем сводку из строк,
    # чтобы не использовать устаревший summary
    from app.run_dataset import summarize

    old_summary = summarize(baseline["rows"])
    new_summary = summarize(candidate["rows"])

    values = {}

    for key in metrics:
        old = old_summary[key]
        new = new_summary[key]

        values[key] = {
            "baseline": old,
            "candidate": new,
            "delta": (
                None
                if old is None or new is None
                else new - old
            ),
        }

    return {
        "baseline_label": (
            baseline["metadata"]["run_label"]
        ),
        "candidate_label": (
            candidate["metadata"]["run_label"]
        ),
        "baseline_model_label": (
            baseline["metadata"]["model_label"]
        ),
        "candidate_model_label": (
            candidate["metadata"]["model_label"]
        ),
        "server_identity_verified": False,
        "metrics": values,
        "improved": sum(
            case["transition"] == "improved"
            for case in cases
        ),
        "regressed": sum(
            case["transition"] == "regressed"
            for case in cases
        ),
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--baseline",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--candidate",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    try:
        baseline = json.loads(
            args.baseline.read_text(
                encoding="utf-8"
            )
        )
        candidate = json.loads(
            args.candidate.read_text(
                encoding="utf-8"
            )
        )

        result = compare_runs(
            baseline,
            candidate,
        )

        # режим "x" запрещает перезапись существующего файла
        with args.output.open(
            "x",
            encoding="utf-8",
        ) as handle:
            handle.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                ) + "\n"
            )

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        print(
            f"Сравнение не выполнено: {error}",
            file=sys.stderr,
        )
        return 2

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
