"""расчет затрат агента по сохраненным журналам"""
from math import isfinite
from statistics import fmean
from app.prompt_experiment import usage_summary

MEASURED_FIELDS = (
    "agent_steps",
    "judge_calls",
    "tool_calls",
    "executed_tool_calls",
    "llm_calls",
    "cycle_seconds",
    "confirmation_seconds",
    "cycle_seconds_without_confirmation",
    "wall_seconds",
    "total_tokens",
    "money_cost",
)

def _measurement(value):
    """отсутствующее измерение остается None"""
    if value is None:
        return None
    if (
        type(value) not in (int, float)
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError(
            "Измерение должно быть конечным "
            "неотрицательным числом или None."
        )
    return value

def _mapping(value, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(
            f"Поле {name} должно быть объектом."
        )
    return value

def _records(value, name: str) -> list[dict]:
    if (
        not isinstance(value, list)
        or not all(isinstance(item, dict) for item in value)
    ):
        raise ValueError(
            f"Поле {name} должно быть списком объектов."
        )
    return value

def extract_efficiency(
    journal: dict | None,
    *,
    wall_seconds: float | None = None,
    confirmation_seconds: float | None = None,
) -> dict:
    """извлекает измерения одного запуска,
    wall_seconds - время всего процесса, измеренное снаружи,
    confirmation_seconds - отдельно измеренное ожидание человека,
    завершенность журнала не означает выполнение задачи
    """
    result = dict.fromkeys(MEASURED_FIELDS)
    result.update({
        "journal_finalized": False,
        "known_total_tokens": None,
        "llm_calls_with_usage": None,
        "wall_seconds": _measurement(wall_seconds),
        "confirmation_seconds": _measurement(
            confirmation_seconds
        ),
    })
    if journal is None:
        return result
    journal = _mapping(journal, "journal")
    if journal.get("schema_version") != "agent-run-v1":
        raise ValueError(
            "Неподдерживаемая версия журнала агента."
        )
    agent = _mapping(journal.get("agent"), "agent")
    finished_at = agent.get("finished_at_utc")
    if not isinstance(finished_at, str) or not finished_at.strip():
        # счетчики в промежуточном журнале могут быть неполными
        # не используем их как итоговые измерения
        return result
    agent_calls = _records(
        agent.get("model_calls"),
        "agent.model_calls",
    )
    dispatches = _records(
        journal.get("tool_dispatches"),
        "tool_dispatches",
    )
    tools = _mapping(journal.get("tools"), "tools")
    datasets = _mapping(
        tools.get("datasets"),
        "tools.datasets",
    )
    judge_calls = []
    for dataset_id, dataset in datasets.items():
        dataset = _mapping(
            dataset,
            f"tools.datasets.{dataset_id}",
        )
        entries = _records(
            dataset.get("generation_log"),
            f"tools.datasets.{dataset_id}.generation_log",
        )
        for entry in entries:
            judge_calls.append(
                _mapping(
                    entry.get("trace"),
                    "generation_log.trace",
                )
            )
    for dispatch in dispatches:
        if type(dispatch.get("executed")) is not bool:
            raise ValueError(
                "У вызова инструмента нужен признак executed."
            )
    all_calls = agent_calls + judge_calls
    for call in all_calls:
        tokens = call.get("total_tokens")
        if tokens is not None:
            if type(tokens) is not int or tokens < 0:
                raise ValueError(
                    "Количество токенов должно быть "
                    "неотрицательным целым числом или None."
                )
    token_usage = usage_summary(all_calls)["total_tokens"]
    cycle_seconds = _measurement(
        agent.get("elapsed_seconds")
    )
    wait_seconds = result["confirmation_seconds"]
    without_confirmation = None
    if cycle_seconds is not None and wait_seconds is not None:
        if wait_seconds > cycle_seconds + 0.000001:
            raise ValueError(
                "Ожидание подтверждения превышает "
                "измеренное время цикла."
            )
        without_confirmation = max(
            0.0,
            cycle_seconds - wait_seconds,
        )
    result.update({
        "journal_finalized": True,
        "agent_steps": len(agent_calls),
        "judge_calls": len(judge_calls),
        "tool_calls": len(dispatches),
        "executed_tool_calls": sum(
            dispatch["executed"]
            for dispatch in dispatches
        ),
        "llm_calls": len(all_calls),
        "cycle_seconds": cycle_seconds,
        "cycle_seconds_without_confirmation": (
            without_confirmation
        ),
        "total_tokens": token_usage["total_all_attempts"],
        "known_total_tokens": token_usage["measured_sum"],
        "llm_calls_with_usage": token_usage[
            "measured_attempts"
        ],
    })
    return result

def summarize_values(values: list) -> dict:
    """среднее и диапазон с явным учетом пропусков"""
    measured = []
    for value in values:
        value = _measurement(value)
        if value is not None:
            measured.append(value)
    return {
        "attempts": len(values),
        "measured": len(measured),
        "missing": len(values) - len(measured),
        "mean": fmean(measured) if measured else None,
        "min": min(measured) if measured else None,
        "max": max(measured) if measured else None,
    }

def aggregate_efficiency(rows: list[dict]) -> dict:
    """сводка для переданной группы запусков"""
    for row in rows:
        _mapping(row, "efficiency")
    return {
        "attempts": len(rows),
        "finalized_journals": sum(
            row.get("journal_finalized") is True
            for row in rows
        ),
        "metrics": {
            field: summarize_values([
                row.get(field)
                for row in rows
            ])
            for field in MEASURED_FIELDS
        },
    }