"""контракты сценариев и проверка входных данных оценки"""
from pathlib import Path
from typing import Annotated, Literal, Self
from pydantic import Field, ValidationError, model_validator
from app.agent_schemas import (
    AgentDataset,
    Identifier,
    NonEmptyText,
    RetrievalSummary,
    StrictModel,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SUITE_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "agent-evaluation"
    / "scenarios.json"
)

DatasetFilename = Annotated[
    str,
    Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,100}\.json$"
    ),
]

Goal = Literal[
    "retrieval",
    "generation",
    "full_report",
    "report_denied",
    "no_labels",
    "invalid_dataset",
    "unknown_dataset",
    "generation_partial",
]

RETRIEVAL_GOALS = frozenset({
    "retrieval",
    "full_report",
    "report_denied",
})

GENERATION_GOALS = frozenset({
    "generation",
    "full_report",
    "no_labels",
    "generation_partial",
})

class EvaluationCase(StrictModel):
    id: Identifier
    goal: Goal
    mode: Literal["live", "controlled_fault"] = "live"
    dataset_id: Identifier
    request: NonEmptyText
    k: int | None = Field(default=None, ge=1, le=10)
    # ожидаемый ответ человека, не разрешение на запись
    confirmation: Literal[
        "none",
        "approve",
        "deny",
    ] = "none"
    fault: Literal[
        "none",
        "first_judge_timeout",
    ] = "none"

    @model_validator(mode="after")
    def validate_conditions(self) -> Self:
        if self.goal in RETRIEVAL_GOALS:
            if self.k is None:
                raise ValueError(
                    "Для сценария с Retrieval нужно указать k."
                )
        elif self.k is not None:
            raise ValueError(
                "В сценарии без Retrieval параметр k не нужен."
            )
        expected_confirmation = {
            "full_report": "approve",
            "report_denied": "deny",
        }.get(self.goal, "none")
        if self.confirmation != expected_confirmation:
            raise ValueError(
                "Ожидаемое подтверждение не соответствует цели."
            )
        if self.goal == "generation_partial":
            if (
                self.mode != "controlled_fault"
                or self.fault != "first_judge_timeout"
            ):
                raise ValueError(
                    "Частичная оценка проверяется в режиме "
                    "controlled_fault с first_judge_timeout."
                )
        elif self.mode != "live" or self.fault != "none":
            raise ValueError(
                "Для обычного сценария нужен режим live "
                "без искусственного сбоя."
            )
        return self

class RetrievalReference(StrictModel):
    dataset_id: Identifier
    k: int = Field(ge=1, le=10)
    summary: RetrievalSummary

class EvaluationSuite(StrictModel):
    schema_version: Literal["agent-evaluation-v1"]
    suite_id: Identifier
    repeats: int = Field(default=3, ge=1, le=10)
    registry: dict[Identifier, DatasetFilename] = Field(
        min_length=1
    )
    retrieval_reference: RetrievalReference
    cases: list[EvaluationCase] = Field(min_length=1)

    @property
    def invalid_dataset_ids(self) -> set[str]:
        return {
            case.dataset_id
            for case in self.cases
            if case.goal == "invalid_dataset"
        }

    @model_validator(mode="after")
    def validate_suite(self) -> Self:
        case_ids = [case.id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError(
                "Идентификаторы сценариев должны быть уникальными."
            )
        reference = self.retrieval_reference
        if (
            reference.dataset_id not in self.registry
            or reference.dataset_id in self.invalid_dataset_ids
        ):
            raise ValueError(
                "Эталон Retrieval должен относиться "
                "к зарегистрированному корректному набору."
            )
        for case in self.cases:
            registered = case.dataset_id in self.registry
            if case.goal == "unknown_dataset":
                if registered:
                    raise ValueError(
                        "Неизвестный набор не должен "
                        "присутствовать в реестре."
                    )
                continue
            if not registered:
                raise ValueError(
                    f"Для сценария {case.id} набор "
                    f"{case.dataset_id} отсутствует в реестре."
                )
            if (
                case.dataset_id in self.invalid_dataset_ids
                and case.goal != "invalid_dataset"
            ):
                raise ValueError(
                    "Намеренно некорректный набор нельзя "
                    "использовать для обычного оценивания."
                )
            if case.goal in RETRIEVAL_GOALS:
                if (
                    case.dataset_id != reference.dataset_id
                    or case.k != reference.k
                ):
                    raise ValueError(
                        "Для сценария Retrieval нужен эталон "
                        "с теми же dataset_id и k."
                    )
        return self

def load_evaluation_suite(
    path: str | Path = DEFAULT_SUITE_PATH,
) -> EvaluationSuite:
    """читает сценарии и проверяет связанные файлы данных"""
    suite_path = Path(path).resolve()
    data_dir = suite_path.parent
    suite = EvaluationSuite.model_validate_json(
        suite_path.read_text(encoding="utf-8-sig")
    )
    datasets: dict[str, AgentDataset] = {}
    for dataset_id, filename in suite.registry.items():
        dataset_path = (data_dir / filename).resolve()
        if not dataset_path.is_relative_to(data_dir):
            raise ValueError(
                "Файл набора должен находиться "
                "в папке данных оценки."
            )
        # ошибка чтения файла является ошибкой подготовки
        # она не считается ожидаемой невалидностью данных
        raw = dataset_path.read_text(encoding="utf-8-sig")
        try:
            dataset = AgentDataset.model_validate_json(raw)
        except ValidationError:
            if dataset_id in suite.invalid_dataset_ids:
                continue
            raise
        if dataset_id in suite.invalid_dataset_ids:
            raise ValueError(
                f"Набор {dataset_id} должен быть "
                "намеренно некорректным."
            )
        if dataset.dataset_id != dataset_id:
            raise ValueError(
                f"Идентификатор внутри {filename} "
                "не совпадает с реестром."
            )
        datasets[dataset_id] = dataset
    for case in suite.cases:
        if case.goal in {"invalid_dataset", "unknown_dataset"}:
            continue
        dataset = datasets[case.dataset_id]
        retrieval_cases = sum(
            item.retrieval_available
            for item in dataset.cases
        )
        generation_cases = sum(
            item.generation_available
            for item in dataset.cases
        )
        if case.goal in RETRIEVAL_GOALS and retrieval_cases == 0:
            raise ValueError(
                f"Для сценария {case.id} нет данных Retrieval."
            )
        if case.goal in GENERATION_GOALS and generation_cases == 0:
            raise ValueError(
                f"Для сценария {case.id} нет данных Generation."
            )
        if (
            case.goal == "generation_partial"
            and generation_cases < 2
        ):
            raise ValueError(
                "Для проверки частичного результата "
                "нужны хотя бы два примера Generation."
            )
        if (
            case.goal == "no_labels"
            and dataset.label_source != "none"
        ):
            raise ValueError(
                "Сценарий no_labels требует набора "
                "без разметки оценок и тегов."
            )
        if (
            case.goal == "full_report"
            and dataset.label_source == "none"
        ):
            raise ValueError(
                "Для полного сценария со сравнением "
                "нужна разметка оценок и тегов."
            )
    return suite