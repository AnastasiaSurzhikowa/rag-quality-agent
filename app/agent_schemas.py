"""данные и контракты инструментов агента"""
from typing import Annotated, Literal, Self
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from app.run_dataset import ExpectedResult
from app.schemas import EvaluationResult

Identifier = Annotated[
    str,
    Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"
    ),
]

NonEmptyText = Annotated[
    str,
    Field(min_length=1, pattern=r"\S"),
]

Metric = Annotated[
    float,
    Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
    ),
]

LabelSource = Literal[
    "none",
    "synthetic",
    "expert",
]

class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

# данные демонстрационного набора
class AgentDocument(StrictModel):
    doc_id: Identifier
    text: NonEmptyText

class AgentCase(StrictModel):
    id: Identifier
    question: NonEmptyText
    # none означает отсутствие готового ответа
    # пустая строка является допустимым ответом для оценки
    answer: str | None = None

    # порядок идентификаторов соответствует ранжированию
    retrieved_doc_ids: list[Identifier] | None = None
    # материалы для проверки ответа
    reference_doc_ids: list[Identifier] | None = None
    # полная бинарная разметка внутри корпуса:
    # перечислены все релевантные документы,
    # остальные документы корпуса считаются нерелевантными
    # none означает отсутствие разметки
    relevant_doc_ids: list[Identifier] | None = None
    # ожидаемые score и tags для проверки оценщика
    expected: ExpectedResult | None = None

    @field_validator(
        "retrieved_doc_ids",
        "reference_doc_ids",
        "relevant_doc_ids",
    )
    @classmethod
    def reject_duplicate_ids(
        cls,
        value: list[str] | None,
    ) -> list[str] | None:
        if value is not None:
            if len(value) != len(set(value)):
                raise ValueError(
                    "Идентификаторы не должны повторяться."
                )
        return value

    @property
    def retrieval_available(self) -> bool:
        return (
            self.retrieved_doc_ids is not None
            and self.relevant_doc_ids is not None
        )

    @property
    def generation_available(self) -> bool:
        return (
            self.answer is not None
            and self.retrieved_doc_ids is not None
            and self.reference_doc_ids is not None
        )

    @model_validator(mode="after")
    def validate_available_data(self) -> Self:
        if not (
            self.retrieval_available
            or self.generation_available
        ):
            raise ValueError(
                "У примера должны быть данные хотя бы "
                "для одного вида оценки."
            )
        if (
            self.expected is not None
            and not self.generation_available
        ):
            raise ValueError(
                "Ожидаемая оценка требует полных "
                "входных данных для Generation."
            )
        return self

class AgentDataset(StrictModel):
    schema_version: Literal["agent-tools-v1"]
    dataset_id: Identifier
    label_source: LabelSource
    documents: list[AgentDocument]
    cases: list[AgentCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        document_ids = [
            document.doc_id
            for document in self.documents
        ]
        case_ids = [
            case.id
            for case in self.cases
        ]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError(
                "Идентификаторы документов "
                "должны быть уникальными."
            )
        if len(case_ids) != len(set(case_ids)):
            raise ValueError(
                "Идентификаторы примеров "
                "должны быть уникальными."
            )
        known_ids = set(document_ids)
        for case in self.cases:
            for field_name in (
                "retrieved_doc_ids",
                "reference_doc_ids",
                "relevant_doc_ids",
            ):
                references = getattr(case, field_name)
                if references is None:
                    continue
                unknown_ids = (
                    set(references) - known_ids
                )
                if unknown_ids:
                    raise ValueError(
                        f"Пример {case.id}, поле "
                        f"{field_name}: неизвестные ID "
                        f"{sorted(unknown_ids)}."
                    )
        has_labels = any(
            case.expected is not None
            for case in self.cases
        )
        if self.label_source == "none" and has_labels:
            raise ValueError(
                "При label_source=none "
                "ожидаемые оценки должны отсутствовать."
            )
        if self.label_source != "none" and not has_labels:
            raise ValueError(
                "Указан источник разметки, "
                "но ожидаемых оценок нет."
            )
        return self
    
# параметры пяти инструментов
class LoadDatasetArgs(StrictModel):
    dataset_id: Identifier = Field(
        description=(
            "Идентификатор разрешенного набора данных."
        ),
    )

class LoadedDataArgs(StrictModel):
    data_id: Identifier = Field(
        description=(
            "Идентификатор данных, возвращенный "
            "инструментом load_dataset."
        ),
    )

class EvaluateRetrievalArgs(LoadedDataArgs):
    k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Глубина выдачи от 1 до 10.",
    )

class EvaluateGenerationArgs(LoadedDataArgs):
    pass

class CompareLabelsArgs(LoadedDataArgs):
    pass

class SaveReportArgs(LoadedDataArgs):
    pass

# общий результат неуспешного вызова
class ToolError(StrictModel):
    status: Literal[
        "error",
        "unavailable",
        "denied",
    ]
    code: Identifier
    message: NonEmptyText

# результат загрузки
class LoadDatasetResult(StrictModel):
    status: Literal["ok"] = "ok"
    dataset_id: Identifier
    data_id: Identifier
    case_count: int = Field(ge=1)
    retrieval_cases: int = Field(ge=0)
    generation_cases: int = Field(ge=0)
    labelled_cases: int = Field(ge=0)
    label_source: LabelSource

# результат Retrieval
class RetrievalMetrics(StrictModel):
    precision_at_k: Metric
    recall_at_k: Metric | None
    rr_at_k: Metric
    ap_at_k: Metric | None

class RetrievalSummary(StrictModel):
    precision_at_k: Metric
    recall_at_k: Metric | None
    mrr_at_k: Metric
    map_at_k: Metric | None

class RetrievalRow(StrictModel):
    id: Identifier
    metrics: RetrievalMetrics

class EvaluateRetrievalResult(StrictModel):
    status: Literal["ok"] = "ok"
    data_id: Identifier
    k: int = Field(ge=1, le=10)
    rows: list[RetrievalRow] = Field(min_length=1)
    summary: RetrievalSummary
    skipped_case_ids: list[Identifier]

# результат generation
class GenerationRow(StrictModel):
    id: Identifier
    status: Literal[
        "ok",
        "error",
        "unavailable",
    ]
    result: EvaluationResult | None = None
    error_code: Identifier | None = None

    @model_validator(mode="after")
    def validate_result_status(self) -> Self:
        if self.status == "ok":
            if self.result is None:
                raise ValueError(
                    "Для успешной оценки нужен результат."
                )
            if self.error_code is not None:
                raise ValueError(
                    "У успешной оценки не должно "
                    "быть кода ошибки."
                )
        else:
            if self.result is not None:
                raise ValueError(
                    "При сбое или отсутствии данных "
                    "оценка должна отсутствовать."
                )
            if self.error_code is None:
                raise ValueError(
                    "Нужен код причины, по которой "
                    "оценка не получена."
                )
        return self

class EvaluateGenerationResult(StrictModel):
    status: Literal[
        "ok",
        "partial",
        "error",
    ]
    data_id: Identifier
    rows: list[GenerationRow] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_summary_status(self) -> Self:
        successful = sum(
            row.status == "ok"
            for row in self.rows
        )
        if successful == len(self.rows):
            expected_status = "ok"
        elif successful == 0:
            expected_status = "error"
        else:
            expected_status = "partial"
        if self.status != expected_status:
            raise ValueError(
                "Общий статус не соответствует "
                "результатам отдельных примеров."
            )
        return self

# результат сравнения с разметкой
class CompareLabelsResult(StrictModel):
    status: Literal["ok"] = "ok"
    data_id: Identifier
    label_source: Literal[
        "synthetic",
        "expert",
    ]
    # число примеров с ожидаемыми оценками
    total: int = Field(ge=1)
    valid: int = Field(ge=0)
    failures: int = Field(ge=0)
    score_accuracy_valid: Metric | None
    tags_exact_match_valid: Metric | None
    full_match_all: Metric
    error_precision_valid: Metric | None
    error_recall_valid: Metric | None
    mismatched_case_ids: list[Identifier]

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if self.valid + self.failures != self.total:
            raise ValueError(
                "Число успешных оценок и сбоев "
                "не совпадает с общим числом примеров."
            )
        return self

# результат сохранения отчета
class SaveReportResult(StrictModel):
    status: Literal["ok"] = "ok"
    data_id: Identifier
    report_path: NonEmptyText
    sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$",
    )