"""Схема проверяемых этапов SGR и проверки их согласованности."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from app.schemas import EvaluationRequest, EvaluationResult


TAG_BY_CHECK = {
    "accuracy": "fact_distortion",
    "grounding": "hallucination",
    "completeness": "not_full",
    "relevance": "wrong_chunks",
    "conciseness": "verbose",
}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Evidence(StrictModel):
    source: Literal["question", "answer", "context", "reference_context"]
    chunk_index: int | None = Field(
        ge=0, description="Индекс чанка с нуля; null для question и answer.",
    )
    quote: str = Field(min_length=1, description="Короткая дословная цитата из указанного источника.")

    @model_validator(mode="after")
    def check_reference_shape(self) -> Self:
        if not self.quote.strip():
            raise ValueError("Цитата не должна состоять из пробелов.")
        if self.source in {"question", "answer"} and self.chunk_index is not None:
            raise ValueError("Для question и answer chunk_index должен быть null.")
        if self.source in {"context", "reference_context"} and self.chunk_index is None:
            raise ValueError("Для чанка нужен chunk_index.")
        return self


class ContextAssessment(StrictModel):
    requested_information: list[str] = Field(
        min_length=1, description="Кратко: какая информация запрошена в вопросе.",
    )
    sufficient: bool = Field(description="Достаточно ли фактического context для ответа.")
    relevant_context_indices: list[int] = Field(description="Индексы относящихся к вопросу чанков context.")
    answer_is_refusal: bool


class CriterionCheck(StrictModel):
    finding: str = Field(
        min_length=1, max_length=300,
        description="Краткое конкретное наблюдение по критерию: что найдено при сравнении входных данных.",
    )
    evidence: list[Evidence] = Field(description="При passed=false нужна хотя бы одна дословная цитата.")
    passed: bool = Field(description="true: нарушение этого критерия не обнаружено.")

    @model_validator(mode="after")
    def reject_blank_finding(self) -> Self:
        if not self.finding.strip():
            raise ValueError("Для каждого критерия нужно непустое конкретное наблюдение finding.")
        return self


class CriteriaChecks(StrictModel):
    accuracy: CriterionCheck
    grounding: CriterionCheck
    completeness: CriterionCheck
    relevance: CriterionCheck
    conciseness: CriterionCheck


class SGREvaluation(StrictModel):
    context_assessment: ContextAssessment
    checks: CriteriaChecks
    result: EvaluationResult

    @model_validator(mode="after")
    def check_consistency_and_evidence(self, info: ValidationInfo) -> Self:
        request = (info.context or {}).get("request")
        if not isinstance(request, EvaluationRequest):
            raise ValueError("Для проверки SGR нужен исходный EvaluationRequest в validation context.")

        indices = self.context_assessment.relevant_context_indices
        if len(indices) != len(set(indices)):
            raise ValueError("Индексы релевантных чанков не должны повторяться.")
        if any(index < 0 or index >= len(request.context) for index in indices):
            raise ValueError("Индекс релевантного чанка вне context.")
        if self.context_assessment.sufficient and not indices:
            raise ValueError("Для достаточного контекста нужен хотя бы один релевантный чанк.")
        if any(not value.strip() for value in self.context_assessment.requested_information):
            raise ValueError("Запрошенная информация не должна содержать пустые пункты.")

        failed_tags = set()
        for name, tag in TAG_BY_CHECK.items():
            check = getattr(self.checks, name)
            if not check.passed:
                failed_tags.add(tag)
                if not check.evidence:
                    raise ValueError(f"Для нарушенного критерия {name} нужны evidence.")
            for item in check.evidence:
                if item.source in {"context", "reference_context"}:
                    chunks = getattr(request, item.source)
                    if item.chunk_index is None or item.chunk_index >= len(chunks):
                        raise ValueError("Индекс evidence вне указанного массива чанков.")
                    source_text = chunks[item.chunk_index]
                else:
                    source_text = getattr(request, item.source)
                if item.quote not in source_text:
                    raise ValueError("Цитата evidence не найдена дословно в указанном источнике.")

        if set(self.result.tags) != failed_tags:
            raise ValueError("Итоговые tags не соответствуют результатам checks.")
        expected_score = 0 if failed_tags else 1
        if self.result.score != expected_score:
            raise ValueError("Итоговый score не соответствует результатам checks.")
        return self


def validate_sgr_response(raw: str, request: EvaluationRequest) -> SGREvaluation:
    """Проверяет JSON, связи этапов и точность ссылок относительно исходного входа."""
    return SGREvaluation.model_validate_json(raw, context={"request": request})
