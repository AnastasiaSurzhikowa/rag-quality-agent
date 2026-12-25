"""инструменты агента, состояние запуска и подтверждение записи"""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AsyncOpenAI,
)
from pydantic import ValidationError
from app.agent_schemas import (
    AgentDataset,
    CompareLabelsArgs,
    CompareLabelsResult,
    EvaluateGenerationArgs,
    EvaluateGenerationResult,
    EvaluateRetrievalArgs,
    EvaluateRetrievalResult,
    GenerationRow,
    LoadDatasetArgs,
    LoadDatasetResult,
    RetrievalRow,
    SaveReportArgs,
    SaveReportResult,
    ToolError,
)
from app.config import Settings
from app.llm import (
    LLMResponseError,
    LLMTrace,
    SYSTEM_PROMPT,
    evaluate_answer,
)
from app.retrieval_metrics import (
    aggregate_metrics,
    metrics_at_k,
)
from app.run_dataset import summarize
from app.schemas import EvaluationRequest, EvaluationResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATA_DIR = (
    PROJECT_ROOT / "datasets" / "agent-tools"
)
DEFAULT_REPORTS_DIR = (
    PROJECT_ROOT / "artifacts" / "agent-tools" / "reports"
)

# реестр задается приложением, не моделью
DEFAULT_REGISTRY = {
    "demo": "demo.json",
    "demo_no_labels": "demo_no_labels.json",
    "invalid_demo": "invalid_demo.json",
}

MAX_DATASET_BYTES = 1_000_000
MAX_CASES = 20

ARGUMENT_MODELS = {
    "load_dataset": LoadDatasetArgs,
    "evaluate_retrieval": EvaluateRetrievalArgs,
    "evaluate_generation": EvaluateGenerationArgs,
    "compare_with_labels": CompareLabelsArgs,
    "save_report": SaveReportArgs,
}

TOOL_DESCRIPTIONS = {
    "load_dataset": (
        "Загружает разрешенный набор. Возвращает data_id "
        "и сведения о доступных видах оценки. "
        "Вызывается перед оцениванием."
    ),
    "evaluate_retrieval": (
        "Рассчитывает метрики поиска для загруженных данных. "
        "Используй, когда пользователь просит проверить Retrieval. "
        "Параметр k задает глубину выдачи."
    ),
    "evaluate_generation": (
        "Оценивает готовые ответы существующим LLM-оценщиком. "
        "Используй, когда пользователь просит проверить Generation. "
        "Повторный вызов возвращает уже полученные результаты."
    ),
    "compare_with_labels": (
        "Сравнивает полученные оценки Generation с разметкой. "
        "Требует завершенной оценки Generation и наличия меток. "
        "Источник меток указан в label_source."
    ),
    "save_report": (
        "Сохраняет результаты текущего запуска в JSON. "
        "Используй по просьбе пользователя сохранить отчет. "
        "Приложение отдельно запросит подтверждение человека."
    ),
}

def utc_now() -> str:
    return datetime.now(UTC).isoformat()

def tool_error(
    code: str,
    message: str,
    status: str = "error",
) -> ToolError:
    return ToolError(
        status=status,
        code=code,
        message=message,
    )

@dataclass(frozen=True)
class ReportPreview:
    """точное содержимое файла, предложенного пользователю"""

    path: Path
    sha256: str
    content: bytes

def console_confirm(preview: ReportPreview) -> bool:
    """подтверждение человеком через терминал"""
    print("\nПодготовлен отчет:")
    print(f"Путь: {preview.path}")
    print(f"SHA-256: {preview.sha256}")
    print("\nСодержимое:")
    print(preview.content.decode("utf-8"))
    try:
        answer = input(
            "\nСохранить этот отчет? Введи «да» или «нет»: "
        )
    except (EOFError, OSError):
        return False
    return answer.strip().casefold() == "да"

@dataclass
class LoadedData:
    """снимок данных и результаты в пределах одного запуска"""
    dataset: AgentDataset
    source_sha256: str
    retrieval: dict[int, EvaluateRetrievalResult] = field(
        default_factory=dict,
    )
    generation: EvaluateGenerationResult | None = None
    comparison: CompareLabelsResult | None = None
    generation_log: list[dict] = field(
        default_factory=list,
    )
    elapsed_by_case: dict[str, float] = field(
        default_factory=dict,
    )

class AgentTools:
    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        settings: Settings,
        data_dir: Path | None = None,
        reports_dir: Path | None = None,
        registry: dict[str, str] | None = None,
        confirm: Callable[[ReportPreview], bool] | None = None,
    ):
        self._client = client
        self._settings = settings
        self._data_dir = (
            data_dir if data_dir is not None
            else DEFAULT_DATA_DIR
        ).resolve()
        self._reports_dir = (
            reports_dir if reports_dir is not None
            else DEFAULT_REPORTS_DIR
        ).resolve()
        self._registry = dict(
            DEFAULT_REGISTRY if registry is None
            else registry
        )
        self._confirm = confirm
        self._states: dict[str, LoadedData] = {}
        self._by_dataset: dict[str, str] = {}
        self.events: list[dict] = []
        self.confirmations: list[dict] = []

    def tool_definitions(self) -> list[dict]:
        """описания инструментов для OpenAI-совместимого API"""
        definitions = []
        for name, argument_model in ARGUMENT_MODELS.items():
            description = TOOL_DESCRIPTIONS[name]
            if name == "load_dataset":
                description += (
                    " Доступные dataset_id: "
                    + ", ".join(sorted(self._registry))
                    + "."
                )
            definitions.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description,
                        "parameters": (
                            argument_model.model_json_schema()
                        ),
                    },
                }
            )
        return definitions

    async def execute(
        self,
        name: str,
        raw_arguments: str,
    ) -> dict:
        """проверяет вызов, выполняет его и фиксирует результат"""
        started = perf_counter()
        outcome = None
        exception_type = None
        try:
            if name not in ARGUMENT_MODELS:
                outcome = tool_error(
                    "unknown_tool",
                    "Такого инструмента нет в разрешенном наборе.",
                )
            else:
                try:
                    arguments = (
                        ARGUMENT_MODELS[name].model_validate_json(
                            raw_arguments,
                        )
                    )
                except ValidationError:
                    outcome = tool_error(
                        "invalid_arguments",
                        "Параметры не соответствуют схеме инструмента.",
                    )
                else:
                    handlers = {
                        "load_dataset": self.load_dataset,
                        "evaluate_retrieval": self.evaluate_retrieval,
                        "evaluate_generation": self.evaluate_generation,
                        "compare_with_labels": self.compare_with_labels,
                        "save_report": self.save_report,
                    }
                    outcome = await handlers[name](arguments)
        except OSError as error:
            exception_type = type(error).__name__
            outcome = tool_error(
                "io_error",
                "Не удалось выполнить файловую операцию.",
            )
        except Exception as error:
            exception_type = type(error).__name__
            outcome = tool_error(
                "tool_internal_error",
                "Внутренняя ошибка инструмента.",
            )
        finally:
            if outcome is None:
                # Например, выполнение прервано пользователем.
                result = tool_error(
                    "interrupted",
                    "Выполнение инструмента прервано.",
                ).model_dump(mode="json")
            else:
                result = outcome.model_dump(mode="json")
            self.events.append(
                {
                    "index": len(self.events) + 1,
                    "at_utc": utc_now(),
                    "tool": name,
                    "arguments": raw_arguments,
                    "result": deepcopy(result),
                    "exception_type": exception_type,
                    "elapsed_seconds": round(
                        perf_counter() - started,
                        6,
                    ),
                }
            )
        return result

    def _loaded_result(
        self,
        data_id: str,
    ) -> LoadDatasetResult:
        dataset = self._states[data_id].dataset
        return LoadDatasetResult(
            dataset_id=dataset.dataset_id,
            data_id=data_id,
            case_count=len(dataset.cases),
            retrieval_cases=sum(
                case.retrieval_available
                for case in dataset.cases
            ),
            generation_cases=sum(
                case.generation_available
                for case in dataset.cases
            ),
            labelled_cases=sum(
                case.expected is not None
                for case in dataset.cases
            ),
            label_source=dataset.label_source,
        )
    async def load_dataset(
        self,
        arguments: LoadDatasetArgs,
    ) -> LoadDatasetResult | ToolError:
        dataset_id = arguments.dataset_id
        if dataset_id not in self._registry:
            return tool_error(
                "unknown_dataset",
                "Набор отсутствует в разрешенном реестре.",
            )
        if dataset_id in self._by_dataset:
            return self._loaded_result(
                self._by_dataset[dataset_id]
            )
        path = (
            self._data_dir / self._registry[dataset_id]
        ).resolve()
        if not path.is_relative_to(self._data_dir):
            return tool_error(
                "dataset_path_forbidden",
                "Файл находится вне разрешенной папки данных.",
            )
        if path.stat().st_size > MAX_DATASET_BYTES:
            return tool_error(
                "dataset_too_large",
                "Размер набора превышает лимит прототипа.",
                status="unavailable",
            )
        raw = path.read_bytes()
        if len(raw) > MAX_DATASET_BYTES:
            return tool_error(
                "dataset_too_large",
                "Размер набора превышает лимит прототипа.",
                status="unavailable",
            )
        try:
            dataset = AgentDataset.model_validate_json(
                raw.decode("utf-8-sig")
            )
        except (UnicodeError, ValidationError):
            return tool_error(
                "invalid_dataset",
                "Файл не соответствует схеме набора данных.",
            )
        if dataset.dataset_id != dataset_id:
            return tool_error(
                "dataset_id_mismatch",
                "Идентификатор внутри файла не совпадает с запросом.",
            )
        if len(dataset.cases) > MAX_CASES:
            return tool_error(
                "too_many_cases",
                f"В прототипе разрешено до {MAX_CASES} примеров.",
                status="unavailable",
            )
        data_id = f"data_{uuid4().hex}"
        self._states[data_id] = LoadedData(
            dataset=dataset,
            source_sha256=hashlib.sha256(raw).hexdigest(),
        )
        self._by_dataset[dataset_id] = data_id
        return self._loaded_result(data_id)
    async def evaluate_retrieval(
        self,
        arguments: EvaluateRetrievalArgs,
    ) -> EvaluateRetrievalResult | ToolError:
        state = self._states.get(arguments.data_id)
        if state is None:
            return tool_error(
                "unknown_data",
                "Сначала загрузи набор через load_dataset.",
            )
        if arguments.k in state.retrieval:
            return state.retrieval[arguments.k]
        rows = []
        skipped = []
        for case in state.dataset.cases:
            if not case.retrieval_available:
                skipped.append(case.id)
                continue
            metrics = metrics_at_k(
                relevant_ids=set(case.relevant_doc_ids),
                retrieved_ids=case.retrieved_doc_ids,
                k=arguments.k,
            )
            rows.append(
                RetrievalRow(
                    id=case.id,
                    metrics=metrics,
                )
            )
        if not rows:
            return tool_error(
                "retrieval_unavailable",
                "В наборе нет полных данных для оценки поиска.",
                status="unavailable",
            )
        result = EvaluateRetrievalResult(
            data_id=arguments.data_id,
            k=arguments.k,
            rows=rows,
            summary=aggregate_metrics(
                [
                    row.metrics.model_dump()
                    for row in rows
                ]
            ),
            skipped_case_ids=skipped,
        )
        state.retrieval[arguments.k] = result
        return result
    async def evaluate_generation(
        self,
        arguments: EvaluateGenerationArgs,
    ) -> EvaluateGenerationResult | ToolError:
        state = self._states.get(arguments.data_id)
        if state is None:
            return tool_error(
                "unknown_data",
                "Сначала загрузи набор через load_dataset.",
            )
        if state.generation is not None:
            return state.generation
        if not any(
            case.generation_available
            for case in state.dataset.cases
        ):
            return tool_error(
                "generation_unavailable",
                "В наборе нет полных данных для оценки ответов.",
                status="unavailable",
            )
        documents = {
            document.doc_id: document.text
            for document in state.dataset.documents
        }
        rows = []
        for case in state.dataset.cases:
            if not case.generation_available:
                rows.append(
                    GenerationRow(
                        id=case.id,
                        status="unavailable",
                        error_code="missing_generation_data",
                    )
                )
                continue
            # только эти поля получает LLM-оценщик
            # expected в запрос не включается
            request = EvaluationRequest(
                question=case.question,
                answer=case.answer,
                context=[
                    documents[doc_id]
                    for doc_id in case.retrieved_doc_ids
                ],
                reference_context=[
                    documents[doc_id]
                    for doc_id in case.reference_doc_ids
                ],
                temperature=0.0,
            )
            trace = LLMTrace()
            started = perf_counter()
            row = None
            try:
                result = await evaluate_answer(
                    request=request,
                    client=self._client,
                    settings=self._settings,
                    trace=trace,
                )
                result = EvaluationResult.model_validate(result)
                row = GenerationRow(
                    id=case.id,
                    status="ok",
                    result=result,
                )
            except (
                APIError,
                LLMResponseError,
                ValidationError,
            ) as error:
                if isinstance(error, APITimeoutError):
                    code = "llm_timeout"
                elif isinstance(error, APIConnectionError):
                    code = "llm_unavailable"
                elif isinstance(error, APIError):
                    code = "llm_api_error"
                else:
                    code = "invalid_llm_response"
                row = GenerationRow(
                    id=case.id,
                    status="error",
                    error_code=code,
                )
            finally:
                elapsed = round(
                    perf_counter() - started,
                    6,
                )
                state.elapsed_by_case[case.id] = elapsed
                state.generation_log.append(
                    {
                        "id": case.id,
                        "request": request.model_dump(mode="json"),
                        "status": (
                            row.status
                            if row is not None
                            else "not_completed"
                        ),
                        "elapsed_seconds": elapsed,
                        "trace": asdict(trace),
                    }
                )
            rows.append(row)
        successful = sum(
            row.status == "ok"
            for row in rows
        )
        if successful == len(rows):
            status = "ok"
        elif successful == 0:
            status = "error"
        else:
            status = "partial"
        state.generation = EvaluateGenerationResult(
            status=status,
            data_id=arguments.data_id,
            rows=rows,
        )
        return state.generation
    
    async def compare_with_labels(
        self,
        arguments: CompareLabelsArgs,
    ) -> CompareLabelsResult | ToolError:
        state = self._states.get(arguments.data_id)
        if state is None:
            return tool_error(
                "unknown_data",
                "Сначала загрузи набор через load_dataset.",
            )
        labelled = [
            case
            for case in state.dataset.cases
            if case.expected is not None
        ]
        if not labelled:
            return tool_error(
                "labels_unavailable",
                "В наборе отсутствуют ожидаемые оценки и теги.",
                status="unavailable",
            )
        if state.generation is None:
            return tool_error(
                "generation_required",
                "Сначала выполни evaluate_generation.",
                status="unavailable",
            )
        if state.comparison is not None:
            return state.comparison
        actual_by_id = {
            row.id: row
            for row in state.generation.rows
        }
        comparison_rows = []
        for case in labelled:
            actual = actual_by_id[case.id]
            result = actual.result

            score_matches = (
                result is not None
                and result.score == case.expected.score
            )
            tags_match = (
                result is not None
                and set(result.tags) == set(case.expected.tags)
            )
            comparison_rows.append(
                {
                    "id": case.id,
                    "expected": case.expected.model_dump(),
                    "status": actual.status,
                    "body": (
                        result.model_dump()
                        if result is not None
                        else None
                    ),
                    "score_matches": score_matches,
                    "tags_match": tags_match,
                    "full_match": score_matches and tags_match,
                    "elapsed_seconds": (
                        state.elapsed_by_case[case.id]
                    ),
                }
            )
        stats = summarize(comparison_rows)
        fields = (
            "total",
            "valid",
            "failures",
            "score_accuracy_valid",
            "tags_exact_match_valid",
            "full_match_all",
            "error_precision_valid",
            "error_recall_valid",
        )
        state.comparison = CompareLabelsResult(
            data_id=arguments.data_id,
            label_source=state.dataset.label_source,
            mismatched_case_ids=[
                row["id"]
                for row in comparison_rows
                if not row["full_match"]
            ],
            **{
                name: stats[name]
                for name in fields
            },
        )
        return state.comparison

    async def save_report(
        self,
        arguments: SaveReportArgs,
    ) -> SaveReportResult | ToolError:
        state = self._states.get(arguments.data_id)
        if state is None:
            return tool_error(
                "unknown_data",
                "Сначала загрузи набор через load_dataset.",
            )
        if not state.retrieval and state.generation is None:
            return tool_error(
                "no_results",
                "Сначала выполни хотя бы один вид оценки.",
                status="unavailable",
            )
        path = (
            self._reports_dir
            / f"report-{uuid4().hex}.json"
        ).resolve()
        if not path.is_relative_to(self._reports_dir):
            return tool_error(
                "report_path_forbidden",
                "Путь находится вне папки отчетов.",
            )
        report = {
            "schema_version": "agent-tools-report-v1",
            "created_at_utc": utc_now(),
            "data_id": arguments.data_id,
            "source_sha256": state.source_sha256,
            "dataset": state.dataset.model_dump(mode="json"),
            "judge_config": {
                "model": self._settings.model,
                "temperature": 0.0,
                "max_tokens": 512,
                "timeout_seconds": (
                    self._settings.timeout_seconds
                ),
                "prompt_sha256": hashlib.sha256(
                    SYSTEM_PROMPT.encode("utf-8")
                ).hexdigest(),
            },
            "results": {
                "retrieval": {
                    str(k): value.model_dump(mode="json")
                    for k, value in state.retrieval.items()
                },
                "generation": (
                    state.generation.model_dump(mode="json")
                    if state.generation is not None
                    else None
                ),
                "comparison": (
                    state.comparison.model_dump(mode="json")
                    if state.comparison is not None
                    else None
                ),
            },
            "generation_log": deepcopy(state.generation_log),
        }
        content = (
            json.dumps(
                report,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ) + "\n"
        ).encode("utf-8")
        digest = hashlib.sha256(content).hexdigest()
        preview = ReportPreview(
            path=path,
            sha256=digest,
            content=content,
        )
        approved = False
        reason = "confirmation_required"
        if self._confirm is not None:
            reason = "confirmation_denied"
            try:
                approved = self._confirm(preview) is True
            except Exception:
                reason = "confirmation_error"
        self.confirmations.append(
            {
                "at_utc": utc_now(),
                "data_id": arguments.data_id,
                "path": str(path),
                "sha256": digest,
                "approved": approved,
                "reason": "approved" if approved else reason,
            }
        )
        if not approved:
            return tool_error(
                reason,
                "Отчет не сохранен: подтверждение не получено.",
                status="denied",
            )
        self._reports_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        # повторная проверка пути после подтверждения
        if path.resolve() != path:
            return tool_error(
                "report_path_changed",
                "Путь записи изменился после подтверждения.",
            )
        # режим xb запрещает перезапись существующего файла
        with path.open("xb") as handle:
            handle.write(content)
        return SaveReportResult(
            data_id=arguments.data_id,
            report_path=str(path),
            sha256=digest,
        )
    def audit_snapshot(self) -> dict:
        """копия журнала для приложения, а не инструмент модели"""
        return deepcopy(
            {
                "tool_events": self.events,
                "confirmations": self.confirmations,
                "datasets": {
                    data_id: {
                        "dataset_id": state.dataset.dataset_id,
                        "source_sha256": state.source_sha256,
                        "generation_log": state.generation_log,
                    }
                    for data_id, state in self._states.items()
                },
            }
        )