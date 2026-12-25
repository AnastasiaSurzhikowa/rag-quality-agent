"""проверка цикла Function Calling на текущем подключении к LLM"""
import argparse
import asyncio
import csv
import json
from pathlib import Path
from typing import Literal
from openai import APIError
from pydantic import BaseModel, ConfigDict, Field
from app.config import get_settings
from app.llm import create_llm_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent

class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

class DatasetInfoArguments(StrictModel):
    dataset_id: Literal["retriever-evaluation"]

class DatasetInfoResult(StrictModel):
    dataset_id: Literal["retriever-evaluation"]
    documents: int = Field(gt=0)
    queries: int = Field(gt=0)
    qrels_rows: int = Field(gt=0)

def get_dataset_info(
    arguments: DatasetInfoArguments,
) -> DatasetInfoResult:
    """Читает сведения о существующем наборе задания №6."""
    dataset_dir = (
        PROJECT_ROOT
        / "datasets"
        / arguments.dataset_id
    )
    documents = json.loads(
        (dataset_dir / "corpus.json").read_text(
            encoding="utf-8-sig",
        )
    )
    with (dataset_dir / "queries.tsv").open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        queries = list(
            csv.DictReader(handle, delimiter="\t")
        )
    with (dataset_dir / "qrels.tsv").open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        qrels_rows = sum(
            1
            for row in csv.reader(handle, delimiter="\t")
            if row
        )
    return DatasetInfoResult(
        dataset_id=arguments.dataset_id,
        documents=len(documents),
        queries=len(queries),
        qrels_rows=qrels_rows,
    )

def get_choice(response):
    if not response.choices:
        raise RuntimeError(
            "Модель не вернула вариантов ответа."
        )
    choice = response.choices[0]
    if choice.finish_reason == "length":
        raise RuntimeError(
            "Ответ оборвался по лимиту токенов."
        )
    if getattr(choice.message, "refusal", None):
        raise RuntimeError(
            "Модель отказалась выполнять запрос."
        )
    return choice

async def run_check(model_override: str | None) -> None:
    settings = get_settings()
    if model_override is not None:
        settings = settings.model_copy(
            update={"model": model_override}
        )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_dataset_info",
                "description": (
                    "Читает число документов, вопросов и строк "
                    "qrels в разрешенном локальном наборе. "
                    "Используй этот инструмент для получения "
                    "фактических сведений о наборе."
                ),
                "parameters": (
                    DatasetInfoArguments.model_json_schema()
                ),
            },
        }
    ]
    messages = [
        {
            "role": "system",
            "content": (
                "Ты проверяешь подключение инструментов. "
                "Для сведений о наборе вызывай get_dataset_info. "
                "После получения результата кратко сообщи "
                "число документов, вопросов и строк qrels."
            ),
        },
        {
            "role": "user",
            "content": (
                "Узнай через инструмент, сколько документов, "
                "вопросов и строк qrels находится в наборе "
                "retriever-evaluation."
            ),
        },
    ]
    print(f"Модель: {settings.model}")
    async with create_llm_client(settings) as client:
        response = await client.chat.completions.create(
            model=settings.model,
            temperature=0.0,
            max_tokens=512,
            stream=False,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        choice = get_choice(response)
        message = choice.message
        calls = message.tool_calls or []
        if len(calls) != 1:
            raise RuntimeError(
                "Ожидался один вызов инструмента, "
                f"получено: {len(calls)}."
            )
        call = calls[0]
        if (
            call.type != "function"
            or call.function.name != "get_dataset_info"
        ):
            raise RuntimeError(
                "Модель выбрала неизвестный инструмент."
            )
        arguments = (
            DatasetInfoArguments.model_validate_json(
                call.function.arguments
            )
        )
        print(f"TOOL_CALL: {call.function.name}")
        print(
            "ARGUMENTS:",
            arguments.model_dump_json(),
        )
        result = get_dataset_info(arguments)
        print(
            "TOOL_RESULT:",
            result.model_dump_json(),
        )
        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    call.model_dump(exclude_none=True)
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "content": result.model_dump_json(),
            }
        )
        final_response = (
            await client.chat.completions.create(
                model=settings.model,
                temperature=0.0,
                max_tokens=256,
                stream=False,
                messages=messages,
                tools=tools,
                tool_choice="none",
            )
        )
        final_choice = get_choice(final_response)
        final_message = final_choice.message
        if (
            final_choice.finish_reason != "stop"
            or final_message.tool_calls
            or not final_message.content
            or not final_message.content.strip()
        ):
            raise RuntimeError(
                "После результата инструмента "
                "не получен завершенный текстовый ответ."
            )
        print(
            "FINAL_RESPONSE:",
            final_message.content.strip(),
        )
        print("FUNCTION_CALLING_CYCLE_OK")

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
    )
    parser.add_argument(
        "--model",
        help="Имя модели; по умолчанию используется .env.",
    )
    args = parser.parse_args()
    model_override = (
        args.model.strip()
        if args.model is not None
        else None
    )
    if model_override == "":
        parser.error(
            "Название модели не должно быть пустым."
        )
    try:
        asyncio.run(run_check(model_override))
    except APIError as error:
        raise SystemExit(
            f"Ошибка API ({type(error).__name__}): "
            f"{error.message}"
        ) from None
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(
            f"Проверка не пройдена: {error}"
        ) from None

if __name__ == "__main__":
    main()