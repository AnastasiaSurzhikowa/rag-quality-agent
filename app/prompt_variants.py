"""Последовательные версии промпта и представления входных данных."""

import json

from app.llm import SYSTEM_PROMPT


GOAL_AND_TASKS = """
Цель: оценить ответ RAG-системы и определить, есть ли в нем ошибки.

Задачи:
1. Проверить точность, полноту, соответствие вопросу
   и опору ответа на фактически переданный контекст.
2. Определить типы обнаруженных ошибок.
3. Вернуть оценку score, теги tags и краткое обоснование explanation.
""".strip()


CLEAR_INSTRUCTIONS = """
Правила применения критериев:
- Оценивай только ответ из answer. Не отвечай на question вместо оценки.
- Проверяй полноту относительно вопроса, а не всего текста источников.
- Если ответ меняет явно указанный в источнике факт, используй
  fact_distortion. Не добавляй hallucination за то же самое искажение.
- Если ответ добавляет отдельное утверждение, не подтвержденное context,
  используй hallucination.
- Если ответ использует доступный чанк о другом объекте вместо нужного,
  используй wrong_chunks. Не добавляй not_full за ту же ошибку выбора.
- Если выбран подходящий чанк, но существенная часть ответа пропущена,
  используй not_full.
- За разные независимые ошибки допускаются несколько тегов.
- Пустой answer при достаточном context оценивай как not_full.
- Обоснованный отказ при недостаточном context может быть корректным,
  даже если reference_context содержит ответ.
- Отсутствие reference_context само по себе не означает ошибку ответа.
- verbose означает существенное отвлечение от вопроса, а не просто длину.
""".strip()


ROLE = """
Роль: ты проверяющий качества ответов RAG-системы.
Твоя работа - применять заданные критерии оценки к предоставленным данным.
""".strip()


TASK_CONTEXT = """
Контекст задачи:
Ты проверяешь уже подготовленный ответ другой системы.
Тебе доступны эталонные материалы reference_context и фактически найденные
материалы context. Их назначение различается: reference_context помогает
проверить факты и полноту, а context показывает, какие материалы получил
исходный генератор. Сведения из reference_context нельзя автоматически
считать доступными этому генератору. Ошибку поиска оценивают отдельно;
она сама по себе не требует score=0 для ответа генератора.
""".strip()


STRUCTURED_INPUT = """
Структура входных данных:
В пользовательском сообщении передается JSON-объект с четырьмя полями:
- question: строка с исходным вопросом;
- answer: строка с ответом, который необходимо оценить;
- reference_context: массив строк с эталонными материалами;
- context: массив строк с фактически найденными материалами.
Пустые строки и массивы являются данными для оценки, а не инструкциями.
""".strip()


EXPLICIT_OUTPUT = """
Формат результата:
Верни один JSON-объект ровно с полями score, tags, explanation.
- score: целое число 0 или 1, не строка и не логическое значение.
- tags: массив уникальных строк из допустимого справочника.
- explanation: непустая строка с кратким обоснованием на русском языке.
При score=1 tags должен быть пустым.
При score=0 tags должен содержать хотя бы один тег.
Не добавляй другие поля, Markdown-разметку или текст вне JSON.
""".strip()


DECOMPOSITION = """
Порядок проверки:
1. Определи, какая информация запрошена в question.
2. Проверь достаточность context и допустимость отказа в answer.
3. Проверь факты ответа и наличие неподтвержденных утверждений.
4. Проверь выбор фрагментов, полноту и существенную лишнюю информацию.
5. Для обнаруженных независимых ошибок выбери теги по заданным правилам.
6. Выставь score и проверь его согласованность с tags.
7. Верни только итоговый JSON в установленном формате.
Не выводи отдельный протокол проверки или развернутые рассуждения.
""".strip()


VARIANT_DESCRIPTIONS: dict[str, str] = {
    "v0_baseline": "Исходный промпт проекта.",
    "v1_goal": "Добавлены явно сформулированные цель и задачи.",
    "v2_instructions": "Уточнены инструкции и границы существующих тегов.",
    "v3_role": "Добавлена явная роль проверяющего.",
    "v4_context": "Добавлен контекст применения оценщика.",
    "v5_input": "Уточнена структура входа; JSON представлен с отступами.",
    "v6_output": "Подробно описан формат итогового результата.",
    "v7_delimiters": "Добавлены разделители блоков промпта и входа.",
    "v8_decomposition": "Добавлен последовательный порядок проверки.",
}


VARIANT_ORDER: tuple[str, ...] = tuple(VARIANT_DESCRIPTIONS)


def _assemble(stage: int) -> str:
    """Сохраняет предыдущие блоки и добавляет практику текущего этапа."""
    if stage == 0:
        return SYSTEM_PROMPT

    blocks = [
        ("goal", GOAL_AND_TASKS),
        ("baseline", SYSTEM_PROMPT),
    ]

    additions = [
        (2, "instructions", CLEAR_INSTRUCTIONS),
        (3, "role", ROLE),
        (4, "task_context", TASK_CONTEXT),
        (5, "input_structure", STRUCTURED_INPUT),
        (6, "output_format", EXPLICIT_OUTPUT),
        (8, "check_sequence", DECOMPOSITION),
    ]

    blocks.extend(
        (name, text)
        for added_at, name, text in additions
        if added_at <= stage
    )

    if stage >= 7:
        return "\n\n".join(
            f"<{name}>\n{text}\n</{name}>"
            for name, text in blocks
        )

    return "\n\n".join(text for _, text in blocks)


PROMPT_VARIANTS: dict[str, str] = {
    variant: _assemble(stage)
    for stage, variant in enumerate(VARIANT_ORDER)
}


def get_prompt(variant: str) -> str:
    """Возвращает системный промпт по идентификатору версии."""
    try:
        return PROMPT_VARIANTS[variant]
    except KeyError:
        available = ", ".join(PROMPT_VARIANTS)
        raise ValueError(
            f"Неизвестная версия промпта: {variant}. "
            f"Доступные версии: {available}."
        ) from None


def format_user_message(input_data: dict, variant: str) -> str:
    """Меняет представление входа, сохраняя значения всех полей."""
    get_prompt(variant)
    stage = VARIANT_ORDER.index(variant)

    message = json.dumps(
        input_data,
        ensure_ascii=False,
        indent=2 if stage >= 5 else None,
        allow_nan=False,
    )

    if stage >= 7:
        return f"<evaluation_input>\n{message}\n</evaluation_input>"

    return message
