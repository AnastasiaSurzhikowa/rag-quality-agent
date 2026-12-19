"""подготовка фиксированного набора оценки ретривера"""
import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# для каждой группы заранее указан релевантный документ
QUERY_GROUPS = {
    "library_hours": [
        "В какие часы библиотека «Маяк» открыта по будням?",
        "Когда библиотека «Маяк» открывается и закрывается по субботам?",
        "Работает ли библиотека «Маяк» в воскресенье?",
        "«Маяк»: до которого часа можно почитать в субботу?",
        "Какой режим работы у библиотеки «Маяк» с понедельника по пятницу?",
        "Можно ли посетить библиотеку «Маяк» в субботу в 17:00?",
    ],
    "library_registration": [
        "Какой документ нужен для регистрации в библиотеке «Маяк»?",
        "Сколько стоит читательский билет библиотеки «Маяк»?",
        "Нужен ли паспорт для записи в библиотеку «Маяк»?",
        "Платное ли оформление читательского билета в библиотеке «Маяк»?",
        "Как записаться читателем в библиотеку «Маяк»?",
        "«Маяк»: что предъявить при оформлении читательского билета?",
    ],
    "pool_hours": [
        "В какие часы работает бассейн «Волна»?",
        "До какого времени разрешен вход в бассейн «Волна»?",
        "Работает ли бассейн «Волна» по выходным?",
        "Можно ли впервые войти в бассейн «Волна» в 21:30?",
        "Во сколько утром открывается бассейн «Волна»?",
        "«Волна»: до которого часа пускают посетителей?",
    ],
    "pool_price": [
        "Сколько стоит разовое посещение бассейна «Волна»?",
        "Какова стоимость абонемента на восемь посещений бассейна «Волна»?",
        "Какие цены на разовое посещение и абонемент у бассейна «Волна»?",
        "Бассейн «Волна»: что можно купить за 2400 рублей?",
        "Есть ли в бассейне «Волна» абонемент на восемь посещений?",
        "Сколько денег нужно заплатить за один визит в бассейн «Волна»?",
    ],
    "museum_hours": [
        "В какие часы открыт музей «Орбита»?",
        "Работает ли музей «Орбита» в понедельник?",
        "Во сколько закрывается музей «Орбита» в воскресенье?",
        "В какой день недели музей «Орбита» закрыт?",
        "Когда начинается прием посетителей в музее «Орбита» во вторник?",
        "Можно ли посетить музей «Орбита» в понедельник днем?",
    ],
    "museum_price": [
        "Сколько стоит взрослый билет в музей «Орбита»?",
        "Нужно ли покупать билет в музей «Орбита» ребенку шести лет?",
        "Для каких детей вход в музей «Орбита» бесплатный?",
        "Музей «Орбита»: сколько заплатит взрослый посетитель?",
        "Бесплатно ли проходят в музей «Орбита» дети младше семи лет?",
        "Каковы условия бесплатного посещения музея «Орбита» детьми?",
    ],
    "repair_hours": [
        "В какие часы мастерская «Контакт» работает по будням?",
        "Когда открыта мастерская «Контакт» по субботам?",
        "Работает ли мастерская «Контакт» в воскресенье?",
        "Во сколько закрывается мастерская «Контакт» в субботу?",
        "Можно ли обратиться в мастерскую «Контакт» в субботу в 16:00?",
        "До какого времени мастерская «Контакт» принимает клиентов в пятницу?",
    ],
    "repair_warranty": [
        "Какой срок гарантии на ремонт в мастерской «Контакт»?",
        "Что нужно предъявить для обращения по гарантии в мастерскую «Контакт»?",
        "Нужна ли квитанция при гарантийном обращении в мастерскую «Контакт»?",
        "Мастерская «Контакт»: действует ли гарантия через 60 дней после ремонта?",
        "Какие условия гарантийного обращения установлены мастерской «Контакт»?",
        "На сколько дней мастерская «Контакт» предоставляет гарантию?",
    ],
}

# В этих вопросах для полного ответа нужны два разных чанка.
MULTI_DOCUMENT_QUERIES = [
    (
        "Во сколько библиотека «Маяк» открыта по субботам "
        "и какой документ нужен для регистрации?",
        ["library_hours", "library_registration"],
    ),
    (
        "До какого времени разрешен вход в бассейн «Волна» "
        "и сколько стоит разовое посещение?",
        ["pool_hours", "pool_price"],
    ),
]

def main() -> None:
    source_path = PROJECT_ROOT / "datasets" / "retriever_demo.json"
    source = json.loads(source_path.read_text(encoding="utf-8-sig"))
    documents = source["documents"]
    document_ids = [document["doc_id"] for document in documents]
    if len(document_ids) != len(set(document_ids)):
        raise ValueError("В корпусе повторяются идентификаторы документов.")
    if set(document_ids) != set(QUERY_GROUPS):
        raise ValueError("Корпус не соответствует подготовленной разметке.")
    queries = []
    for doc_id, questions in QUERY_GROUPS.items():
        for question in questions:
            queries.append({
                "query_id": f"q{len(queries) + 1:03d}",
                "question": question,
                "relevant_doc_ids": {doc_id},
            })
    for question, relevant_ids in MULTI_DOCUMENT_QUERIES:
        queries.append({
            "query_id": f"q{len(queries) + 1:03d}",
            "question": question,
            "relevant_doc_ids": set(relevant_ids),
        })
    if len(queries) != 50:
        raise ValueError("В наборе должно быть ровно 50 вопросов.")
    output_dir = PROJECT_ROOT / "datasets" / "retriever-evaluation"
    # существующий набор не перезаписываем
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "corpus.json").write_text(
        json.dumps(documents, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "queries.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(
            handle, delimiter="\t", lineterminator="\n"
        )
        writer.writerow(["query_id", "question"])
        for query in queries:
            writer.writerow([
                query["query_id"],
                query["question"],
            ])
    with (output_dir / "qrels.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(
            handle, delimiter="\t", lineterminator="\n"
        )
        for query in queries:
            for doc_id in document_ids:
                relevance = int(doc_id in query["relevant_doc_ids"])
                writer.writerow([
                    query["query_id"],
                    0,
                    doc_id,
                    relevance,
                ])
    positive_pairs = sum(
        len(query["relevant_doc_ids"])
        for query in queries
    )
    print(f"Документов: {len(documents)}")
    print(f"Вопросов: {len(queries)}")
    print(f"Строк Qrels: {len(queries) * len(documents)}")
    print(f"Релевантных пар вопрос-документ: {positive_pairs}")
    print(f"Набор сохранен: {output_dir}")

if __name__ == "__main__":
    main()