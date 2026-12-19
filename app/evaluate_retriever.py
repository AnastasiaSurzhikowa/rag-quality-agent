"""оценка BM25 по фиксированным вопросам и qrels"""
import argparse
import csv
import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from app.retrieval_metrics import aggregate_metrics, metrics_at_k
from app.retriever import BM25Retriever, Document

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "datasets" / "retriever-evaluation"

def file_sha256(path: Path) -> str:
    """контрольная сумма точного содержимого файла"""
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_data():
    documents = [
        Document(**item)
        for item in json.loads(
            (DATASET_DIR / "corpus.json").read_text(encoding="utf-8")
        )
    ]
    document_ids = [document.doc_id for document in documents]
    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Повторяются идентификаторы документов.")
    with (DATASET_DIR / "queries.tsv").open(
        encoding="utf-8", newline=""
    ) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != ["query_id", "question"]:
            raise ValueError("Неверные столбцы queries.tsv.")
        queries = list(reader)
    if not queries:
        raise ValueError("Набор вопросов пуст.")
    if any(
        not query.get("query_id")
        or not query.get("question")
        for query in queries
    ):
        raise ValueError("У каждого вопроса нужны идентификатор и текст.")
    query_ids = [query["query_id"] for query in queries]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Повторяются идентификаторы вопросов.")
    labels = {}
    with (DATASET_DIR / "qrels.tsv").open(
        encoding="utf-8", newline=""
    ) as handle:
        for line in csv.reader(handle, delimiter="\t"):
            if len(line) != 4:
                raise ValueError("В каждой строке Qrels нужны четыре поля.")
            query_id, iteration, doc_id, relevance = line
            if iteration != "0" or relevance not in {"0", "1"}:
                raise ValueError("Ожидается бинарная разметка с iteration=0.")
            pair = (query_id, doc_id)
            if pair in labels:
                raise ValueError(f"Повторная разметка пары: {pair}")
            labels[pair] = int(relevance)
    expected_pairs = {
        (query_id, doc_id)
        for query_id in query_ids
        for doc_id in document_ids
    }
    if set(labels) != expected_pairs:
        raise ValueError(
            "Qrels должен содержать ровно все пары вопрос-документ "
            "из текущего набора."
        )
    relevant_by_query = {
        query_id: {
            doc_id
            for doc_id in document_ids
            if labels[(query_id, doc_id)] == 1
        }
        for query_id in query_ids
    }
    if any(not ids for ids in relevant_by_query.values()):
        raise ValueError(
            "В основном наборе у каждого вопроса должен быть "
            "хотя бы один релевантный документ."
        )
    return documents, queries, relevant_by_query

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k должен быть положительным.")
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"Папка уже существует, результаты не перезаписаны: {output_dir}"
        )
    documents, queries, relevant_by_query = load_data()
    retriever = BM25Retriever(documents)
    rows = []
    for query in queries:
        query_id = query["query_id"]
        relevant_ids = relevant_by_query[query_id]
        # в поиск передается только текст вопроса, без разметки
        hits = retriever.search(query["question"], top_k=args.k)
        metrics = metrics_at_k(
            relevant_ids=relevant_ids,
            retrieved_ids=[hit.doc_id for hit in hits],
            k=args.k,
        )
        rows.append({
            "query_id": query_id,
            "question": query["question"],
            "relevant_doc_ids": sorted(relevant_ids),
            "retrieved": [
                {
                    "doc_id": hit.doc_id,
                    "rank": rank,
                    "score": hit.score,
                }
                for rank, hit in enumerate(hits, start=1)
            ],
            "metrics": metrics,
        })
    summary = aggregate_metrics([
        row["metrics"]
        for row in rows
    ])
    data_files = ["corpus.json", "queries.tsv", "qrels.tsv"]
    source_files = [
        "app/retriever.py",
        "app/retrieval_metrics.py",
        "app/evaluate_retriever.py",
    ]
    run = {
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "metadata": {
            "algorithm": "BM25",
            "python_version": platform.python_version(),
            "top_k": args.k,
            "bm25_parameters": {
                "k1": retriever._k1,
                "b": retriever._b,
            },
            "document_count": len(documents),
            "query_count": len(queries),
            "judged_pairs": len(documents) * len(queries),
            "precision_denominator": "k",
            "ap_denominator": "min(k, relevant_count)",
            "data_sha256": {
                name: file_sha256(DATASET_DIR / name)
                for name in data_files
            },
            "source_sha256": {
                name: file_sha256(PROJECT_ROOT / name)
                for name in source_files
            },
        },
        "summary": summary,
        "rows": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "run.json").write_text(
        json.dumps(
            run,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "run.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(
            handle, delimiter="\t", lineterminator="\n"
        )
        for row in rows:
            for hit in row["retrieved"]:
                writer.writerow([
                    row["query_id"],
                    "Q0",
                    hit["doc_id"],
                    hit["rank"],
                    format(hit["score"], ".17g"),
                    f"bm25_k{args.k}",
                ])
    metric_fields = [
        "precision_at_k",
        "recall_at_k",
        "rr_at_k",
        "ap_at_k",
    ]
    with (output_dir / "per_query.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["query_id", *metric_fields],
            delimiter=";",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "query_id": row["query_id"],
                **row["metrics"],
            })
    print(f"Документов: {len(documents)}")
    print(f"Обработано вопросов: {len(rows)}")
    print(f"k: {args.k}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Результаты: {output_dir}")

if __name__ == "__main__":
    main()