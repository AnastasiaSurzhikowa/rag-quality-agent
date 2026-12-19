"""метрики поиска с бинарной релевантностью"""
from statistics import mean

def metrics_at_k(
    relevant_ids: set[str],
    retrieved_ids: list[str],
    k: int,
) -> dict[str, float | None]:
    """рассчитывает Precision, Recall, RR и AP для одного запроса"""
    if type(k) is not int or k < 1:
        raise ValueError("k должен быть положительным целым числом.")
    if len(retrieved_ids) != len(set(retrieved_ids)):
        raise ValueError("В выдаче не должно быть повторных документов.")
    top_ids = retrieved_ids[:k]
    hits = 0
    reciprocal_rank = 0.0
    precision_sum = 0.0
    for rank, doc_id in enumerate(top_ids, start=1):
        if doc_id not in relevant_ids:
            continue
        hits += 1
        precision_sum += hits / rank

        if reciprocal_rank == 0.0:
            reciprocal_rank = 1 / rank
    relevant_count = len(relevant_ids)
    return {
        "precision_at_k": hits / k,
        "recall_at_k": (
            hits / relevant_count
            if relevant_count
            else None
        ),
        "rr_at_k": reciprocal_rank,
        "ap_at_k": (
            precision_sum / min(k, relevant_count)
            if relevant_count
            else None
        ),
    }

def aggregate_metrics(
    rows: list[dict[str, float | None]],
) -> dict[str, float | None]:
    """усредняет метрики по запросам, пропуская неопределенные значения"""
    if not rows:
        raise ValueError("Нельзя усреднить пустой список результатов.")
    fields = {
        "precision_at_k": "precision_at_k",
        "recall_at_k": "recall_at_k",
        "mrr_at_k": "rr_at_k",
        "map_at_k": "ap_at_k",
    }
    summary = {}
    for output_name, input_name in fields.items():
        values = [
            row[input_name]
            for row in rows
            if row[input_name] is not None
        ]
        summary[output_name] = mean(values) if values else None
    return summary