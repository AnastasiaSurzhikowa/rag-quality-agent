"""лексический поиск по небольшой коллекции текстов с помощью BM25"""
import math
import re
from collections import Counter
from dataclasses import dataclass

@dataclass(frozen=True)
class Document:
    """документ или чанк в поисковом корпусе"""
    doc_id: str
    text: str

@dataclass(frozen=True)
class SearchHit:
    """один результат поиска"""

    doc_id: str
    text: str
    score: float

def tokenize(text: str) -> list[str]:
    """приводит текст к нижнему регистру и выделяет слова и числа"""
    normalized = text.lower().replace("ё", "е")
    return re.findall(r"[^\W_]+", normalized)

class BM25Retriever:
    """поиск BM25 без внешнего сервера и модели эмбеддингов"""
    def __init__(self, documents: list[Document]) -> None:
        if not documents:
            raise ValueError("Поисковый корпус не должен быть пустым.")
        ids = [document.doc_id for document in documents]
        if any(not doc_id.strip() for doc_id in ids):
            raise ValueError("Идентификаторы документов не должны быть пустыми.")
        if len(ids) != len(set(ids)):
            raise ValueError("Идентификаторы документов должны быть уникальными.")

        self._documents = tuple(documents)
        self._term_counts = [
            Counter(tokenize(document.text))
            for document in self._documents
        ]
        self._lengths = [
            sum(counts.values())
            for counts in self._term_counts
        ]
        if any(length == 0 for length in self._lengths):
            raise ValueError("Каждый документ должен содержать слова или числа.")
        self._document_count = len(self._documents)
        self._average_length = (
            sum(self._lengths) / self._document_count
        )
        # в скольких документах встречается каждое слово
        self._document_frequency = Counter(
            term
            for counts in self._term_counts
            for term in counts
        )
        self._k1 = 1.5
        self._b = 0.75

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        """возвращает до top_k документов с положительным баллом BM25"""
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k должен быть положительным целым числом.")
        # повтор одного слова в вопросе не увеличивает его вес
        query_terms = sorted(set(tokenize(query)))
        if not query_terms:
            return []
        hits = []
        for document, counts, length in zip(
            self._documents,
            self._term_counts,
            self._lengths,
        ):
            score = 0.0
            for term in query_terms:
                frequency = counts.get(term, 0)
                if frequency == 0:
                    continue
                document_frequency = self._document_frequency[term]
                # положительный вариант IDF для BM25
                idf = math.log1p(
                    (
                        self._document_count
                        - document_frequency
                        + 0.5
                    )
                    / (document_frequency + 0.5)
                )
                length_normalization = (
                    1
                    - self._b
                    + self._b * length / self._average_length
                )
                score += (
                    idf
                    * frequency
                    * (self._k1 + 1)
                    / (
                        frequency
                        + self._k1 * length_normalization
                    )
                )
            if score > 0:
                hits.append(
                    SearchHit(
                        doc_id=document.doc_id,
                        text=document.text,
                        score=score,
                    )
                )
        # при равных баллах сохраняется порядок документов в корпусе
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:top_k]