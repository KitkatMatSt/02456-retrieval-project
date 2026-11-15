from src.data_utils.query import Query


def calculatePrecision(relevancies: list[bool], k: int = None) -> float:
    if k is not None:
        relevancies = relevancies[:k]  # why :k, within top-k

    denom = min(k, len(relevancies)) if k is not None else len(relevancies)  # why not k, consider if len(relevancies) < k
    if denom == 0:
        return 0.0

    return sum(relevancies) / denom


def calculateRecall(relevancies: list[bool], query: Query, k: int = None) -> float:
    if k is not None:
        relevancies = relevancies[:k]

    total_relevant = query.getNumberOfRelevantDocuments()
    if total_relevant == 0:
        return 0.0

    return sum(relevancies) / total_relevant


def calculateReciprocalRank(relevancies: list[bool], k: int = None) -> float:
    if k is not None:
        relevancies = relevancies[:k]

    for rank, is_rel in enumerate(relevancies, start=1):
        if is_rel:
            return 1.0 / rank

    return 0.0


def Evaluate(relevancies: list[list[bool]], queries: list[Query], k: int = None) -> dict[str, float]:
    assert len(relevancies) == len(queries), (
        "The number of relevancy lists must match the number of queries."
    )

    n_queries = len(queries)
    if n_queries == 0:
        return {"precision": 0.0, "recall": 0.0, "mrr": 0.0}

    total_precision = 0.0
    total_recall = 0.0
    total_rr = 0.0

    for i in range(n_queries):
        total_precision += calculatePrecision(relevancies[i], k=k)
        total_recall += calculateRecall(relevancies[i], queries[i], k=k)
        total_rr += calculateReciprocalRank(relevancies[i], k=k)

    return {
        "precision": total_precision / n_queries,
        "recall": total_recall / n_queries,
        "mrr": total_rr / n_queries,
    }