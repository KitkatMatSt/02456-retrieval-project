import sys
from pathlib import Path

# Add project root directory to sys.path for direct script debugging
root_dir = Path(__file__).resolve().parents[2]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.data_utils.query import Query


def calculatePrecision(relevancies: list[bool], k: int = None) -> float:
    """
    Computes Precision@k for a single query.
    Precision@k = (Number of relevant docs in top-k) / k
    """
    if k is not None:
        relevancies = relevancies[:k] # why :k, within top-k

    denom = min(k, len(relevancies)) # why not k, consider if len(relevancies) < k 
    if denom == 0:
        return 0.0

    return sum(relevancies) / denom


def calculateRecall(relevancies: list[bool], query: Query, k: int = None) -> float:
    """
    Computes Recall@k for a single query.
    Recall@k = (Number of relevant docs in top-k) / (Total relevant docs in ground truth)
    """
    if k is not None:
        relevancies = relevancies[:k]

    # Get total ground-truth relevant documents R
    total_relevant = query.getNumberOfRelevantDocuments()
    if total_relevant == 0:
        return 0.0

    return sum(relevancies) / total_relevant


def calculateReciprocalRank(relevancies: list[bool], k: int = None) -> float:
    """
    Computes Reciprocal Rank (RR) for a single query.
    RR = 1 / rank of the first relevant document (1-indexed).
    Returns 0.0 if no relevant document appears in top-k.
    """
    if k is not None:
        relevancies = relevancies[:k]

    for rank, is_rel in enumerate(relevancies, start=1):
        if is_rel:
            return 1.0 / rank

    return 0.0


def Evaluate(relevancies: list[list[bool]], queries: list[Query], k: int = None) -> dict[str, float]:
    """
    Evaluates top-k retrieval results across a batch of queries.
    Returns mean values for Precision@k, Recall@k, and MRR.
    """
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


if __name__ == "__main__":
    # ---------------------------------------------------------
    # Minimal Debug Testbench for Retrieval Evaluation Metrics
    # ---------------------------------------------------------
    class DummyQuery:
        def __init__(self, query_id: str, num_relevant: int):
            self.query_id = query_id
            self.num_relevant = num_relevant

        def getNumberOfRelevantDocuments(self) -> int:
            return self.num_relevant

    print("=== Testing Retrieval Evaluation Metrics ===")

    # Setup two mock queries:
    # Query 0 has 2 ground-truth relevant passages
    # Query 1 has 3 ground-truth relevant passages
    queries = [
        DummyQuery("q_0", num_relevant=2),
        DummyQuery("q_1", num_relevant=3),
    ]

    # Relevancy lists of Top-5 retrieved results (True = Relevant, False = Irrelevant)
    # Query 0: 1st doc is irrelevant, 2nd is relevant, 3rd is irrelevant, 4th is relevant
    # Query 1: 1st doc is relevant, 2nd is irrelevant...
    relevancies = [
        [False, True, False, True, False],  # q_0: first hit at rank 2
        [True, False, False, False, False], # q_1: first hit at rank 1
    ]

    # 1. Step-by-step query 0 inspection
    p_q0 = calculatePrecision(relevancies[0], k=3)
    r_q0 = calculateRecall(relevancies[0], queries[0], k=3)
    rr_q0 = calculateReciprocalRank(relevancies[0], k=3)
    print(f"Query 0 @ k=3 -> Precision: {p_q0:.4f}, Recall: {r_q0:.4f}, RR: {rr_q0:.4f}")

    # 2. Batch evaluation across all queries at k=5
    results_k5 = Evaluate(relevancies, queries, k=5)
    print("\n--- Benchmark Summary (k=5) ---")
    for metric, score in results_k5.items():
        print(f"{metric.upper()}@5: {score:.4f}")

    # 3. Batch evaluation across all queries at k=1
    results_k1 = Evaluate(relevancies, queries, k=1)
    print("\n--- Benchmark Summary (k=1) ---")
    for metric, score in results_k1.items():
        print(f"{metric.upper()}@1: {score:.4f}")