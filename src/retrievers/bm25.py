import math
import sys
from pathlib import Path
import numpy as np
from scipy.sparse import lil_matrix


# Ensure project root is accessible when running directly
root_dir = Path(__file__).resolve().parents[2]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.data_utils.document import Document 
from src.retrievers.tf_idf import TFIDF



class BM25(TFIDF):
    """
    Okapi BM25 Retriever extending the TFIDF base model with term frequency saturation
    and document length normalization.
    """

    def __init__(
        self,
        documents: list[dict] = None,
        index_path: str = None,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b

        super().__init__(documents, index_path)

        # Precompute the BM25 sparse representation matrix
        self.bm25_matrix = self.GetDocumentsBM25Vectors()

    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Overrides TF-IDF's IDF with BM25 smoothing:
        IDF(q_i) = log((N + 1) / (n_{q_i} + 0.5))
        """
        N = len(self.index.GetDocuments())
        doc_frequencies = self.GetDocumentFrequencies()
        return {
            q_i: math.log((N + 1.0) / (n_qi + 0.5))
            for q_i, n_qi in doc_frequencies.items()
        }

    def GetDocumentLengths(self):
        """
        Computes individual document lengths |D_j| and average length D_avg.
        """
        documents = self.index.GetDocuments()
        document_lengths = {}
        total_length = 0

        for D_j in documents:
            length = len(self.PreprocessText(D_j.GetText()))
            document_lengths[D_j] = length
            total_length += length

        D_avg = total_length / len(documents) if documents else 0.0
        return document_lengths, D_avg

    def GetDocumentsBM25Vectors(self):
        """
        Constructs an N x |V| sparse matrix (float32) where:
        TF_BM25(q_i, D_j) = f_ij * (k1 + 1) / (f_ij + k1 * (1 - b + b * |D_j| / D_avg))
        Matrix entry = TF_BM25(q_i, D_j) * IDF_BM25(q_i)
        """
        self.term_to_index = {
            q_i: col_idx
            for col_idx, q_i in enumerate(sorted(self.corpus_vocabulary))
        }

        documents = self.index.GetDocuments()
        N = len(documents)
        vocab_size = len(self.corpus_vocabulary)
        # float32 avoids unnecessary 2x memory inflation
        bm25_matrix = lil_matrix((N, vocab_size), dtype=np.float32)

        document_lengths, D_avg = self.GetDocumentLengths()

        for j, D_j in enumerate(documents):
            term_counts = self.GetDocumentTermCounts(D_j)
            if not term_counts:
                continue

            doc_len = document_lengths[D_j]
            # 1.0 - b + b * (doc_len / D_avg)
            len_norm = (
                1.0 - self.b + self.b * (doc_len / D_avg) if D_avg > 0 else 1.0
            )

            for q_i, f_ij in term_counts.items():
                if q_i in self.term_to_index:
                    col_idx = self.term_to_index[q_i]
                    tf_bm25 = (f_ij * (self.k1 + 1.0)) / (f_ij + self.k1 * len_norm)
                    bm25_matrix[j, col_idx] = tf_bm25 * self.idf.get(q_i, 0.0)

        return bm25_matrix.tocsr()

#@time_func
    def CalculateScores(self, queries: list[str]):
        """
        Score(Q, D_j) = Q * (M_BM25)^T via sparse dot product.
        """
        query_vectors = self.QueryToVector(queries)
        scores = query_vectors.dot(self.bm25_matrix.T).toarray()
        return scores

"""
if __name__ == "__main__":
    # Minimal Debug Testbench
    class DummyDoc:
        def __init__(self, doc_id: str, text: str):
            self.id = doc_id
            self.text = text

        def GetText(self) -> str:
            return self.text

    class DummyIndex:
        def __init__(self, docs: list[DummyDoc]):
            self.docs = docs

        def GetDocuments(self) -> list[DummyDoc]:
            return self.docs

    print("=== Testing Integrated BM25 Pipeline ===")
    corpus_docs = [
        DummyDoc("doc_0", "Deep learning, deep neural networks! Deep deep deep."),
        DummyDoc("doc_1", "Learning deep algorithms."),
    ]

    bm25 = BM25.__new__(BM25)
    bm25.k1 = 1.2
    bm25.b = 0.75
    bm25.index = DummyIndex(corpus_docs)

    bm25.corpus_vocabulary = bm25.GetCorpusVocabulary()
    bm25.idf = bm25.GetInverseDocumentFrequencies()
    bm25.bm25_matrix = bm25.GetDocumentsBM25Vectors()

    queries = ["deep networks"]
    scores = bm25.CalculateScores(queries)
    print(f"Query: '{queries[0]}'")
    print(f"Scores: Document 0 = {scores[0][0]:.4f}, Document 1 = {scores[0][1]:.4f}")
"""