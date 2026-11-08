import math
import re
from collections import Counter
import numpy as np
from scipy.sparse import lil_matrix
from functools import reduce
import sys
from pathlib import Path

# Add project root directory to sys.path
root_dir = Path(__file__).resolve().parents[2]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from operator import add
from src.data_utils.document import Document
from src.retrievers.base_retriever import Retriever


class TFIDF(Retriever):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None:
        super(TFIDF, self).__init__(documents, index_path)
        self.corpus_vocabulary = self.GetCorpusVocabulary()
        self.idf = self.GetInverseDocumentFrequencies()

        # Only run if we are in TFIDF class
        if type(self) == TFIDF:
            self.tfidf_matrix = self.GetDocumentsTFIDFVectors()

    def PreprocessText(self, text: str) -> list[str]:
        """
        Remove punctuation from text and lowercase.
        """
        return re.findall(r"\w+", text.lower())

    def GetQueryVocabulary(self, Q: str) -> list[str]:
        """
        Returns all unique words in a query Q.
        """
        return list(set(self.PreprocessText(Q)))

    def GetDocumentVocabulary(self, D: Document) -> list[str]:
        """
        Returns all unique words in a document D.
        """
        return list(set(self.PreprocessText(D.GetText())))

    def GetCorpusVocabulary(self) -> set[str]:
        """
        Returns all unique words V across all documents.
        """
        processed_texts = map(
            lambda D: set(self.PreprocessText(D.GetText())),self.index.GetDocuments())
        return set().union(*processed_texts)

    def GetDocumentFrequencies(self) -> dict[str, int]:
        """
        Returns a dict of {q_i: n_{q_i}} where n_{q_i} is the number of documents containing q_i.
        """
        mapped_counts = map(lambda D_j: Counter(set(self.PreprocessText(D_j.GetText()))),self.index.GetDocuments())
        total_df = reduce(add, mapped_counts, Counter())
        return dict(total_df)
    
    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and IDF: IDF(q_i) = log(N / n_{q_i})
        """
        N = len(self.index.GetDocuments())
        doc_frequencies = self.GetDocumentFrequencies()

        return dict(
        map(
            lambda item: (
                item[0],
                math.log(N / item[1]) if item[1] > 0 else 0.0,
            ),
            doc_frequencies.items(),
        )
    )

    def GetDocumentTermCounts(self, D_j: Document) -> dict[str, int]:
        """
        Returns a dict of raw frequencies {q_i: f_{ij}} for document D_j.
        """
        tokens = self.PreprocessText(D_j.GetText())
        return dict(Counter(tokens))

    def GetDocumentsTFIDFVectors(self):
        """
        Returns an N x |V| matrix where element (j, i) = TF(q_i, D_j) * IDF(q_i).
        TF(q_i, D_j) = f_{ij} / max_k f_{kj}
        """
        # Mapping vocabulary terms q_i to column indices
        self.term_to_index = {
            q_i: col_idx
            for col_idx, q_i in enumerate(sorted(self.corpus_vocabulary))
        }

        documents = self.index.GetDocuments()
        N = len(documents)
        vocab_size = len(self.corpus_vocabulary)
        tfidf_matrix = lil_matrix((N, vocab_size), dtype=np.float32)

        for j, D_j in enumerate(documents):
            f_j = self.GetDocumentTermCounts(D_j)
            if not f_j:
                continue

            max_k_f_kj = max(f_j.values())

            for q_i, f_ij in f_j.items():
                if q_i in self.term_to_index:
                    col_idx = self.term_to_index[q_i]
                    tf = f_ij / max_k_f_kj
                    tfidf_matrix[j, col_idx] = tf * self.idf.get(q_i, 0.0)

        return tfidf_matrix.tocsr()

    def QueryToVector(self, queries: list[str]):
        """
        Converts queries into a sparse matrix matching the vocabulary size.
        """
        vocab_size = len(self.corpus_vocabulary)
        query_vectors = lil_matrix(
            (len(queries), vocab_size), dtype=np.float32
        )

        for q_idx, Q in enumerate(queries):
            tokens = self.PreprocessText(Q)
            token_counts = Counter(tokens)

            for q_i, count in token_counts.items():
                if q_i in self.term_to_index:
                    col_idx = self.term_to_index[q_i]
                    query_vectors[q_idx, col_idx] = float(count)

        return query_vectors.tocsr()

    def CalculateScores(self, queries: list[str]):
        """
        Computes relevance scores via sparse dot product: Score(Q, D) = Q * M^T.
        """
        query_vectors = self.QueryToVector(queries)
        scores = query_vectors.dot(self.tfidf_matrix.T).toarray()
        return scores



# Code for test
""" if __name__ == "__main__":
    # ---------------------------------------------------------
    # Mock lightweight Document and Index classes to avoid 
    # loading external large datasets during debugging.
    # ---------------------------------------------------------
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

    print("=== Testing TF-IDF Pipeline ===")

    # 1. Build a toy dataset (Breakpoint 1)
    doc0 = DummyDoc(
        doc_id="doc_0", text="Deep learning, deep neural networks!"
    )
    doc1 = DummyDoc(doc_id="doc_1", text="Learning deep algorithms.")
    corpus_docs = [doc0, doc1]

    # 2. Bypass file I/O in the parent Retriever class by creating an uninitialized instance
    tfidf = TFIDF.__new__(TFIDF)
    tfidf.index = DummyIndex(corpus_docs)

    # 3. Execute core methods step-by-step (set breakpoints to inspect variables)
    print("\n--- 1. Extract Global Corpus Vocabulary ---")
    tfidf.corpus_vocabulary = tfidf.GetCorpusVocabulary()
    print("Corpus Vocab:", tfidf.corpus_vocabulary)

    print("\n--- 2. Compute Document Frequencies (DF) ---")
    df_counts = tfidf.GetDocumentFrequencies()
    print("DF counts:", df_counts)

    print("\n--- 3. Compute Inverse Document Frequencies (IDF) ---")
    tfidf.idf = tfidf.GetInverseDocumentFrequencies()
    print("IDF values:", tfidf.idf)

    print("\n--- 4. Construct Document TF-IDF Matrix ---")
    tfidf.tfidf_matrix = tfidf.GetDocumentsTFIDFVectors()
    print("TF-IDF Dense Representation:")
    print(tfidf.tfidf_matrix.toarray())
    print("Term-to-Index Mapping:", tfidf.term_to_index)

    print("\n--- 5. Query Scoring & Retrieval ---")
    queries = ["deep networks"]
    scores = tfidf.CalculateScores(queries)
    print(f"Query: '{queries[0]}'")
    print(f"Scores: Document 0 = {scores[0][0]:.4f}, Document 1 = {scores[0][1]:.4f}")
     """