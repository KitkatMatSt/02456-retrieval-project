import math
import re
from collections import Counter
from functools import reduce
from operator import add
import numpy as np
from scipy.sparse import lil_matrix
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
        return re.findall(r"\w+", text.lower())

    def GetQueryVocabulary(self, Q: str) -> list[str]:
        return list(set(self.PreprocessText(Q)))

    def GetDocumentVocabulary(self, D: Document) -> list[str]:
        return list(set(self.PreprocessText(D.GetText())))

    def GetCorpusVocabulary(self) -> set[str]:
        processed_texts = map(
            lambda D: set(self.PreprocessText(D.GetText())), self.index.GetDocuments()
        )
        return set().union(*processed_texts)

    def GetDocumentFrequencies(self) -> dict[str, int]:
        mapped_counts = map(
            lambda D_j: Counter(set(self.PreprocessText(D_j.GetText()))),
            self.index.GetDocuments(),
        )
        total_df = reduce(add, mapped_counts, Counter())
        return dict(total_df)

    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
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
        tokens = self.PreprocessText(D_j.GetText())
        return dict(Counter(tokens))

    def GetDocumentsTFIDFVectors(self):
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
        vocab_size = len(self.corpus_vocabulary)
        query_vectors = lil_matrix((len(queries), vocab_size), dtype=np.float32)

        for q_idx, Q in enumerate(queries):
            tokens = self.PreprocessText(Q)
            token_counts = Counter(tokens)

            for q_i, count in token_counts.items():
                if q_i in self.term_to_index:
                    col_idx = self.term_to_index[q_i]
                    query_vectors[q_idx, col_idx] = float(count)

        return query_vectors.tocsr()

    def CalculateScores(self, queries: list[str]):
        query_vectors = self.QueryToVector(queries)
        scores = query_vectors.dot(self.tfidf_matrix.T).toarray()
        return scores