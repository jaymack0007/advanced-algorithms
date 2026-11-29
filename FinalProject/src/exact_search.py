"""
Exact nearest-neighbor search.

Provides an exhaustive cosine similarity search baseline
for evaluating approximate and adaptive retrieval methods.
"""

import logging

import numpy as np

from .similarity import (
    normalize_vectors,
    normalized_dot_product,
)


logger = logging.getLogger(__name__)


class ExactSearch:
    """
    Exact nearest-neighbor retrieval using cosine similarity.

    Index construction: O(n * d)
    Query time: O(n * d + n + k * log(k))
    Index storage: O(n * d)

    n = number of documents
    d = vector dimensions
    k = number of requested results
    """

    def __init__(self):
        self.documents = None
        self.num_documents = 0
        self.dimensions = 0

    def fit(self, documents):
        """
        Build the searchable document collection.

        Documents are normalized once during construction
        to avoid repeated normalization during queries.
        """

        documents = np.asarray(
            documents,
            dtype=np.float32,
        )

        if documents.ndim != 2:
            raise ValueError("Documents must be a matrix.")

        if documents.size == 0:
            raise ValueError("Document collection cannot be empty.")

        self.documents = normalize_vectors(documents)

        self.num_documents = documents.shape[0]
        self.dimensions = documents.shape[1]

        logger.info(
            "Exact search index built: %d documents, "
            "%d dimensions.",
            self.num_documents,
            self.dimensions,
        )

        return self

    def search(self, query, k=10):
        """
        Return the top-k document indices and similarity scores.

        All documents are evaluated, but only the selected
        results are fully sorted.
        """

        if self.documents is None:
            raise RuntimeError("Index has not been built.")

        if not isinstance(k, (int, np.integer)) or k <= 0:
            raise ValueError("k must be a positive integer.")

        query = np.asarray(query, dtype=np.float32)

        if query.ndim != 1:
            raise ValueError("Query must be a single vector.")

        if query.shape[0] != self.dimensions:
            raise ValueError("Query dimensions do not match index.")

        k = min(k, self.num_documents)

        normalized_query = normalize_vectors(query)

        scores = normalized_dot_product(
            normalized_query,
            self.documents,
        )

        # Find the score at the top-k boundary.
        partition = np.argpartition(
            scores,
            self.num_documents - k,
        )

        threshold = scores[
            partition[self.num_documents - k]
        ]

        # Resolve tied scores using document index.
        higher = np.flatnonzero(scores > threshold)
        tied = np.flatnonzero(scores == threshold)

        candidates = np.concatenate((
            higher,
            tied[:k - len(higher)],
        ))

        # Sort selected results by descending similarity,
        # then ascending document index.
        order = np.lexsort((
            candidates,
            -scores[candidates],
        ))

        indices = candidates[order]

        return indices, scores[indices]

    def search_batch(self, queries, k=10):
        """
        Search multiple query vectors.
        """

        queries = np.asarray(queries, dtype=np.float32)

        if queries.ndim != 2:
            raise ValueError("Queries must be a matrix.")

        return [
            self.search(query, k)
            for query in queries
        ]

    def memory_usage(self):
        """
        Return document vector storage in bytes.

        Excludes Python object overhead and temporary arrays.
        """

        if self.documents is None:
            return 0

        return self.documents.nbytes


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    documents = np.array([
        [1, 0],
        [0, 1],
        [-1, 0],
        [1, 1],
        [0.9, 0.1],
    ], dtype=np.float32)

    query = np.array(
        [1, 0],
        dtype=np.float32,
    )

    index = ExactSearch()
    index.fit(documents)

    indices, scores = index.search(query, k=3)

    print("Top document indices:", indices)
    print("Similarity scores:", np.round(scores, 4))
    print("Index memory:", index.memory_usage(), "bytes")

    print("Exact search successful.")