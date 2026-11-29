"""
Locality-sensitive hashing for approximate retrieval.

Uses random hyperplanes and multiple hash tables to
identify candidate documents for cosine similarity search.
"""

import logging

import numpy as np

from .similarity import (
    normalize_vectors,
    normalized_dot_product,
)


logger = logging.getLogger(__name__)


class LSHIndex:
    """
    Random hyperplane locality-sensitive hashing.

    Parameters:
        num_tables: Number of independent hash tables.
        num_bits: Number of hyperplanes per table.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        num_tables=8,
        num_bits=8,
        seed=42,
    ):
        if not isinstance(num_tables, int) or num_tables <= 0:
            raise ValueError(
                "Number of tables must be a positive integer."
            )

        if not isinstance(num_bits, int) or not 1 <= num_bits <= 63:
            raise ValueError(
                "Number of bits must be between 1 and 63."
            )

        self.num_tables = num_tables
        self.num_bits = num_bits
        self.seed = seed

        self.documents = None
        self.hyperplanes = None
        self.tables = []

        self.num_documents = 0
        self.dimensions = 0
        self.last_candidate_count = 0

        self.bit_weights = np.left_shift(
            np.uint64(1),
            np.arange(num_bits, dtype=np.uint64),
        )

    def _hash_vectors(self, vectors, hyperplanes):
        """
        Project vectors onto random hyperplanes.

        Positive projections become 1.
        Negative projections become 0.

        The resulting binary signature is encoded
        as an integer hash key.
        """

        projections = vectors @ hyperplanes.T

        bits = (projections >= 0).astype(np.uint64)

        return bits @ self.bit_weights

    def fit(self, documents):
        """
        Build multiple independent LSH hash tables.

        Each table uses a different set of randomly
        generated hyperplanes.
        """

        documents = np.asarray(
            documents,
            dtype=np.float32,
        )

        if documents.ndim != 2:
            raise ValueError("Documents must be a matrix.")

        if documents.size == 0:
            raise ValueError(
                "Document collection cannot be empty."
            )

        self.documents = normalize_vectors(documents)

        self.num_documents = documents.shape[0]
        self.dimensions = documents.shape[1]

        rng = np.random.default_rng(self.seed)

        self.hyperplanes = rng.standard_normal(
            (
                self.num_tables,
                self.num_bits,
                self.dimensions,
            ),
            dtype=np.float32,
        )

        self.tables = []
        self.last_candidate_count = 0

        for table_id in range(self.num_tables):

            keys = self._hash_vectors(
                self.documents,
                self.hyperplanes[table_id],
            )

            buckets = {}

            for document_id, key in enumerate(keys):

                key = int(key)

                if key not in buckets:
                    buckets[key] = []

                buckets[key].append(document_id)

            # Store bucket entries as NumPy arrays.
            table = {
                key: np.asarray(
                    document_ids,
                    dtype=np.int64,
                )
                for key, document_ids in buckets.items()
            }

            self.tables.append(table)

        logger.info(
            "LSH index built: %d documents, "
            "%d dimensions, %d tables, %d bits.",
            self.num_documents,
            self.dimensions,
            self.num_tables,
            self.num_bits,
        )

        return self

    def _prepare_query(self, query):
        """
        Validate and normalize an incoming query.
        """

        if self.documents is None:
            raise RuntimeError("Index has not been built.")

        query = np.asarray(
            query,
            dtype=np.float32,
        )

        if query.ndim != 1:
            raise ValueError(
                "Query must be a single vector."
            )

        if query.shape[0] != self.dimensions:
            raise ValueError(
                "Query dimensions do not match index."
            )

        return normalize_vectors(query)

    def _collect_candidates(self, query):
        """
        Collect unique document IDs from matching
        hash buckets across all tables.

        Assumes the query has already been normalized.
        """

        candidates = set()

        for table_id in range(self.num_tables):

            key = int(
                self._hash_vectors(
                    query,
                    self.hyperplanes[table_id],
                )
            )

            bucket = self.tables[table_id].get(key)

            if bucket is not None:
                candidates.update(bucket.tolist())

        return np.asarray(
            sorted(candidates),
            dtype=np.int64,
        )

    def candidate_indices(self, query):
        """
        Return candidate document IDs before ranking.
        """

        query = self._prepare_query(query)

        return self._collect_candidates(query)

    def search(self, query, k=10):
        """
        Search matching hash buckets and rank candidates
        using exact cosine similarity.

        May return fewer than k results when insufficient
        candidates are found.
        """

        if not isinstance(k, (int, np.integer)) or k <= 0:
            raise ValueError("k must be a positive integer.")

        query = self._prepare_query(query)

        candidates = self._collect_candidates(query)

        self.last_candidate_count = len(candidates)

        if len(candidates) == 0:

            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32),
            )

        scores = normalized_dot_product(
            query,
            self.documents[candidates],
        )

        # Rank by descending similarity.
        # Resolve ties using ascending document ID.
        order = np.lexsort((
            candidates,
            -scores,
        ))

        order = order[:k]

        return candidates[order], scores[order]

    def search_batch(self, queries, k=10):
        """
        Search multiple query vectors.
        """

        queries = np.asarray(
            queries,
            dtype=np.float32,
        )

        if queries.ndim != 2:
            raise ValueError(
                "Queries must be a matrix."
            )

        return [
            self.search(query, k)
            for query in queries
        ]

    def memory_usage(self):
        """
        Estimate numeric index storage in bytes.

        Includes document vectors, hyperplanes,
        bit weights, bucket entries, and estimated
        eight-byte hash keys.

        Excludes Python dictionary and object overhead.
        """

        if self.documents is None:
            return 0

        total = (
            self.documents.nbytes
            + self.hyperplanes.nbytes
            + self.bit_weights.nbytes
        )

        for table in self.tables:

            total += len(table) * 8

            for bucket in table.values():
                total += bucket.nbytes

        return total

    def bucket_statistics(self):
        """
        Return basic statistics about the hash tables.
        """

        bucket_sizes = [
            len(bucket)
            for table in self.tables
            for bucket in table.values()
        ]

        return {
            "num_tables": len(self.tables),
            "total_buckets": len(bucket_sizes),
            "average_bucket_size": (
                float(np.mean(bucket_sizes))
                if bucket_sizes else 0.0
            ),
            "max_bucket_size": (
                max(bucket_sizes)
                if bucket_sizes else 0
            ),
        }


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

    index = LSHIndex(
        num_tables=8,
        num_bits=4,
        seed=42,
    )

    index.fit(documents)

    indices, scores = index.search(query, k=1)

    print("Top document indices:", indices)
    print("Similarity scores:", np.round(scores, 4))
    print("Candidates examined:", index.last_candidate_count)
    print("Bucket statistics:", index.bucket_statistics())
    print("Estimated index memory:", index.memory_usage(), "bytes")

    print("LSH search successful.")