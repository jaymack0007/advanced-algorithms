"""
Tests for exact and approximate nearest-neighbor retrieval.
"""

import numpy as np
import pytest

from FinalProject.src.data_loader import (
    generate_synthetic_data,
)
from FinalProject.src.similarity import (
    batch_cosine_similarity,
)
from FinalProject.src.exact_search import ExactSearch
from FinalProject.src.lsh_index import LSHIndex


@pytest.fixture
def sample_documents():
    return np.array([
        [1, 0],
        [0, 1],
        [-1, 0],
        [1, 1],
        [0.9, 0.1],
    ], dtype=np.float32)


class TestExactSearch:

    def test_known_ranking(self, sample_documents):
        index = ExactSearch().fit(sample_documents)

        ids, scores = index.search([1, 0], k=3)

        np.testing.assert_array_equal(
            ids, [0, 4, 3]
        )

        np.testing.assert_allclose(
            scores,
            [1.0, 0.9938837, 0.7071068],
            atol=1e-6,
        )

    def test_deterministic_ties(self):
        documents = [
            [1, 0],
            [1, 0],
            [1, 0],
        ]

        index = ExactSearch().fit(documents)

        ids, scores = index.search([1, 0], k=2)

        np.testing.assert_array_equal(ids, [0, 1])
        np.testing.assert_allclose(scores, [1, 1])

    def test_k_exceeds_collection(self, sample_documents):
        index = ExactSearch().fit(sample_documents)

        ids, scores = index.search([1, 0], k=100)

        assert len(ids) == 5
        assert len(scores) == 5

    def test_zero_query(self, sample_documents):
        index = ExactSearch().fit(sample_documents)

        ids, scores = index.search([0, 0], k=3)

        np.testing.assert_array_equal(ids, [0, 1, 2])
        np.testing.assert_allclose(scores, [0, 0, 0])

    def test_search_before_fit(self):
        index = ExactSearch()

        with pytest.raises(RuntimeError):
            index.search([1, 0])

    @pytest.mark.parametrize(
        "k", [0, -1, 1.5, "2"]
    )
    def test_invalid_k(self, sample_documents, k):
        index = ExactSearch().fit(sample_documents)

        with pytest.raises(ValueError):
            index.search([1, 0], k=k)

    @pytest.mark.parametrize(
        "documents",
        [[], [1, 2], [[np.nan, 1]]],
    )
    def test_invalid_documents(self, documents):
        with pytest.raises(ValueError):
            ExactSearch().fit(documents)

    @pytest.mark.parametrize(
        "query",
        [[1, 2, 3], [[1, 0]], [np.inf, 1]],
    )
    def test_invalid_query(self, sample_documents, query):
        index = ExactSearch().fit(sample_documents)

        with pytest.raises(ValueError):
            index.search(query)

    def test_batch_search(self, sample_documents):
        index = ExactSearch().fit(sample_documents)

        queries = [[1, 0], [0, 1]]

        results = index.search_batch(queries, k=1)

        assert len(results) == 2
        assert results[0][0][0] == 0
        assert results[1][0][0] == 1

    def test_memory_usage(self, sample_documents):
        index = ExactSearch()

        assert index.memory_usage() == 0

        index.fit(sample_documents)

        assert index.memory_usage() == 40

    def test_matches_full_sort(self):
        documents, queries = generate_synthetic_data(
            num_documents=200,
            dimensions=32,
            num_queries=10,
            seed=42,
        )

        index = ExactSearch().fit(documents)

        for query in queries:

            scores = batch_cosine_similarity(
                query, documents
            )

            expected = np.lexsort((
                np.arange(len(documents)),
                -scores,
            ))[:10]

            actual, actual_scores = index.search(
                query, k=10
            )

            np.testing.assert_array_equal(
                actual, expected
            )

            np.testing.assert_allclose(
                actual_scores,
                scores[expected],
                atol=1e-6,
            )

    def test_refit(self, sample_documents):
        index = ExactSearch().fit(sample_documents)

        index.fit([[0, 1], [1, 0]])

        ids, _ = index.search([1, 0], k=1)

        assert index.num_documents == 2
        assert ids[0] == 1


class TestLSHIndex:

    def test_known_nearest_neighbor(
        self, sample_documents
    ):
        index = LSHIndex(
            num_tables=8,
            num_bits=4,
            seed=42,
        ).fit(sample_documents)

        ids, scores = index.search([1, 0], k=1)

        np.testing.assert_array_equal(ids, [0])
        np.testing.assert_allclose(scores, [1])

    def test_identical_vector_is_candidate(
        self, sample_documents
    ):
        index = LSHIndex().fit(sample_documents)

        candidates = index.candidate_indices([1, 0])

        assert 0 in candidates

    def test_candidates_are_unique(
        self, sample_documents
    ):
        index = LSHIndex().fit(sample_documents)

        candidates = index.candidate_indices([1, 0])

        assert len(candidates) == len(set(candidates))

        assert np.all(candidates >= 0)
        assert np.all(
            candidates < len(sample_documents)
        )

    def test_reproducibility(self):
        documents, queries = generate_synthetic_data(
            num_documents=500,
            dimensions=32,
            num_queries=5,
        )

        first = LSHIndex(seed=42).fit(documents)
        second = LSHIndex(seed=42).fit(documents)

        for query in queries:

            first_ids, first_scores = first.search(
                query, k=5
            )

            second_ids, second_scores = second.search(
                query, k=5
            )

            np.testing.assert_array_equal(
                first_ids, second_ids
            )

            np.testing.assert_allclose(
                first_scores, second_scores,
                atol=1e-6,
            )

    def test_candidate_scores_are_correct(self):
        documents, queries = generate_synthetic_data(
            num_documents=200,
            dimensions=16,
            num_queries=5,
        )

        index = LSHIndex(
            num_bits=4
        ).fit(documents)

        for query in queries:

            candidates = index.candidate_indices(query)

            ids, scores = index.search(query, k=5)

            expected = batch_cosine_similarity(
                query, documents
            )

            assert set(ids).issubset(set(candidates))

            assert len(ids) == min(5, len(candidates))

            assert index.last_candidate_count == len(
                candidates
            )

            np.testing.assert_allclose(
                scores,
                expected[ids],
                atol=1e-6,
            )

            ranked_candidates = np.lexsort((
                candidates,
                -expected[candidates],
            ))

            np.testing.assert_array_equal(
                ids,
                candidates[ranked_candidates[:5]],
            )

    def test_deterministic_ties(self):
        documents = [
            [1, 0],
            [1, 0],
            [1, 0],
        ]

        index = LSHIndex().fit(documents)

        ids, scores = index.search([1, 0], k=2)

        np.testing.assert_array_equal(ids, [0, 1])
        np.testing.assert_allclose(scores, [1, 1])

    def test_no_candidates(self):
        index = LSHIndex(
            num_tables=1,
            num_bits=1,
            seed=42,
        ).fit([[1, 0]])

        ids, scores = index.search([-1, 0], k=1)

        assert len(ids) == 0
        assert len(scores) == 0
        assert index.last_candidate_count == 0

    def test_fewer_than_k_candidates(self):
        index = LSHIndex().fit([[1, 0]])

        ids, scores = index.search([1, 0], k=10)

        assert len(ids) == 1
        assert len(scores) == 1

    def test_search_before_fit(self):
        with pytest.raises(RuntimeError):
            LSHIndex().search([1, 0])

    @pytest.mark.parametrize(
        "parameters",
        [
            {"num_tables": 0},
            {"num_tables": -1},
            {"num_bits": 0},
            {"num_bits": 64},
        ],
    )
    def test_invalid_parameters(self, parameters):
        with pytest.raises(ValueError):
            LSHIndex(**parameters)

    @pytest.mark.parametrize("k", [0, -1, 1.5])
    def test_invalid_k(self, sample_documents, k):
        index = LSHIndex().fit(sample_documents)

        with pytest.raises(ValueError):
            index.search([1, 0], k=k)

    @pytest.mark.parametrize(
        "query",
        [[1, 2, 3], [[1, 0]], [np.nan, 1]],
    )
    def test_invalid_query(self, sample_documents, query):
        index = LSHIndex().fit(sample_documents)

        with pytest.raises(ValueError):
            index.search(query)

    def test_batch_search(self, sample_documents):
        index = LSHIndex().fit(sample_documents)

        results = index.search_batch(
            [[1, 0], [0, 1]],
            k=1,
        )

        assert len(results) == 2
        assert results[0][0][0] == 0
        assert results[1][0][0] == 1

    def test_memory_usage(self, sample_documents):
        index = LSHIndex()

        assert index.memory_usage() == 0

        index.fit(sample_documents)

        assert index.memory_usage() > (
            sample_documents.nbytes
        )

    def test_bucket_statistics(self, sample_documents):
        index = LSHIndex(
            num_tables=8,
            num_bits=4,
        ).fit(sample_documents)

        stats = index.bucket_statistics()

        assert stats["num_tables"] == 8
        assert stats["total_buckets"] > 0
        assert stats["average_bucket_size"] > 0
        assert stats["max_bucket_size"] <= 5

        for table in index.tables:
            assert sum(
                len(bucket)
                for bucket in table.values()
            ) == len(sample_documents)

    def test_refit(self, sample_documents):
        index = LSHIndex().fit(sample_documents)

        index.fit([[0, 1], [1, 0]])

        ids, scores = index.search([1, 0], k=1)

        assert index.num_documents == 2
        assert ids[0] == 1

    @pytest.mark.parametrize(
        "documents",
        [[], [1, 2], [[np.nan, 1]]],
    )
    def test_invalid_documents(self, documents):
        with pytest.raises(ValueError):
            LSHIndex().fit(documents)