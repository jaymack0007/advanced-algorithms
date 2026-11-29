"""
Tests for vector normalization and cosine similarity.
"""

import numpy as np
import pytest

from FinalProject.src.similarity import (
    normalize_vectors,
    cosine_similarity,
    batch_cosine_similarity,
    normalized_dot_product,
)


class TestNormalization:

    def test_single_vector(self):
        vector = np.array([3, 4], dtype=np.float32)

        result = normalize_vectors(vector)

        np.testing.assert_allclose(
            result, [0.6, 0.8], atol=1e-6
        )

    def test_unit_length(self):
        vector = np.array([2, 3, 4])

        result = normalize_vectors(vector)

        assert np.linalg.norm(result) == pytest.approx(1.0)

    def test_matrix_normalization(self):
        vectors = np.array([
            [3, 4],
            [5, 12],
            [8, 15],
        ])

        result = normalize_vectors(vectors)

        np.testing.assert_allclose(
            np.linalg.norm(result, axis=1),
            [1, 1, 1],
            atol=1e-6,
        )

    def test_zero_vector(self):
        result = normalize_vectors([0, 0, 0])

        np.testing.assert_array_equal(result, [0, 0, 0])

    def test_matrix_with_zero_vector(self):
        vectors = np.array([
            [0, 0],
            [3, 4],
        ])

        result = normalize_vectors(vectors)

        np.testing.assert_allclose(
            result,
            [[0, 0], [0.6, 0.8]],
            atol=1e-6,
        )

    def test_negative_vector(self):
        result = normalize_vectors([-3, -4])

        np.testing.assert_allclose(
            result, [-0.6, -0.8], atol=1e-6
        )

    def test_output_dtype(self):
        result = normalize_vectors([3, 4])

        assert result.dtype == np.float32

    def test_input_not_modified(self):
        vector = np.array([3, 4], dtype=np.float32)
        original = vector.copy()

        normalize_vectors(vector)

        np.testing.assert_array_equal(vector, original)

    def test_empty_vector(self):
        with pytest.raises(ValueError):
            normalize_vectors([])

    def test_invalid_dimensions(self):
        with pytest.raises(ValueError):
            normalize_vectors(np.ones((2, 2, 2)))

    @pytest.mark.parametrize(
        "value", [np.nan, np.inf, -np.inf]
    )
    def test_nonfinite_values(self, value):
        with pytest.raises(ValueError):
            normalize_vectors([1, value])


class TestCosineSimilarity:

    def test_identical_vectors(self):
        assert cosine_similarity(
            [1, 0], [1, 0]
        ) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        assert cosine_similarity(
            [1, 0], [0, 1]
        ) == pytest.approx(0.0)

    def test_opposite_vectors(self):
        assert cosine_similarity(
            [1, 0], [-1, 0]
        ) == pytest.approx(-1.0)

    def test_scaled_vectors(self):
        assert cosine_similarity(
            [1, 2], [10, 20]
        ) == pytest.approx(1.0)

    def test_known_angle(self):
        assert cosine_similarity(
            [1, 0], [1, 1]
        ) == pytest.approx(
            1 / np.sqrt(2), abs=1e-6
        )

    def test_symmetry(self):
        a = [1, 2, 3]
        b = [4, 5, 6]

        assert cosine_similarity(
            a, b
        ) == pytest.approx(
            cosine_similarity(b, a)
        )

    def test_zero_vector(self):
        assert cosine_similarity(
            [0, 0], [1, 0]
        ) == pytest.approx(0.0)

    def test_both_zero_vectors(self):
        assert cosine_similarity(
            [0, 0], [0, 0]
        ) == pytest.approx(0.0)

    def test_dimension_mismatch(self):
        with pytest.raises(ValueError):
            cosine_similarity([1, 2], [1, 2, 3])

    def test_invalid_input_shape(self):
        with pytest.raises(ValueError):
            cosine_similarity([[1, 2]], [1, 2])

    def test_similarity_bounds(self):
        rng = np.random.default_rng(42)

        for _ in range(50):
            a = rng.standard_normal(128)
            b = rng.standard_normal(128)

            score = cosine_similarity(a, b)

            assert -1.0 <= score <= 1.0


class TestBatchSimilarity:

    def test_known_scores(self):
        query = [1, 0]

        documents = [
            [1, 0],
            [0, 1],
            [-1, 0],
            [1, 1],
        ]

        scores = batch_cosine_similarity(
            query, documents
        )

        np.testing.assert_allclose(
            scores,
            [1, 0, -1, 1 / np.sqrt(2)],
            atol=1e-6,
        )

    def test_output_shape(self):
        query = np.ones(8)
        documents = np.ones((20, 8))

        scores = batch_cosine_similarity(
            query, documents
        )

        assert scores.shape == (20,)

    def test_single_document(self):
        scores = batch_cosine_similarity(
            [1, 0], [[1, 0]]
        )

        np.testing.assert_allclose(scores, [1])

    def test_zero_document(self):
        scores = batch_cosine_similarity(
            [1, 0], [[0, 0], [1, 0]]
        )

        np.testing.assert_allclose(scores, [0, 1])

    def test_matches_individual_similarity(self):
        rng = np.random.default_rng(42)

        query = rng.standard_normal(16)
        documents = rng.standard_normal((25, 16))

        batch_scores = batch_cosine_similarity(
            query, documents
        )

        individual_scores = [
            cosine_similarity(query, document)
            for document in documents
        ]

        np.testing.assert_allclose(
            batch_scores,
            individual_scores,
            atol=1e-6,
        )

    def test_dimension_mismatch(self):
        with pytest.raises(ValueError):
            batch_cosine_similarity(
                [1, 2], [[1, 2, 3]]
            )

    def test_invalid_query_shape(self):
        with pytest.raises(ValueError):
            batch_cosine_similarity(
                [[1, 2]], [[1, 2]]
            )

    def test_invalid_document_shape(self):
        with pytest.raises(ValueError):
            batch_cosine_similarity(
                [1, 2], [1, 2]
            )


class TestNormalizedDotProduct:

    def test_known_scores(self):
        query = normalize_vectors([1, 0])

        documents = normalize_vectors([
            [1, 0],
            [0, 1],
            [-1, 0],
        ])

        scores = normalized_dot_product(
            query, documents
        )

        np.testing.assert_allclose(
            scores, [1, 0, -1], atol=1e-6
        )

    def test_matches_batch_similarity(self):
        rng = np.random.default_rng(42)

        query = rng.standard_normal(128)
        documents = rng.standard_normal((100, 128))

        expected = batch_cosine_similarity(
            query, documents
        )

        actual = normalized_dot_product(
            normalize_vectors(query),
            normalize_vectors(documents),
        )

        np.testing.assert_allclose(
            actual, expected, atol=1e-6
        )

    def test_output_shape(self):
        query = normalize_vectors(np.ones(8))
        documents = normalize_vectors(np.ones((10, 8)))

        scores = normalized_dot_product(
            query, documents
        )

        assert scores.shape == (10,)

    def test_dimension_mismatch(self):
        with pytest.raises(ValueError):
            normalized_dot_product(
                [1, 2], [[1, 2, 3]]
            )

    def test_invalid_query_shape(self):
        with pytest.raises(ValueError):
            normalized_dot_product(
                [[1, 2]], [[1, 2]]
            )

    def test_invalid_document_shape(self):
        with pytest.raises(ValueError):
            normalized_dot_product(
                [1, 2], [1, 2]
            )