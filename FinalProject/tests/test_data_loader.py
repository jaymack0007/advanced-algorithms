"""
Tests for data ingestion and synthetic dataset generation.
"""

import numpy as np
import pytest

from FinalProject.src.data_loader import (
    generate_synthetic_data,
    save_dataset,
    load_dataset,
)


class TestSyntheticData:

    def test_default_document_shape(self):
        documents, queries = generate_synthetic_data()

        assert documents.shape == (1000, 128)

    def test_default_query_shape(self):
        documents, queries = generate_synthetic_data()

        assert queries.shape == (100, 128)

    def test_custom_dimensions(self):
        documents, queries = generate_synthetic_data(
            num_documents=50,
            dimensions=32,
            num_queries=10,
        )

        assert documents.shape == (50, 32)
        assert queries.shape == (10, 32)

    def test_data_type(self):
        documents, queries = generate_synthetic_data()

        assert documents.dtype == np.float32
        assert queries.dtype == np.float32

    def test_document_reproducibility(self):
        first, _ = generate_synthetic_data(seed=42)
        second, _ = generate_synthetic_data(seed=42)

        assert np.array_equal(first, second)

    def test_query_reproducibility(self):
        _, first = generate_synthetic_data(seed=42)
        _, second = generate_synthetic_data(seed=42)

        assert np.array_equal(first, second)

    def test_different_random_seeds(self):
        first, _ = generate_synthetic_data(seed=42)
        second, _ = generate_synthetic_data(seed=100)

        assert not np.array_equal(first, second)

    def test_finite_values(self):
        documents, queries = generate_synthetic_data()

        assert np.all(np.isfinite(documents))
        assert np.all(np.isfinite(queries))

    def test_single_document(self):
        documents, queries = generate_synthetic_data(
            num_documents=1,
            dimensions=4,
            num_queries=1,
        )

        assert documents.shape == (1, 4)
        assert queries.shape == (1, 4)

    @pytest.mark.parametrize("value", [0, -1, -100])
    def test_invalid_document_count(self, value):
        with pytest.raises(ValueError):
            generate_synthetic_data(
                num_documents=value,
            )

    @pytest.mark.parametrize("value", [0, -1, -100])
    def test_invalid_dimensions(self, value):
        with pytest.raises(ValueError):
            generate_synthetic_data(
                dimensions=value,
            )

    @pytest.mark.parametrize("value", [0, -1, -100])
    def test_invalid_query_count(self, value):
        with pytest.raises(ValueError):
            generate_synthetic_data(
                num_queries=value,
            )


class TestDatasetStorage:

    def test_save_dataset(self, tmp_path):
        documents, queries = generate_synthetic_data(
            num_documents=10,
            dimensions=8,
            num_queries=5,
        )

        file_path = tmp_path / "dataset.npz"

        save_dataset(documents, queries, file_path)

        assert file_path.exists()
        assert file_path.stat().st_size > 0

    def test_save_and_load_dataset(self, tmp_path):
        documents, queries = generate_synthetic_data(
            num_documents=20,
            dimensions=16,
            num_queries=5,
        )

        file_path = tmp_path / "dataset.npz"

        save_dataset(documents, queries, file_path)

        loaded_documents, loaded_queries = load_dataset(
            file_path
        )

        assert np.array_equal(
            documents,
            loaded_documents,
        )

        assert np.array_equal(
            queries,
            loaded_queries,
        )

    def test_create_parent_directory(self, tmp_path):
        documents, queries = generate_synthetic_data(
            num_documents=10,
            dimensions=8,
            num_queries=5,
        )

        file_path = (
            tmp_path / "nested" / "data" / "dataset.npz"
        )

        save_dataset(documents, queries, file_path)

        assert file_path.exists()

    def test_missing_dataset(self, tmp_path):
        file_path = tmp_path / "missing.npz"

        with pytest.raises(FileNotFoundError):
            load_dataset(file_path)