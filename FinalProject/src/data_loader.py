"""
Data ingestion and synthetic dataset generation.

Provides reproducible datasets for evaluating exact,
approximate, and adaptive nearest-neighbor retrieval.
"""

import logging
from pathlib import Path

import numpy as np


logger = logging.getLogger(__name__)


def generate_synthetic_data(
    num_documents=1000,
    dimensions=128,
    num_queries=100,
    seed=42,
):
    """
    Generate reproducible document and query vectors.

    Returns:
        tuple: Document vectors and query vectors.

    Time complexity: O((n + q) * d)
    Space complexity: O((n + q) * d)

    Where n is the number of documents,
    q is the number of queries, and d is
    the number of vector dimensions.
    """

    if num_documents <= 0:
        raise ValueError("Number of documents must be positive.")

    if dimensions <= 0:
        raise ValueError("Dimensions must be positive.")

    if num_queries <= 0:
        raise ValueError("Number of queries must be positive.")

    rng = np.random.default_rng(seed)

    documents = rng.standard_normal(
        (num_documents, dimensions),
        dtype=np.float32,
    )

    queries = rng.standard_normal(
        (num_queries, dimensions),
        dtype=np.float32,
    )

    logger.info(
        "Generated %d documents and %d queries with %d dimensions.",
        num_documents,
        num_queries,
        dimensions,
    )

    return documents, queries


def save_dataset(documents, queries, file_path):
    """
    Save document and query vectors to a compressed NumPy file.
    """

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        file_path,
        documents=documents,
        queries=queries,
    )

    logger.info("Dataset saved to %s", file_path)


def load_dataset(file_path):
    """
    Load document and query vectors from a NumPy dataset file.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    with np.load(file_path, allow_pickle=False) as data:
        documents = data["documents"]
        queries = data["queries"]

    logger.info("Dataset loaded from %s", file_path)

    return documents, queries


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    documents, queries = generate_synthetic_data()

    print("Document shape:", documents.shape)
    print("Query shape:", queries.shape)
    print("Data type:", documents.dtype)

    print("Document memory:", documents.nbytes, "bytes")
    print("Query memory:", queries.nbytes, "bytes")

    print("Data generation successful.")