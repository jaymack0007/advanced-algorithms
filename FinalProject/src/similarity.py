"""
Vector normalization and similarity calculations.

Provides shared numerical operations for exact,
approximate, and adaptive retrieval algorithms.
"""

import numpy as np


def normalize_vectors(vectors):
    """
    Normalize vectors to unit length using the L2 norm.

    Supports individual vectors and matrices of vectors.
    Zero vectors remain zero.

    Time complexity: O(n * d)
    Space complexity: O(n * d)
    """

    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim not in (1, 2):
        raise ValueError("Expected a vector or matrix.")

    if vectors.size == 0:
        raise ValueError("Vectors cannot be empty.")

    if not np.all(np.isfinite(vectors)):
        raise ValueError("Vectors must contain finite values.")

    norms = np.linalg.norm(
        vectors,
        axis=-1,
        keepdims=True,
    )

    return np.divide(
        vectors,
        norms,
        out=np.zeros_like(vectors),
        where=norms != 0,
    )


def cosine_similarity(vector_a, vector_b):
    """
    Calculate cosine similarity between two vectors.

    Time complexity: O(d)
    Space complexity: O(d)
    """

    vector_a = np.asarray(vector_a, dtype=np.float32)
    vector_b = np.asarray(vector_b, dtype=np.float32)

    if vector_a.ndim != 1 or vector_b.ndim != 1:
        raise ValueError("Expected two individual vectors.")

    if vector_a.shape != vector_b.shape:
        raise ValueError("Vector dimensions must match.")

    normalized_a = normalize_vectors(vector_a)
    normalized_b = normalize_vectors(vector_b)

    score = np.dot(normalized_a, normalized_b)

    return float(np.clip(score, -1.0, 1.0))


def batch_cosine_similarity(query, documents):
    """
    Calculate similarity between one query and
    multiple document vectors.

    Time complexity: O(n * d)
    Space complexity: O(n * d)
    """

    query = np.asarray(query, dtype=np.float32)
    documents = np.asarray(documents, dtype=np.float32)

    if query.ndim != 1:
        raise ValueError("Query must be a single vector.")

    if documents.ndim != 2:
        raise ValueError("Documents must be a matrix.")

    if query.shape[0] != documents.shape[1]:
        raise ValueError("Vector dimensions must match.")

    normalized_query = normalize_vectors(query)
    normalized_documents = normalize_vectors(documents)

    scores = normalized_documents @ normalized_query

    return np.clip(scores, -1.0, 1.0)


def normalized_dot_product(query, documents):
    """
    Calculate similarity for previously normalized vectors.

    Avoids repeating normalization during retrieval.

    Time complexity: O(n * d)
    Space complexity: O(n) for output scores

    Assumes input vectors have already been normalized.
    """

    query = np.asarray(query, dtype=np.float32)
    documents = np.asarray(documents, dtype=np.float32)

    if query.ndim != 1:
        raise ValueError("Query must be a single vector.")

    if documents.ndim != 2:
        raise ValueError("Documents must be a matrix.")

    if query.shape[0] != documents.shape[1]:
        raise ValueError("Vector dimensions must match.")

    scores = documents @ query

    return np.clip(scores, -1.0, 1.0)


if __name__ == "__main__":

    a = np.array([1, 0], dtype=np.float32)
    b = np.array([1, 0], dtype=np.float32)
    c = np.array([0, 1], dtype=np.float32)
    d = np.array([-1, 0], dtype=np.float32)

    print("Identical vectors:", cosine_similarity(a, b))
    print("Orthogonal vectors:", cosine_similarity(a, c))
    print("Opposite vectors:", cosine_similarity(a, d))

    documents = np.array([
        [1, 0],
        [0, 1],
        [-1, 0],
        [1, 1],
    ], dtype=np.float32)

    scores = batch_cosine_similarity(a, documents)

    print("Batch similarity:", np.round(scores, 4))

    normalized = normalize_vectors(documents)

    print(
        "Normalized lengths:",
        np.round(np.linalg.norm(normalized, axis=1), 4),
    )

    print("Similarity calculations successful.")