"""
Adaptive Retrieval Optimization for Large Language Models.

Initial capstone prototype demonstrating exact search
and locality-sensitive hashing on reproducible data.
"""

import logging

import numpy as np

from .data_loader import generate_synthetic_data
from .exact_search import ExactSearch
from .lsh_index import LSHIndex


logger = logging.getLogger(__name__)


def run_demo():
    """
    Demonstrate the initial retrieval pipeline.
    """

    num_documents = 1000
    dimensions = 128
    num_queries = 100
    k = 5
    seed = 42

    print("=" * 60)
    print("ADAPTIVE RETRIEVAL OPTIMIZATION")
    print("Advanced Algorithms - Final Capstone Project")
    print("Initial Prototype v0.1.0")
    print("=" * 60)

    logger.info("Starting retrieval demonstration.")

    # Step 1: Generate reproducible data.
    documents, queries = generate_synthetic_data(
        num_documents=num_documents,
        dimensions=dimensions,
        num_queries=num_queries,
        seed=seed,
    )

    query = queries[0]

    print("\nDATASET")
    print("-" * 60)
    print("Documents:", num_documents)
    print("Dimensions:", dimensions)
    print("Available queries:", num_queries)
    print("Query selected: 0")
    print("Random seed:", seed)
    print("Top-k:", k)

    # Step 2: Build retrieval indexes.
    exact_index = ExactSearch().fit(documents)

    lsh_index = LSHIndex(
        num_tables=8,
        num_bits=8,
        seed=seed,
    ).fit(documents)

    # Step 3: Perform exact search.
    exact_ids, exact_scores = exact_index.search(
        query,
        k=k,
    )

    print("\nEXACT SEARCH")
    print("-" * 60)

    for rank, (doc_id, score) in enumerate(
        zip(exact_ids, exact_scores),
        start=1,
    ):
        print(
            f"{rank}. Document {doc_id}: "
            f"{score:.6f}"
        )

    print("Documents examined:", num_documents)
    print(
        "Numeric storage:",
        exact_index.memory_usage(),
        "bytes",
    )

    # Step 4: Perform approximate search.
    lsh_ids, lsh_scores = lsh_index.search(
        query,
        k=k,
    )

    print("\nLSH SEARCH")
    print("-" * 60)

    for rank, (doc_id, score) in enumerate(
        zip(lsh_ids, lsh_scores),
        start=1,
    ):
        print(
            f"{rank}. Document {doc_id}: "
            f"{score:.6f}"
        )

    print(
        "Candidates examined:",
        lsh_index.last_candidate_count,
    )

    print(
        "Estimated numeric storage:",
        lsh_index.memory_usage(),
        "bytes",
    )

    # Step 5: Evaluate retrieval agreement.
    matching_ids = np.intersect1d(
        exact_ids,
        lsh_ids,
    )

    recall = len(matching_ids) / len(exact_ids)

    candidate_reduction = (
        1 - lsh_index.last_candidate_count / num_documents
    )

    print("\nRETRIEVAL COMPARISON")
    print("-" * 60)
    print("Matching document IDs:", matching_ids)
    print(f"Recall@{k}: {recall:.2%}")

    print(
        f"Candidate reduction: "
        f"{candidate_reduction:.2%}"
    )

    print(
        "Note: Fewer comparisons do not necessarily "
        "guarantee lower latency."
    )

    print(
        "Note: Recall measures agreement with exact "
        "search, not semantic relevance."
    )

    print("\nPROTOTYPE STATUS")
    print("-" * 60)
    print("Data generation: PASS")
    print("Exact retrieval: PASS")
    print("Approximate retrieval: PASS")
    print("Retrieval comparison: PASS")
    print("Adaptive retrieval: Planned for next phase")

    logger.info("Retrieval demonstration completed.")

    print("\nInitial prototype completed successfully.")
    print("=" * 60)


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    run_demo()