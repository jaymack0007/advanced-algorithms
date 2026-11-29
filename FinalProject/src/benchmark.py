"""
Initial performance benchmarks for exact and approximate retrieval.

Measures retrieval latency, throughput, recall, candidate
reduction, index construction time, and estimated storage.

CSC5300 - Advanced Algorithms
Final Capstone Project
"""

import csv
import json
import logging
import os
import platform
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .data_loader import generate_synthetic_data
from .exact_search import ExactSearch
from .lsh_index import LSHIndex


logger = logging.getLogger(__name__)


DATASET_SIZES = [100, 1000, 5000, 10000]

DIMENSIONS = 128
NUM_QUERIES = 100
REPETITIONS = 3
TOP_K = 5
SEED = 42

NUM_TABLES = 8
NUM_BITS = 8

OUTPUT_DIR = (
    Path(__file__).resolve().parents[1] / "results"
)


def recall_at_k(reference_ids, retrieved_ids):
    """
    Measure agreement with exact nearest-neighbor search.
    """

    if len(reference_ids) == 0:
        return 0.0

    matches = np.intersect1d(
        reference_ids,
        retrieved_ids,
    )

    return len(matches) / len(reference_ids)


def summarize_latency(timings):
    """
    Summarize individual query latency measurements.

    Input timings are measured in nanoseconds.
    """

    timings = np.asarray(
        timings,
        dtype=np.float64,
    )

    milliseconds = timings / 1_000_000

    total_seconds = timings.sum() / 1_000_000_000

    return {
        "mean_latency_ms": float(
            np.mean(milliseconds)
        ),
        "median_latency_ms": float(
            np.median(milliseconds)
        ),
        "p95_latency_ms": float(
            np.percentile(milliseconds, 95)
        ),
        "throughput_qps": float(
            len(timings) / total_seconds
        ),
    }


def benchmark_dataset(num_documents):
    """
    Compare exact search and LSH on one dataset size.
    """

    logger.info(
        "Benchmarking %d documents.",
        num_documents,
    )

    documents, queries = generate_synthetic_data(
        num_documents=num_documents,
        dimensions=DIMENSIONS,
        num_queries=NUM_QUERIES,
        seed=SEED,
    )

    # Measure index construction separately.
    start = perf_counter()

    exact = ExactSearch().fit(documents)

    exact_build_ms = (
        perf_counter() - start
    ) * 1000

    start = perf_counter()

    lsh = LSHIndex(
        num_tables=NUM_TABLES,
        num_bits=NUM_BITS,
        seed=SEED,
    ).fit(documents)

    lsh_build_ms = (
        perf_counter() - start
    ) * 1000

    # Warm up both retrieval algorithms.
    for query in queries[:5]:
        exact.search(query, k=TOP_K)
        lsh.search(query, k=TOP_K)

    exact_timings = []
    lsh_timings = []

    recalls = []
    candidate_counts = []
    result_counts = []

    for repetition in range(REPETITIONS):

        for query_id, query in enumerate(queries):

            # Alternate execution order to reduce bias.
            if (repetition + query_id) % 2 == 0:

                start = perf_counter_ns()
                exact_ids, _ = exact.search(
                    query, k=TOP_K
                )
                exact_timings.append(
                    perf_counter_ns() - start
                )

                start = perf_counter_ns()
                lsh_ids, _ = lsh.search(
                    query, k=TOP_K
                )
                lsh_timings.append(
                    perf_counter_ns() - start
                )

            else:

                start = perf_counter_ns()
                lsh_ids, _ = lsh.search(
                    query, k=TOP_K
                )
                lsh_timings.append(
                    perf_counter_ns() - start
                )

                start = perf_counter_ns()
                exact_ids, _ = exact.search(
                    query, k=TOP_K
                )
                exact_timings.append(
                    perf_counter_ns() - start
                )

            # Accuracy is measured once per unique query.
            # Evaluation is outside the timed search.
            if repetition == 0:

                recalls.append(
                    recall_at_k(exact_ids, lsh_ids)
                )

                candidate_counts.append(
                    lsh.last_candidate_count
                )

                result_counts.append(
                    len(lsh_ids)
                )

    exact_latency = summarize_latency(
        exact_timings
    )

    lsh_latency = summarize_latency(
        lsh_timings
    )

    average_candidates = float(
        np.mean(candidate_counts)
    )

    candidate_reduction = (
        1 - average_candidates / num_documents
    ) * 100

    common = {
        "documents": num_documents,
        "dimensions": DIMENSIONS,
        "queries": NUM_QUERIES,
        "repetitions": REPETITIONS,
        "top_k": TOP_K,
    }

    exact_row = {
        **common,
        "algorithm": "Exact",
        "build_time_ms": exact_build_ms,
        **exact_latency,
        "recall_at_k": 1.0,
        "average_candidates": num_documents,
        "candidate_reduction_pct": 0.0,
        "average_results": TOP_K,
        "estimated_storage_bytes": (
            exact.memory_usage()
        ),
    }

    lsh_row = {
        **common,
        "algorithm": "LSH",
        "build_time_ms": lsh_build_ms,
        **lsh_latency,
        "recall_at_k": float(np.mean(recalls)),
        "average_candidates": average_candidates,
        "candidate_reduction_pct": (
            candidate_reduction
        ),
        "average_results": float(
            np.mean(result_counts)
        ),
        "estimated_storage_bytes": (
            lsh.memory_usage()
        ),
    }

    print(
        f"\nDataset: {num_documents:,} documents"
    )

    print(
        f"  Exact median latency: "
        f"{exact_latency['median_latency_ms']:.4f} ms"
    )

    print(
        f"  LSH median latency: "
        f"{lsh_latency['median_latency_ms']:.4f} ms"
    )

    print(
        f"  LSH mean Recall@{TOP_K}: "
        f"{np.mean(recalls):.2%}"
    )

    print(
        f"  LSH average candidates: "
        f"{average_candidates:.2f}"
    )

    print(
        f"  Candidate reduction: "
        f"{candidate_reduction:.2f}%"
    )

    return exact_row, lsh_row


def save_results(results, output_dir):
    """
    Save benchmark measurements to CSV.
    """

    file_path = (
        output_dir / "initial_benchmark_results.csv"
    )

    with file_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    logger.info("Results saved to %s", file_path)


def save_environment(output_dir):
    """
    Record configuration and system information
    for experimental reproducibility.
    """

    metadata = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "matplotlib_version": matplotlib.__version__,
        "openblas_threads": os.environ.get(
            "OPENBLAS_NUM_THREADS"
        ),
        "mkl_threads": os.environ.get(
            "MKL_NUM_THREADS"
        ),
        "omp_threads": os.environ.get(
            "OMP_NUM_THREADS"
        ),
        "dataset_sizes": DATASET_SIZES,
        "dimensions": DIMENSIONS,
        "queries": NUM_QUERIES,
        "repetitions": REPETITIONS,
        "top_k": TOP_K,
        "seed": SEED,
        "lsh_tables": NUM_TABLES,
        "lsh_bits": NUM_BITS,
        "dataset_type": "Independent Gaussian vectors",
        "storage_note": (
            "Estimated numeric index storage only; "
            "excludes Python object overhead."
        ),
    }

    file_path = (
        output_dir / "benchmark_environment.json"
    )

    with file_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(metadata, file, indent=4)

    logger.info("Environment saved to %s", file_path)


def create_visualization(results, output_dir):
    """
    Create a four-panel performance comparison.
    """

    exact = [
        row for row in results
        if row["algorithm"] == "Exact"
    ]

    lsh = [
        row for row in results
        if row["algorithm"] == "LSH"
    ]

    sizes = [
        row["documents"] for row in exact
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 9),
    )

    # Panel 1: Median query latency.
    axes[0, 0].plot(
        sizes,
        [r["median_latency_ms"] for r in exact],
        marker="o",
        label="Exact",
    )

    axes[0, 0].plot(
        sizes,
        [r["median_latency_ms"] for r in lsh],
        marker="s",
        label="LSH",
    )

    axes[0, 0].set_title("Median Query Latency")
    axes[0, 0].set_ylabel("Milliseconds")
    axes[0, 0].legend()

    # Panel 2: Retrieval recall.
    axes[0, 1].plot(
        sizes,
        [r["recall_at_k"] * 100 for r in exact],
        marker="o",
        label="Exact",
    )

    axes[0, 1].plot(
        sizes,
        [r["recall_at_k"] * 100 for r in lsh],
        marker="s",
        label="LSH",
    )

    axes[0, 1].set_title(
        f"Mean Recall@{TOP_K}"
    )

    axes[0, 1].set_ylabel("Recall (%)")
    axes[0, 1].set_ylim(0, 105)
    axes[0, 1].legend()

    # Panel 3: Candidate comparisons.
    axes[1, 0].plot(
        sizes,
        [r["average_candidates"] for r in exact],
        marker="o",
        label="Exact",
    )

    axes[1, 0].plot(
        sizes,
        [r["average_candidates"] for r in lsh],
        marker="s",
        label="LSH",
    )

    axes[1, 0].set_title(
        "Average Document Comparisons"
    )

    axes[1, 0].set_ylabel("Documents examined")
    axes[1, 0].legend()

    # Panel 4: Estimated numeric storage.
    axes[1, 1].plot(
        sizes,
        [
            r["estimated_storage_bytes"] / 1024**2
            for r in exact
        ],
        marker="o",
        label="Exact",
    )

    axes[1, 1].plot(
        sizes,
        [
            r["estimated_storage_bytes"] / 1024**2
            for r in lsh
        ],
        marker="s",
        label="LSH",
    )

    axes[1, 1].set_title(
        "Estimated Numeric Index Storage"
    )

    axes[1, 1].set_ylabel("Memory (MiB)")
    axes[1, 1].legend()

    for axis in axes.flat:

        axis.set_xlabel("Number of documents")
        axis.set_xscale("log")
        axis.set_xticks(sizes)
        axis.set_xticklabels(
            [f"{size:,}" for size in sizes]
        )
        axis.grid(True, alpha=0.3)

    fig.suptitle(
        "Adaptive Retrieval Optimization\n"
        "Initial Exact Search vs. LSH Benchmarks",
        fontsize=15,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    file_path = (
        output_dir / "initial_benchmark_comparison.png"
    )

    fig.savefig(
        file_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    logger.info("Visualization saved to %s", file_path)


def run_benchmarks():
    """
    Execute all preliminary benchmark experiments.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print("INITIAL RETRIEVAL BENCHMARKS")
    print("=" * 60)

    print("Dataset sizes:", DATASET_SIZES)
    print("Dimensions:", DIMENSIONS)
    print("Queries per dataset:", NUM_QUERIES)
    print("Repetitions:", REPETITIONS)
    print("Top-k:", TOP_K)
    print("Random seed:", SEED)

    results = []

    start = perf_counter()

    for size in DATASET_SIZES:

        exact_row, lsh_row = benchmark_dataset(size)

        results.extend([
            exact_row,
            lsh_row,
        ])

    save_results(results, OUTPUT_DIR)
    save_environment(OUTPUT_DIR)
    create_visualization(results, OUTPUT_DIR)

    elapsed = perf_counter() - start

    print("\n" + "=" * 60)
    print("BENCHMARKS COMPLETE")
    print("Result rows:", len(results))
    print(f"Total runtime: {elapsed:.2f} seconds")
    print("Output directory:", OUTPUT_DIR)
    print("=" * 60)


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    run_benchmarks()