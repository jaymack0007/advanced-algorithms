"""Performance benchmarks for the Week 13 advanced data structures project."""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from AdvancedDataStructures.advds.cache_oblivious.layouts import (
    compare_heap_and_veb,
    leaf_search_sequence,
)
from AdvancedDataStructures.advds.cache_oblivious.matrix_ops import (
    cache_oblivious_matrix_multiply,
    matrices_equal,
    naive_matrix_multiply,
)
from AdvancedDataStructures.advds.succinct.rank_select import (
    RankSelect,
)
from AdvancedDataStructures.advds.succinct.wavelet_tree import (
    WaveletTree,
)
from AdvancedDataStructures.advds.trees.fenwick_tree import (
    FenwickTree,
)
from AdvancedDataStructures.advds.trees.persistent_tree import (
    PersistentNode,
    PersistentSegmentTree,
)
from AdvancedDataStructures.advds.trees.segment_tree import (
    SegmentTree,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

DEFAULT_RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
)


def median_elapsed(
    operation: Callable[[], None],
    *,
    repeats: int = 5,
) -> float:
    """Return median elapsed seconds for repeated operation batches."""
    samples: list[float] = []

    for _ in range(
        repeats
    ):
        start = time.perf_counter()

        operation()

        samples.append(
            time.perf_counter()
            - start
        )

    return statistics.median(
        samples
    )


def write_csv(
    path: Path,
    rows: list[dict],
) -> None:
    """Write rows to one CSV file."""
    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            rows
        )


def benchmark_segment_vs_fenwick(
    *,
    quick: bool,
) -> list[dict]:
    """Benchmark Segment Tree and Fenwick Tree queries and point updates."""
    rng = random.Random(
        5300
    )

    if quick:
        sizes = [
            500,
            2000,
        ]

        query_count = 300
        update_count = 300
        repeats = 3

    else:
        sizes = [
            1000,
            5000,
            10000,
            25000,
        ]

        query_count = 1500
        update_count = 1500
        repeats = 5

    rows: list[dict] = []

    for size in sizes:
        values = [
            rng.randint(
                -1000,
                1000,
            )
            for _ in range(
                size
            )
        ]

        queries: list[
            tuple[
                int,
                int,
            ]
        ] = []

        for _ in range(
            query_count
        ):
            left = rng.randrange(
                size
            )

            right = rng.randrange(
                left,
                size,
            )

            queries.append(
                (
                    left,
                    right,
                )
            )

        update_indices = [
            rng.randrange(
                size
            )
            for _ in range(
                update_count
            )
        ]

        update_deltas = [
            rng.randint(
                -20,
                20,
            )
            for _ in range(
                update_count
            )
        ]

        segment = SegmentTree(
            values
        )

        fenwick = FenwickTree(
            values
        )

        def segment_queries() -> None:
            total = 0

            for left, right in queries:
                total += segment.range_sum(
                    left,
                    right,
                )

            if total == float(
                "inf"
            ):
                raise RuntimeError

        def fenwick_queries() -> None:
            total = 0

            for left, right in queries:
                total += fenwick.range_sum(
                    left,
                    right,
                )

            if total == float(
                "inf"
            ):
                raise RuntimeError

        segment_query_time = median_elapsed(
            segment_queries,
            repeats=repeats,
        )

        fenwick_query_time = median_elapsed(
            fenwick_queries,
            repeats=repeats,
        )

        segment_update_samples: list[
            float
        ] = []

        fenwick_update_samples: list[
            float
        ] = []

        for _ in range(
            repeats
        ):
            update_tree = SegmentTree(
                values
            )

            start = time.perf_counter()

            for index, delta in zip(
                update_indices,
                update_deltas,
            ):
                update_tree.range_add(
                    index,
                    index,
                    delta,
                )

            segment_update_samples.append(
                time.perf_counter()
                - start
            )

            update_fenwick = FenwickTree(
                values
            )

            start = time.perf_counter()

            for index, delta in zip(
                update_indices,
                update_deltas,
            ):
                update_fenwick.add(
                    index,
                    delta,
                )

            fenwick_update_samples.append(
                time.perf_counter()
                - start
            )

        rows.append(
            {
                "size": size,
                "query_count": query_count,
                "segment_query_us": (
                    statistics.median(
                        segment_query_time
                        for _ in range(
                            1
                        )
                    )
                    / query_count
                    * 1_000_000
                ),
                "fenwick_query_us": (
                    fenwick_query_time
                    / query_count
                    * 1_000_000
                ),
                "segment_update_us": (
                    statistics.median(
                        segment_update_samples
                    )
                    / update_count
                    * 1_000_000
                ),
                "fenwick_update_us": (
                    statistics.median(
                        fenwick_update_samples
                    )
                    / update_count
                    * 1_000_000
                ),
            }
        )

    return rows


def collect_unique_persistent_nodes(
    tree: PersistentSegmentTree,
) -> list[PersistentNode]:
    """Return all unique nodes reachable from every persistent version."""
    seen: set[int] = set()
    nodes: list[
        PersistentNode
    ] = []

    stack: list[
        PersistentNode
    ] = [
        tree.root(
            version
        )
        for version in range(
            tree.version_count
        )
    ]

    while stack:
        node = stack.pop()

        identity = id(
            node
        )

        if identity in seen:
            continue

        seen.add(
            identity
        )

        nodes.append(
            node
        )

        if node.left is not None:
            stack.append(
                node.left
            )

        if node.right is not None:
            stack.append(
                node.right
            )

    return nodes


def benchmark_persistent_overhead(
    *,
    quick: bool,
) -> list[dict]:
    """Benchmark persistent update time and structural memory overhead."""
    rng = random.Random(
        2026
    )

    if quick:
        sizes = [
            256,
            1024,
        ]

        update_count = 100
        repeats = 3

    else:
        sizes = [
            256,
            1024,
            4096,
            16384,
        ]

        update_count = 500
        repeats = 5

    rows: list[dict] = []

    for size in sizes:
        values = [
            rng.randint(
                -1000,
                1000,
            )
            for _ in range(
                size
            )
        ]

        updates = [
            (
                rng.randrange(
                    size
                ),
                rng.randint(
                    -1000,
                    1000,
                ),
            )
            for _ in range(
                update_count
            )
        ]

        timing_samples: list[
            float
        ] = []

        for _ in range(
            repeats
        ):
            timing_tree = PersistentSegmentTree(
                values
            )

            start = time.perf_counter()

            for index, value in updates:
                timing_tree.update(
                    index,
                    value,
                )

            timing_samples.append(
                time.perf_counter()
                - start
            )

        tree = PersistentSegmentTree(
            values
        )

        for index, value in updates:
            tree.update(
                index,
                value,
            )

        nodes = collect_unique_persistent_nodes(
            tree
        )

        persistent_node_bytes = sum(
            sys.getsizeof(
                node
            )
            for node in nodes
        )

        versions = tree.version_count

        full_copy_reference_bytes = (
            versions
            * sys.getsizeof(
                [
                    None
                ] * size
            )
        )

        full_copy_slots = (
            versions
            * size
        )

        rows.append(
            {
                "size": size,
                "updates": update_count,
                "versions": versions,
                "update_us": (
                    statistics.median(
                        timing_samples
                    )
                    / update_count
                    * 1_000_000
                ),
                "unique_nodes": len(
                    nodes
                ),
                "nodes_per_update": (
                    (
                        len(
                            nodes
                        )
                        - (
                            2 * size
                            - 1
                        )
                    )
                    / update_count
                ),
                "full_copy_slots": full_copy_slots,
                "persistent_node_bytes": persistent_node_bytes,
                "full_copy_reference_bytes": full_copy_reference_bytes,
            }
        )

    return rows


def naive_select1(
    bits: list[int],
    occurrence: int,
) -> int:
    """Return the position of the occurrence-th 1 by scanning."""
    count = 0

    for index, bit in enumerate(
        bits
    ):
        if bit == 1:
            count += 1

            if count == occurrence:
                return index

    raise IndexError(
        "Occurrence does not exist."
    )


def benchmark_rank_select(
    *,
    quick: bool,
) -> list[dict]:
    """Benchmark rank/select queries against direct scans."""
    rng = random.Random(
        1337
    )

    if quick:
        sizes = [
            1000,
            5000,
        ]

        query_count = 50
        repeats = 3

    else:
        sizes = [
            1000,
            5000,
            10000,
            50000,
        ]

        query_count = 150
        repeats = 5

    rows: list[dict] = []

    for size in sizes:
        bits = [
            rng.randint(
                0,
                1,
            )
            for _ in range(
                size
            )
        ]

        structure = RankSelect(
            bits
        )

        rank_indices = [
            rng.randrange(
                size
            )
            for _ in range(
                query_count
            )
        ]

        select_occurrences = [
            rng.randint(
                1,
                structure.total_ones,
            )
            for _ in range(
                query_count
            )
        ]

        def indexed_rank() -> None:
            total = 0

            for index in rank_indices:
                total += structure.rank1(
                    index
                )

            if total < 0:
                raise RuntimeError

        def naive_rank() -> None:
            total = 0

            for index in rank_indices:
                total += sum(
                    bits[
                        : index + 1
                    ]
                )

            if total < 0:
                raise RuntimeError

        def indexed_select() -> None:
            total = 0

            for occurrence in select_occurrences:
                total += structure.select1(
                    occurrence
                )

            if total < 0:
                raise RuntimeError

        def scanning_select() -> None:
            total = 0

            for occurrence in select_occurrences:
                total += naive_select1(
                    bits,
                    occurrence,
                )

            if total < 0:
                raise RuntimeError

        indexed_rank_time = median_elapsed(
            indexed_rank,
            repeats=repeats,
        )

        naive_rank_time = median_elapsed(
            naive_rank,
            repeats=repeats,
        )

        indexed_select_time = median_elapsed(
            indexed_select,
            repeats=repeats,
        )

        naive_select_time = median_elapsed(
            scanning_select,
            repeats=repeats,
        )

        rows.append(
            {
                "size": size,
                "queries": query_count,
                "rank_select_rank_us": (
                    indexed_rank_time
                    / query_count
                    * 1_000_000
                ),
                "naive_rank_us": (
                    naive_rank_time
                    / query_count
                    * 1_000_000
                ),
                "rank_select_select_us": (
                    indexed_select_time
                    / query_count
                    * 1_000_000
                ),
                "naive_select_us": (
                    naive_select_time
                    / query_count
                    * 1_000_000
                ),
            }
        )

    return rows


def benchmark_wavelet(
    *,
    quick: bool,
) -> list[dict]:
    """Benchmark Wavelet Tree range queries and routing-bit storage."""
    rng = random.Random(
        8675309
    )

    alphabet = [
        "A",
        "C",
        "G",
        "T",
    ]

    if quick:
        sizes = [
            1000,
            5000,
        ]

        query_count = 75
        repeats = 3

    else:
        sizes = [
            1000,
            5000,
            10000,
            50000,
        ]

        query_count = 300
        repeats = 5

    rows: list[dict] = []

    for size in sizes:
        sequence = "".join(
            rng.choice(
                alphabet
            )
            for _ in range(
                size
            )
        )

        build_start = time.perf_counter()

        tree = WaveletTree(
            sequence
        )

        build_seconds = (
            time.perf_counter()
            - build_start
        )

        queries: list[
            tuple[
                str,
                int,
                int,
            ]
        ] = []

        for _ in range(
            query_count
        ):
            left = rng.randrange(
                size
            )

            right = rng.randrange(
                left,
                size,
            )

            symbol = rng.choice(
                alphabet
            )

            queries.append(
                (
                    symbol,
                    left,
                    right,
                )
            )

        def wavelet_queries() -> None:
            total = 0

            for symbol, left, right in queries:
                total += tree.range_count(
                    symbol,
                    left,
                    right,
                )

            if total < 0:
                raise RuntimeError

        def naive_queries() -> None:
            total = 0

            for symbol, left, right in queries:
                total += sequence[
                    left : right + 1
                ].count(
                    symbol
                )

            if total < 0:
                raise RuntimeError

        wavelet_time = median_elapsed(
            wavelet_queries,
            repeats=repeats,
        )

        naive_time = median_elapsed(
            naive_queries,
            repeats=repeats,
        )

        routing_bits = tree.bit_count()

        ascii_bits = (
            size
            * 8
        )

        rows.append(
            {
                "size": size,
                "queries": query_count,
                "build_ms": (
                    build_seconds
                    * 1000
                ),
                "wavelet_query_us": (
                    wavelet_time
                    / query_count
                    * 1_000_000
                ),
                "naive_query_us": (
                    naive_time
                    / query_count
                    * 1_000_000
                ),
                "routing_bits": routing_bits,
                "ascii_bits": ascii_bits,
                "routing_to_ascii_ratio": (
                    routing_bits
                    / ascii_bits
                ),
            }
        )

    return rows


def random_square_matrix(
    size: int,
    rng: random.Random,
) -> list[list[int]]:
    """Create a deterministic random square matrix."""
    return [
        [
            rng.randint(
                -10,
                10,
            )
            for _ in range(
                size
            )
        ]
        for _ in range(
            size
        )
    ]


def benchmark_cache_oblivious_matrix(
    *,
    quick: bool,
) -> list[dict]:
    """Benchmark naive and recursive matrix multiplication."""
    rng = random.Random(
        42
    )

    if quick:
        sizes = [
            8,
            16,
            24,
        ]

        repeats = 2

    else:
        sizes = [
            16,
            32,
            64,
            96,
        ]

        repeats = 3

    rows: list[dict] = []

    for size in sizes:
        first = random_square_matrix(
            size,
            rng,
        )

        second = random_square_matrix(
            size,
            rng,
        )

        expected = naive_matrix_multiply(
            first,
            second,
        )

        actual = cache_oblivious_matrix_multiply(
            first,
            second,
            base_case=16,
        )

        if not matrices_equal(
            expected,
            actual,
        ):
            raise RuntimeError(
                "Matrix benchmark implementations disagree."
            )

        naive_time = median_elapsed(
            lambda: naive_matrix_multiply(
                first,
                second,
            ),
            repeats=repeats,
        )

        recursive_time = median_elapsed(
            lambda: cache_oblivious_matrix_multiply(
                first,
                second,
                base_case=16,
            ),
            repeats=repeats,
        )

        rows.append(
            {
                "size": size,
                "naive_ms": (
                    naive_time
                    * 1000
                ),
                "cache_oblivious_ms": (
                    recursive_time
                    * 1000
                ),
                "recursive_to_naive_ratio": (
                    recursive_time
                    / naive_time
                ),
            }
        )

    return rows


def benchmark_layout_cache(
    *,
    quick: bool,
) -> list[dict]:
    """Compare simulated heap and vEB cache misses."""
    if quick:
        sizes = [
            31,
            63,
        ]

    else:
        sizes = [
            31,
            63,
            127,
            255,
            511,
        ]

    rows: list[dict] = []

    for node_count in sizes:
        accesses = leaf_search_sequence(
            node_count
        )

        stats = compare_heap_and_veb(
            node_count,
            accesses,
            block_size=4,
            cache_blocks=8,
        )

        heap_misses = int(
            stats[
                "heap"
            ][
                "misses"
            ]
        )

        veb_misses = int(
            stats[
                "veb"
            ][
                "misses"
            ]
        )

        rows.append(
            {
                "nodes": node_count,
                "accesses": len(
                    accesses
                ),
                "heap_misses": heap_misses,
                "veb_misses": veb_misses,
                "heap_miss_rate": stats[
                    "heap"
                ][
                    "miss_rate"
                ],
                "veb_miss_rate": stats[
                    "veb"
                ][
                    "miss_rate"
                ],
                "miss_reduction_percent": (
                    0.0
                    if heap_misses == 0
                    else (
                        (
                            heap_misses
                            - veb_misses
                        )
                        / heap_misses
                        * 100
                    )
                ),
            }
        )

    return rows


def save_segment_fenwick_plot(
    rows: list[dict],
    output_dir: Path,
) -> None:
    """Save query-time comparison plot."""
    sizes = [
        row[
            "size"
        ]
        for row in rows
    ]

    plt.figure(
        figsize=(
            8,
            5,
        )
    )

    plt.plot(
        sizes,
        [
            row[
                "segment_query_us"
            ]
            for row in rows
        ],
        marker="o",
        label="Segment Tree",
    )

    plt.plot(
        sizes,
        [
            row[
                "fenwick_query_us"
            ]
            for row in rows
        ],
        marker="o",
        label="Fenwick Tree",
    )

    plt.xlabel(
        "Input Size"
    )

    plt.ylabel(
        "Median Query Time (microseconds)"
    )

    plt.title(
        "Segment Tree vs Fenwick Tree Range-Sum Queries"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir
        / "segment_vs_fenwick_queries.png",
        dpi=150,
    )

    plt.close()


def save_persistent_plot(
    rows: list[dict],
    output_dir: Path,
) -> None:
    """Save persistent structural-overhead plot."""
    sizes = [
        row[
            "size"
        ]
        for row in rows
    ]

    plt.figure(
        figsize=(
            8,
            5,
        )
    )

    plt.plot(
        sizes,
        [
            row[
                "unique_nodes"
            ]
            for row in rows
        ],
        marker="o",
        label="Persistent Unique Nodes",
    )

    plt.plot(
        sizes,
        [
            row[
                "full_copy_slots"
            ]
            for row in rows
        ],
        marker="o",
        label="Full-Copy Value Slots",
    )

    plt.xlabel(
        "Initial Array Size"
    )

    plt.ylabel(
        "Structural Units"
    )

    plt.title(
        "Persistent Structural Sharing vs Full Copies"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir
        / "persistent_overhead.png",
        dpi=150,
    )

    plt.close()


def save_rank_select_plot(
    rows: list[dict],
    output_dir: Path,
) -> None:
    """Save rank-query timing plot."""
    sizes = [
        row[
            "size"
        ]
        for row in rows
    ]

    plt.figure(
        figsize=(
            8,
            5,
        )
    )

    plt.plot(
        sizes,
        [
            row[
                "rank_select_rank_us"
            ]
            for row in rows
        ],
        marker="o",
        label="RankSelect rank1",
    )

    plt.plot(
        sizes,
        [
            row[
                "naive_rank_us"
            ]
            for row in rows
        ],
        marker="o",
        label="Naive Prefix Count",
    )

    plt.xlabel(
        "Bit-Vector Size"
    )

    plt.ylabel(
        "Median Query Time (microseconds)"
    )

    plt.title(
        "Rank Query Performance"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir
        / "rank_select_performance.png",
        dpi=150,
    )

    plt.close()


def save_wavelet_plot(
    rows: list[dict],
    output_dir: Path,
) -> None:
    """Save Wavelet Tree routing-bit comparison plot."""
    sizes = [
        row[
            "size"
        ]
        for row in rows
    ]

    plt.figure(
        figsize=(
            8,
            5,
        )
    )

    plt.plot(
        sizes,
        [
            row[
                "routing_bits"
            ]
            for row in rows
        ],
        marker="o",
        label="Wavelet Routing Bits",
    )

    plt.plot(
        sizes,
        [
            row[
                "ascii_bits"
            ]
            for row in rows
        ],
        marker="o",
        label="8-bit Text Baseline",
    )

    plt.xlabel(
        "DNA Sequence Length"
    )

    plt.ylabel(
        "Bits"
    )

    plt.title(
        "Wavelet Routing Bits vs 8-bit DNA Text"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir
        / "wavelet_storage.png",
        dpi=150,
    )

    plt.close()


def save_matrix_plot(
    rows: list[dict],
    output_dir: Path,
) -> None:
    """Save matrix multiplication timing plot."""
    sizes = [
        row[
            "size"
        ]
        for row in rows
    ]

    plt.figure(
        figsize=(
            8,
            5,
        )
    )

    plt.plot(
        sizes,
        [
            row[
                "naive_ms"
            ]
            for row in rows
        ],
        marker="o",
        label="Naive",
    )

    plt.plot(
        sizes,
        [
            row[
                "cache_oblivious_ms"
            ]
            for row in rows
        ],
        marker="o",
        label="Recursive",
    )

    plt.xlabel(
        "Square Matrix Dimension"
    )

    plt.ylabel(
        "Median Time (milliseconds)"
    )

    plt.title(
        "Naive vs Recursive Matrix Multiplication"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir
        / "cache_oblivious_matrix.png",
        dpi=150,
    )

    plt.close()


def save_layout_plot(
    rows: list[dict],
    output_dir: Path,
) -> None:
    """Save simulated cache-miss comparison plot."""
    sizes = [
        row[
            "nodes"
        ]
        for row in rows
    ]

    plt.figure(
        figsize=(
            8,
            5,
        )
    )

    plt.plot(
        sizes,
        [
            row[
                "heap_misses"
            ]
            for row in rows
        ],
        marker="o",
        label="Heap Layout",
    )

    plt.plot(
        sizes,
        [
            row[
                "veb_misses"
            ]
            for row in rows
        ],
        marker="o",
        label="vEB Layout",
    )

    plt.xlabel(
        "Tree Nodes"
    )

    plt.ylabel(
        "Simulated Cache Misses"
    )

    plt.title(
        "Heap vs van Emde Boas Layout Locality"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir
        / "veb_cache_misses.png",
        dpi=150,
    )

    plt.close()


def print_results(
    title: str,
    rows: list[dict],
) -> None:
    """Print benchmark rows in a readable form."""
    print()
    print(
        title
    )

    for row in rows:
        print(
            row
        )


def run_benchmarks(
    *,
    output_dir: Path,
    quick: bool,
) -> None:
    """Run all Week 13 benchmarks and save results."""
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    segment_rows = benchmark_segment_vs_fenwick(
        quick=quick
    )

    persistent_rows = benchmark_persistent_overhead(
        quick=quick
    )

    rank_rows = benchmark_rank_select(
        quick=quick
    )

    wavelet_rows = benchmark_wavelet(
        quick=quick
    )

    matrix_rows = benchmark_cache_oblivious_matrix(
        quick=quick
    )

    layout_rows = benchmark_layout_cache(
        quick=quick
    )

    write_csv(
        output_dir
        / "segment_fenwick_results.csv",
        segment_rows,
    )

    write_csv(
        output_dir
        / "persistent_overhead_results.csv",
        persistent_rows,
    )

    write_csv(
        output_dir
        / "rank_select_results.csv",
        rank_rows,
    )

    write_csv(
        output_dir
        / "wavelet_results.csv",
        wavelet_rows,
    )

    write_csv(
        output_dir
        / "cache_oblivious_matrix_results.csv",
        matrix_rows,
    )

    write_csv(
        output_dir
        / "layout_cache_results.csv",
        layout_rows,
    )

    save_segment_fenwick_plot(
        segment_rows,
        output_dir,
    )

    save_persistent_plot(
        persistent_rows,
        output_dir,
    )

    save_rank_select_plot(
        rank_rows,
        output_dir,
    )

    save_wavelet_plot(
        wavelet_rows,
        output_dir,
    )

    save_matrix_plot(
        matrix_rows,
        output_dir,
    )

    save_layout_plot(
        layout_rows,
        output_dir,
    )

    print_results(
        "Segment Tree vs Fenwick Tree",
        segment_rows,
    )

    print_results(
        "Persistent Tree Overhead",
        persistent_rows,
    )

    print_results(
        "Rank/Select",
        rank_rows,
    )

    print_results(
        "Wavelet Tree",
        wavelet_rows,
    )

    print_results(
        "Cache-Oblivious Matrix Operations",
        matrix_rows,
    )

    print_results(
        "Heap vs vEB Cache Simulation",
        layout_rows,
    )

    print()
    print(
        f"Results saved to: {output_dir}"
    )


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the Week 13 advanced data structures project."
        )
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run smaller validation benchmarks.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory for CSV and PNG output.",
    )

    arguments = parser.parse_args()

    run_benchmarks(
        output_dir=arguments.output,
        quick=arguments.quick,
    )


if __name__ == "__main__":
    main()