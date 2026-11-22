"""Tests for Week 13 tree layouts and cache simulation."""

import pytest

from AdvancedDataStructures.advds.cache_oblivious.layouts import (
    cache_statistics,
    compare_heap_and_veb,
    heap_layout,
    layout_positions,
    leaf_indices,
    leaf_search_sequence,
    root_to_node_path,
    simulate_cache_misses,
    van_emde_boas_layout,
)


def test_heap_layout():
    assert heap_layout(
        7
    ) == [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
    ]


def test_veb_layout_seven_nodes():
    assert van_emde_boas_layout(
        7
    ) == [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
    ]


def test_veb_layout_fifteen_nodes():
    assert van_emde_boas_layout(
        15
    ) == [
        0,
        1,
        2,
        3,
        7,
        8,
        4,
        9,
        10,
        5,
        11,
        12,
        6,
        13,
        14,
    ]


def test_veb_layout_is_permutation():
    for node_count in [
        1,
        3,
        7,
        15,
        31,
        63,
    ]:
        layout = van_emde_boas_layout(
            node_count
        )

        assert sorted(
            layout
        ) == list(
            range(
                node_count
            )
        )


def test_layout_positions():
    positions = layout_positions(
        [
            0,
            2,
            1,
        ]
    )

    assert positions == {
        0: 0,
        2: 1,
        1: 2,
    }


def test_duplicate_layout_rejected():
    with pytest.raises(
        ValueError
    ):
        layout_positions(
            [
                0,
                1,
                1,
            ]
        )


def test_empty_layout_rejected():
    with pytest.raises(
        ValueError
    ):
        layout_positions(
            []
        )


def test_root_to_node_path():
    assert root_to_node_path(
        15,
        14,
    ) == [
        0,
        2,
        6,
        14,
    ]

    assert root_to_node_path(
        15,
        7,
    ) == [
        0,
        1,
        3,
        7,
    ]


def test_root_path():
    assert root_to_node_path(
        15,
        0,
    ) == [
        0
    ]


def test_leaf_indices():
    assert leaf_indices(
        15
    ) == [
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
    ]


def test_leaf_search_sequence_length():
    sequence = leaf_search_sequence(
        15
    )

    assert len(
        sequence
    ) == 32


def test_simple_cache_misses():
    layout = [
        0,
        1,
        2,
        3,
    ]

    accesses = [
        0,
        1,
        2,
        3,
    ]

    assert simulate_cache_misses(
        accesses,
        layout,
        block_size=2,
        cache_blocks=2,
    ) == 2


def test_repeated_access_cache_hits():
    layout = [
        0,
        1,
        2,
        3,
    ]

    accesses = [
        0,
        1,
        0,
        1,
    ]

    assert simulate_cache_misses(
        accesses,
        layout,
        block_size=2,
        cache_blocks=1,
    ) == 1


def test_lru_eviction():
    layout = [
        0,
        1,
        2,
        3,
    ]

    accesses = [
        0,
        2,
        0,
    ]

    assert simulate_cache_misses(
        accesses,
        layout,
        block_size=2,
        cache_blocks=1,
    ) == 3


def test_cache_statistics():
    layout = [
        0,
        1,
        2,
        3,
    ]

    accesses = [
        0,
        1,
        2,
        3,
    ]

    stats = cache_statistics(
        accesses,
        layout,
        block_size=2,
        cache_blocks=2,
    )

    assert stats == {
        "accesses": 4,
        "hits": 2,
        "misses": 2,
        "miss_rate": 0.5,
    }


def test_empty_access_statistics():
    stats = cache_statistics(
        [],
        [
            0
        ],
    )

    assert stats == {
        "accesses": 0,
        "hits": 0,
        "misses": 0,
        "miss_rate": 0.0,
    }


def test_heap_vs_veb_example():
    stats = compare_heap_and_veb(
        15,
        leaf_search_sequence(
            15
        ),
        block_size=4,
        cache_blocks=2,
    )

    assert stats[
        "heap"
    ][
        "misses"
    ] == 20

    assert stats[
        "veb"
    ][
        "misses"
    ] == 5


def test_veb_improves_locality_for_example():
    stats = compare_heap_and_veb(
        63,
        leaf_search_sequence(
            63
        ),
        block_size=4,
        cache_blocks=4,
    )

    assert stats[
        "veb"
    ][
        "misses"
    ] <= stats[
        "heap"
    ][
        "misses"
    ]


def test_non_perfect_tree_rejected():
    with pytest.raises(
        ValueError
    ):
        van_emde_boas_layout(
            10
        )


def test_invalid_node_count():
    with pytest.raises(
        ValueError
    ):
        heap_layout(
            0
        )

    with pytest.raises(
        ValueError
    ):
        van_emde_boas_layout(
            0
        )


def test_invalid_target():
    with pytest.raises(
        IndexError
    ):
        root_to_node_path(
            7,
            7,
        )


def test_invalid_cache_block_size():
    with pytest.raises(
        ValueError
    ):
        simulate_cache_misses(
            [
                0
            ],
            [
                0
            ],
            block_size=0,
        )


def test_invalid_cache_capacity():
    with pytest.raises(
        ValueError
    ):
        simulate_cache_misses(
            [
                0
            ],
            [
                0
            ],
            cache_blocks=0,
        )


def test_unknown_access_node_rejected():
    with pytest.raises(
        ValueError
    ):
        simulate_cache_misses(
            [
                0,
                5,
            ],
            [
                0,
                1,
                2,
            ],
        )