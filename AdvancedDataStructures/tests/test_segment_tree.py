"""Tests for the Week 13 SegmentTree implementation."""

import random

import pytest

from AdvancedDataStructures.advds.trees.segment_tree import (
    SegmentTree,
)


def test_build_and_length():
    tree = SegmentTree(
        [4, 2, 7, 1, 9]
    )

    assert len(tree) == 5


def test_full_range_queries():
    tree = SegmentTree(
        [4, 2, 7, 1, 9]
    )

    assert tree.range_sum(0, 4) == 23
    assert tree.range_min(0, 4) == 1
    assert tree.range_max(0, 4) == 9


def test_partial_range_queries():
    tree = SegmentTree(
        [4, 2, 7, 1, 9]
    )

    assert tree.range_sum(1, 3) == 10
    assert tree.range_min(1, 3) == 1
    assert tree.range_max(1, 3) == 7


def test_single_element_query():
    tree = SegmentTree(
        [10, 20, 30]
    )

    assert tree.query(
        1,
        1,
    ) == (
        20,
        20,
        20,
    )


def test_negative_values():
    tree = SegmentTree(
        [-5, -2, -8, -1]
    )

    assert tree.range_sum(0, 3) == -16
    assert tree.range_min(0, 3) == -8
    assert tree.range_max(0, 3) == -1


def test_range_add_full_tree():
    tree = SegmentTree(
        [1, 2, 3, 4]
    )

    tree.range_add(
        0,
        3,
        5,
    )

    assert tree.to_list() == [
        6,
        7,
        8,
        9,
    ]

    assert tree.range_sum(
        0,
        3,
    ) == 30

    assert tree.range_min(
        0,
        3,
    ) == 6

    assert tree.range_max(
        0,
        3,
    ) == 9


def test_range_add_partial():
    tree = SegmentTree(
        [1, 2, 3, 4, 5]
    )

    tree.range_add(
        1,
        3,
        10,
    )

    assert tree.to_list() == [
        1,
        12,
        13,
        14,
        5,
    ]


def test_repeated_overlapping_updates():
    tree = SegmentTree(
        [0, 0, 0, 0, 0]
    )

    tree.range_add(
        0,
        4,
        2,
    )

    tree.range_add(
        1,
        3,
        5,
    )

    tree.range_add(
        2,
        4,
        -1,
    )

    assert tree.to_list() == [
        2,
        7,
        6,
        6,
        1,
    ]

    assert tree.range_sum(
        0,
        4,
    ) == 22

    assert tree.range_min(
        0,
        4,
    ) == 1

    assert tree.range_max(
        0,
        4,
    ) == 7


def test_range_update_alias():
    tree = SegmentTree(
        [3, 3, 3]
    )

    tree.range_update(
        0,
        1,
        4,
    )

    assert tree.to_list() == [
        7,
        7,
        3,
    ]


def test_get():
    tree = SegmentTree(
        [8, 6, 4, 2]
    )

    assert tree.get(
        0
    ) == 8

    assert tree.get(
        3
    ) == 2


def test_empty_input_rejected():
    with pytest.raises(
        ValueError
    ):
        SegmentTree(
            []
        )


def test_non_numeric_input_rejected():
    with pytest.raises(
        TypeError
    ):
        SegmentTree(
            [
                1,
                "two",
                3,
            ]
        )


def test_invalid_ranges():
    tree = SegmentTree(
        [1, 2, 3]
    )

    with pytest.raises(
        IndexError
    ):
        tree.range_sum(
            -1,
            1,
        )

    with pytest.raises(
        IndexError
    ):
        tree.range_sum(
            0,
            3,
        )

    with pytest.raises(
        ValueError
    ):
        tree.range_sum(
            2,
            1,
        )


def test_non_integer_indices():
    tree = SegmentTree(
        [1, 2, 3]
    )

    with pytest.raises(
        TypeError
    ):
        tree.range_sum(
            0.0,
            2,
        )

    with pytest.raises(
        TypeError
    ):
        tree.range_sum(
            0,
            2.0,
        )


def test_non_numeric_update_rejected():
    tree = SegmentTree(
        [1, 2, 3]
    )

    with pytest.raises(
        TypeError
    ):
        tree.range_add(
            0,
            2,
            "bad",
        )


def test_float_values_and_updates():
    tree = SegmentTree(
        [
            1.5,
            2.5,
            3.5,
        ]
    )

    tree.range_add(
        0,
        1,
        0.5,
    )

    assert tree.to_list() == [
        2.0,
        3.0,
        3.5,
    ]

    assert tree.range_sum(
        0,
        2,
    ) == pytest.approx(
        8.5
    )


def test_randomized_queries_match_plain_list():
    rng = random.Random(
        5300
    )

    values = [
        rng.randint(
            -100,
            100,
        )
        for _ in range(
            50
        )
    ]

    tree = SegmentTree(
        values
    )

    for _ in range(
        200
    ):
        left = rng.randrange(
            len(
                values
            )
        )

        right = rng.randrange(
            left,
            len(
                values
            ),
        )

        expected = values[
            left : right + 1
        ]

        assert tree.range_sum(
            left,
            right,
        ) == sum(
            expected
        )

        assert tree.range_min(
            left,
            right,
        ) == min(
            expected
        )

        assert tree.range_max(
            left,
            right,
        ) == max(
            expected
        )


def test_randomized_updates_and_queries_match_plain_list():
    rng = random.Random(
        2026
    )

    values = [
        rng.randint(
            -50,
            50,
        )
        for _ in range(
            40
        )
    ]

    tree = SegmentTree(
        values
    )

    for _ in range(
        150
    ):
        if rng.random() < 0.55:
            left = rng.randrange(
                len(
                    values
                )
            )

            right = rng.randrange(
                left,
                len(
                    values
                ),
            )

            delta = rng.randint(
                -20,
                20,
            )

            tree.range_add(
                left,
                right,
                delta,
            )

            for index in range(
                left,
                right + 1,
            ):
                values[
                    index
                ] += delta

        else:
            left = rng.randrange(
                len(
                    values
                )
            )

            right = rng.randrange(
                left,
                len(
                    values
                ),
            )

            expected = values[
                left : right + 1
            ]

            assert tree.query(
                left,
                right,
            ) == (
                sum(
                    expected
                ),
                min(
                    expected
                ),
                max(
                    expected
                ),
            )

    assert tree.to_list() == values