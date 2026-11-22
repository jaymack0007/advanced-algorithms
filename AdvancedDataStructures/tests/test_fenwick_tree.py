"""Tests for the Week 13 FenwickTree implementation."""

import random

import pytest

from AdvancedDataStructures.advds.trees.fenwick_tree import (
    FenwickTree,
)


def test_build_and_length():
    tree = FenwickTree(
        [4, 2, 7, 1, 9]
    )

    assert len(tree) == 5


def test_prefix_sums():
    tree = FenwickTree(
        [4, 2, 7, 1, 9]
    )

    assert tree.prefix_sum(0) == 4
    assert tree.prefix_sum(1) == 6
    assert tree.prefix_sum(2) == 13
    assert tree.prefix_sum(4) == 23


def test_range_sums():
    tree = FenwickTree(
        [4, 2, 7, 1, 9]
    )

    assert tree.range_sum(0, 4) == 23
    assert tree.range_sum(1, 3) == 10
    assert tree.range_sum(2, 2) == 7


def test_add_update():
    tree = FenwickTree(
        [1, 2, 3, 4]
    )

    tree.add(
        2,
        5,
    )

    assert tree.to_list() == [
        1,
        2,
        8,
        4,
    ]

    assert tree.prefix_sum(
        3
    ) == 15


def test_set_update():
    tree = FenwickTree(
        [1, 2, 3, 4]
    )

    tree.update(
        1,
        10,
    )

    assert tree.to_list() == [
        1,
        10,
        3,
        4,
    ]

    assert tree.range_sum(
        0,
        3,
    ) == 18


def test_repeated_updates():
    tree = FenwickTree(
        [0, 0, 0, 0]
    )

    tree.add(
        0,
        5,
    )

    tree.add(
        0,
        -2,
    )

    tree.add(
        3,
        7,
    )

    tree.update(
        1,
        4,
    )

    assert tree.to_list() == [
        3,
        4,
        0,
        7,
    ]

    assert tree.range_sum(
        0,
        3,
    ) == 14


def test_negative_values():
    tree = FenwickTree(
        [-5, -2, -8, -1]
    )

    assert tree.prefix_sum(
        3
    ) == -16

    assert tree.range_sum(
        1,
        2,
    ) == -10


def test_float_values():
    tree = FenwickTree(
        [
            1.5,
            2.5,
            3.5,
        ]
    )

    assert tree.prefix_sum(
        2
    ) == pytest.approx(
        7.5
    )

    tree.add(
        1,
        0.5,
    )

    assert tree.range_sum(
        0,
        2,
    ) == pytest.approx(
        8.0
    )


def test_get():
    tree = FenwickTree(
        [8, 6, 4, 2]
    )

    assert tree.get(
        0
    ) == 8

    assert tree.get(
        3
    ) == 2


def test_to_list_returns_copy():
    tree = FenwickTree(
        [1, 2, 3]
    )

    values = tree.to_list()

    values[0] = 999

    assert tree.get(
        0
    ) == 1


def test_empty_input_rejected():
    with pytest.raises(
        ValueError
    ):
        FenwickTree(
            []
        )


def test_non_numeric_input_rejected():
    with pytest.raises(
        TypeError
    ):
        FenwickTree(
            [
                1,
                "two",
                3,
            ]
        )


def test_invalid_index():
    tree = FenwickTree(
        [1, 2, 3]
    )

    with pytest.raises(
        IndexError
    ):
        tree.prefix_sum(
            -1
        )

    with pytest.raises(
        IndexError
    ):
        tree.prefix_sum(
            3
        )


def test_invalid_range():
    tree = FenwickTree(
        [1, 2, 3]
    )

    with pytest.raises(
        ValueError
    ):
        tree.range_sum(
            2,
            1,
        )


def test_non_integer_index():
    tree = FenwickTree(
        [1, 2, 3]
    )

    with pytest.raises(
        TypeError
    ):
        tree.prefix_sum(
            1.5
        )


def test_non_numeric_add_rejected():
    tree = FenwickTree(
        [1, 2, 3]
    )

    with pytest.raises(
        TypeError
    ):
        tree.add(
            1,
            "bad",
        )


def test_non_numeric_update_rejected():
    tree = FenwickTree(
        [1, 2, 3]
    )

    with pytest.raises(
        TypeError
    ):
        tree.update(
            1,
            "bad",
        )


def test_randomized_prefix_and_range_sums():
    rng = random.Random(
        5300
    )

    values = [
        rng.randint(
            -100,
            100,
        )
        for _ in range(
            60
        )
    ]

    tree = FenwickTree(
        values
    )

    for _ in range(
        250
    ):
        index = rng.randrange(
            len(
                values
            )
        )

        assert tree.prefix_sum(
            index
        ) == sum(
            values[
                : index + 1
            ]
        )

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

        assert tree.range_sum(
            left,
            right,
        ) == sum(
            values[
                left : right + 1
            ]
        )


def test_randomized_updates_match_plain_list():
    rng = random.Random(
        2026
    )

    values = [
        rng.randint(
            -50,
            50,
        )
        for _ in range(
            50
        )
    ]

    tree = FenwickTree(
        values
    )

    for _ in range(
        200
    ):
        index = rng.randrange(
            len(
                values
            )
        )

        if rng.random() < 0.5:
            delta = rng.randint(
                -20,
                20,
            )

            tree.add(
                index,
                delta,
            )

            values[
                index
            ] += delta

        else:
            new_value = rng.randint(
                -100,
                100,
            )

            tree.update(
                index,
                new_value,
            )

            values[
                index
            ] = new_value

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

        assert tree.range_sum(
            left,
            right,
        ) == sum(
            values[
                left : right + 1
            ]
        )

    assert tree.to_list() == values