"""Tests for the Week 13 cache-oblivious matrix operations."""

import random

import pytest

from AdvancedDataStructures.advds.cache_oblivious.matrix_ops import (
    cache_oblivious_matrix_multiply,
    cache_oblivious_transpose,
    matrices_equal,
    naive_matrix_multiply,
    naive_transpose,
)


def test_two_by_two_multiplication():
    first = [
        [1, 2],
        [3, 4],
    ]

    second = [
        [5, 6],
        [7, 8],
    ]

    expected = [
        [19, 22],
        [43, 50],
    ]

    assert naive_matrix_multiply(
        first,
        second,
    ) == expected

    assert cache_oblivious_matrix_multiply(
        first,
        second,
        base_case=1,
    ) == expected


def test_rectangular_multiplication():
    first = [
        [1, 2, 3],
        [4, 5, 6],
    ]

    second = [
        [7, 8],
        [9, 10],
        [11, 12],
    ]

    expected = [
        [58, 64],
        [139, 154],
    ]

    assert naive_matrix_multiply(
        first,
        second,
    ) == expected

    assert cache_oblivious_matrix_multiply(
        first,
        second,
        base_case=1,
    ) == expected


def test_single_row_multiplication():
    first = [
        [1, 2, 3]
    ]

    second = [
        [4],
        [5],
        [6],
    ]

    expected = [
        [32]
    ]

    assert naive_matrix_multiply(
        first,
        second,
    ) == expected

    assert cache_oblivious_matrix_multiply(
        first,
        second,
        base_case=1,
    ) == expected


def test_identity_multiplication():
    matrix = [
        [3, 4, 5],
        [6, 7, 8],
        [9, 10, 11],
    ]

    identity = [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]

    assert naive_matrix_multiply(
        matrix,
        identity,
    ) == matrix

    assert cache_oblivious_matrix_multiply(
        matrix,
        identity,
        base_case=1,
    ) == matrix


def test_negative_values():
    first = [
        [-1, 2],
        [3, -4],
    ]

    second = [
        [5, -6],
        [-7, 8],
    ]

    expected = naive_matrix_multiply(
        first,
        second,
    )

    assert cache_oblivious_matrix_multiply(
        first,
        second,
        base_case=1,
    ) == expected


def test_float_values():
    first = [
        [1.5, 2.0],
        [3.25, 4.5],
    ]

    second = [
        [2.0, 1.0],
        [0.5, 3.0],
    ]

    expected = naive_matrix_multiply(
        first,
        second,
    )

    actual = cache_oblivious_matrix_multiply(
        first,
        second,
        base_case=1,
    )

    assert matrices_equal(
        expected,
        actual,
    )


def test_square_transpose():
    matrix = [
        [1, 2],
        [3, 4],
    ]

    expected = [
        [1, 3],
        [2, 4],
    ]

    assert naive_transpose(
        matrix
    ) == expected

    assert cache_oblivious_transpose(
        matrix,
        base_case=1,
    ) == expected


def test_rectangular_transpose():
    matrix = [
        [1, 2, 3],
        [4, 5, 6],
    ]

    expected = [
        [1, 4],
        [2, 5],
        [3, 6],
    ]

    assert naive_transpose(
        matrix
    ) == expected

    assert cache_oblivious_transpose(
        matrix,
        base_case=1,
    ) == expected


def test_single_row_transpose():
    matrix = [
        [1, 2, 3, 4]
    ]

    expected = [
        [1],
        [2],
        [3],
        [4],
    ]

    assert cache_oblivious_transpose(
        matrix,
        base_case=1,
    ) == expected


def test_matrices_equal():
    first = [
        [1.0, 2.0],
        [3.0, 4.0],
    ]

    second = [
        [1.0, 2.0],
        [3.0, 4.0 + 1e-10],
    ]

    assert matrices_equal(
        first,
        second,
    )


def test_matrices_not_equal():
    first = [
        [1, 2],
        [3, 4],
    ]

    second = [
        [1, 2],
        [3, 5],
    ]

    assert not matrices_equal(
        first,
        second,
    )


def test_dimension_mismatch_rejected():
    first = [
        [1, 2, 3]
    ]

    second = [
        [1, 2],
        [3, 4],
    ]

    with pytest.raises(
        ValueError
    ):
        naive_matrix_multiply(
            first,
            second,
        )

    with pytest.raises(
        ValueError
    ):
        cache_oblivious_matrix_multiply(
            first,
            second,
        )


def test_empty_matrix_rejected():
    with pytest.raises(
        ValueError
    ):
        naive_transpose(
            []
        )


def test_ragged_matrix_rejected():
    matrix = [
        [1, 2],
        [3],
    ]

    with pytest.raises(
        ValueError
    ):
        naive_transpose(
            matrix
        )

    with pytest.raises(
        ValueError
    ):
        cache_oblivious_transpose(
            matrix
        )


def test_non_numeric_values_rejected():
    matrix = [
        [1, 2],
        [3, "bad"],
    ]

    with pytest.raises(
        TypeError
    ):
        naive_transpose(
            matrix
        )


def test_invalid_base_case():
    matrix = [
        [1, 2],
        [3, 4],
    ]

    with pytest.raises(
        ValueError
    ):
        cache_oblivious_transpose(
            matrix,
            base_case=0,
        )

    with pytest.raises(
        ValueError
    ):
        cache_oblivious_matrix_multiply(
            matrix,
            matrix,
            base_case=0,
        )


def test_non_integer_base_case():
    matrix = [
        [1, 2],
        [3, 4],
    ]

    with pytest.raises(
        TypeError
    ):
        cache_oblivious_transpose(
            matrix,
            base_case=1.5,
        )


def test_randomized_multiplication_matches_naive():
    rng = random.Random(
        5300
    )

    for _ in range(
        50
    ):
        rows = rng.randint(
            1,
            6,
        )

        shared = rng.randint(
            1,
            6,
        )

        columns = rng.randint(
            1,
            6,
        )

        first = [
            [
                rng.randint(
                    -10,
                    10,
                )
                for _ in range(
                    shared
                )
            ]
            for _ in range(
                rows
            )
        ]

        second = [
            [
                rng.randint(
                    -10,
                    10,
                )
                for _ in range(
                    columns
                )
            ]
            for _ in range(
                shared
            )
        ]

        expected = naive_matrix_multiply(
            first,
            second,
        )

        actual = cache_oblivious_matrix_multiply(
            first,
            second,
            base_case=1,
        )

        assert actual == expected


def test_randomized_transpose_matches_naive():
    rng = random.Random(
        2026
    )

    for _ in range(
        75
    ):
        rows = rng.randint(
            1,
            10,
        )

        columns = rng.randint(
            1,
            10,
        )

        matrix = [
            [
                rng.randint(
                    -50,
                    50,
                )
                for _ in range(
                    columns
                )
            ]
            for _ in range(
                rows
            )
        ]

        assert cache_oblivious_transpose(
            matrix,
            base_case=2,
        ) == naive_transpose(
            matrix
        )