"""Tests for the Week 13 WaveletTree implementation."""

import random

import pytest

from AdvancedDataStructures.advds.succinct.wavelet_tree import (
    WaveletTree,
)


def test_build_and_alphabet():
    tree = WaveletTree(
        "GATTACA"
    )

    assert len(tree) == 7

    assert tree.alphabet == (
        "A",
        "C",
        "G",
        "T",
    )


def test_reconstruct_sequence():
    tree = WaveletTree(
        "GATTACA"
    )

    assert tree.to_list() == list(
        "GATTACA"
    )


def test_access():
    tree = WaveletTree(
        "GATTACA"
    )

    assert tree.access(
        0
    ) == "G"

    assert tree.access(
        3
    ) == "T"

    assert tree.access(
        6
    ) == "A"


def test_counts():
    tree = WaveletTree(
        "GATTACA"
    )

    assert tree.counts() == {
        "A": 3,
        "C": 1,
        "G": 1,
        "T": 2,
    }


def test_frequency():
    tree = WaveletTree(
        "GATTACA"
    )

    assert tree.frequency(
        "A"
    ) == 3

    assert tree.frequency(
        "T"
    ) == 2


def test_rank():
    tree = WaveletTree(
        "GATTACA"
    )

    assert tree.rank(
        "A",
        0,
    ) == 0

    assert tree.rank(
        "A",
        1,
    ) == 1

    assert tree.rank(
        "A",
        5,
    ) == 2

    assert tree.rank(
        "A",
        6,
    ) == 3


def test_range_count():
    tree = WaveletTree(
        "GATTACA"
    )

    assert tree.range_count(
        "A",
        1,
        5,
    ) == 2

    assert tree.range_count(
        "T",
        0,
        6,
    ) == 2

    assert tree.range_count(
        "C",
        0,
        4,
    ) == 0


def test_full_range_quantiles():
    tree = WaveletTree(
        "GATTACA"
    )

    expected = [
        "A",
        "A",
        "A",
        "C",
        "G",
        "T",
        "T",
    ]

    for k, symbol in enumerate(
        expected,
        start=1,
    ):
        assert tree.range_quantile(
            0,
            6,
            k,
        ) == symbol


def test_partial_range_quantile():
    tree = WaveletTree(
        "GATTACA"
    )

    section = sorted(
        list(
            "ATTAC"
        )
    )

    for k, symbol in enumerate(
        section,
        start=1,
    ):
        assert tree.range_quantile(
            1,
            5,
            k,
        ) == symbol


def test_range_frequencies():
    tree = WaveletTree(
        "GATTACA"
    )

    assert tree.range_frequencies(
        1,
        5,
    ) == {
        "A": 2,
        "C": 1,
        "T": 2,
    }


def test_integer_sequence():
    tree = WaveletTree(
        [
            5,
            2,
            8,
            2,
            1,
            5,
        ]
    )

    assert tree.alphabet == (
        1,
        2,
        5,
        8,
    )

    assert tree.range_quantile(
        0,
        5,
        1,
    ) == 1

    assert tree.range_quantile(
        0,
        5,
        6,
    ) == 8


def test_single_symbol_sequence():
    tree = WaveletTree(
        "AAAAAA"
    )

    assert tree.counts() == {
        "A": 6
    }

    assert tree.rank(
        "A",
        5,
    ) == 6

    assert tree.range_count(
        "A",
        2,
        4,
    ) == 3

    assert tree.range_quantile(
        1,
        5,
        4,
    ) == "A"


def test_bit_count():
    tree = WaveletTree(
        "GATTACA"
    )

    assert tree.bit_count() == 14


def test_direct_symbol_counts():
    tree = WaveletTree(
        "GATTACA"
    )

    assert tree.symbol_counts_direct() == tree.counts()


def test_empty_input_rejected():
    with pytest.raises(
        ValueError
    ):
        WaveletTree(
            ""
        )


def test_unsortable_symbols_rejected():
    with pytest.raises(
        TypeError
    ):
        WaveletTree(
            [
                1,
                "A",
            ]
        )


def test_invalid_index():
    tree = WaveletTree(
        "ACTG"
    )

    with pytest.raises(
        IndexError
    ):
        tree.access(
            -1
        )

    with pytest.raises(
        IndexError
    ):
        tree.access(
            4
        )


def test_invalid_range():
    tree = WaveletTree(
        "ACTG"
    )

    with pytest.raises(
        ValueError
    ):
        tree.range_count(
            "A",
            3,
            1,
        )


def test_unknown_symbol():
    tree = WaveletTree(
        "ACTG"
    )

    with pytest.raises(
        ValueError
    ):
        tree.frequency(
            "X"
        )


def test_invalid_quantile():
    tree = WaveletTree(
        "ACTG"
    )

    with pytest.raises(
        IndexError
    ):
        tree.range_quantile(
            0,
            3,
            0,
        )

    with pytest.raises(
        IndexError
    ):
        tree.range_quantile(
            0,
            3,
            5,
        )


def test_randomized_access_and_rank():
    rng = random.Random(
        5300
    )

    alphabet = [
        "A",
        "C",
        "G",
        "T",
    ]

    sequence = [
        rng.choice(
            alphabet
        )
        for _ in range(
            500
        )
    ]

    tree = WaveletTree(
        sequence
    )

    assert tree.to_list() == sequence

    for _ in range(
        300
    ):
        index = rng.randrange(
            len(
                sequence
            )
        )

        symbol = rng.choice(
            alphabet
        )

        assert tree.access(
            index
        ) == sequence[
            index
        ]

        assert tree.rank(
            symbol,
            index,
        ) == sequence[
            : index + 1
        ].count(
            symbol
        )


def test_randomized_range_count():
    rng = random.Random(
        2026
    )

    alphabet = [
        "A",
        "C",
        "G",
        "T",
    ]

    sequence = [
        rng.choice(
            alphabet
        )
        for _ in range(
            600
        )
    ]

    tree = WaveletTree(
        sequence
    )

    for _ in range(
        400
    ):
        left = rng.randrange(
            len(
                sequence
            )
        )

        right = rng.randrange(
            left,
            len(
                sequence
            ),
        )

        symbol = rng.choice(
            alphabet
        )

        expected = sequence[
            left : right + 1
        ].count(
            symbol
        )

        assert tree.range_count(
            symbol,
            left,
            right,
        ) == expected


def test_randomized_range_quantiles():
    rng = random.Random(
        1337
    )

    alphabet = [
        "A",
        "C",
        "G",
        "T",
    ]

    sequence = [
        rng.choice(
            alphabet
        )
        for _ in range(
            400
        )
    ]

    tree = WaveletTree(
        sequence
    )

    for _ in range(
        250
    ):
        left = rng.randrange(
            len(
                sequence
            )
        )

        right = rng.randrange(
            left,
            len(
                sequence
            ),
        )

        section = sorted(
            sequence[
                left : right + 1
            ]
        )

        k = rng.randint(
            1,
            len(
                section
            ),
        )

        assert tree.range_quantile(
            left,
            right,
            k,
        ) == section[
            k - 1
        ]