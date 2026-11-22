"""Tests for the Week 13 RankSelect implementation."""

import random

import pytest

from AdvancedDataStructures.advds.succinct.bit_vector import (
    BitVector,
)
from AdvancedDataStructures.advds.succinct.rank_select import (
    POPCOUNT_TABLE,
    RankSelect,
)


def test_popcount_lookup_table():
    assert len(
        POPCOUNT_TABLE
    ) == 256

    assert POPCOUNT_TABLE[
        0
    ] == 0

    assert POPCOUNT_TABLE[
        255
    ] == 8

    assert POPCOUNT_TABLE[
        0b10101010
    ] == 4


def test_construct_from_string():
    structure = RankSelect(
        "101100101"
    )

    assert len(
        structure
    ) == 9

    assert structure.total_ones == 5
    assert structure.total_zeros == 4


def test_construct_from_bit_vector():
    bits = BitVector(
        "10101"
    )

    structure = RankSelect(
        bits
    )

    assert structure.bit_vector is bits


def test_rank1():
    structure = RankSelect(
        "101100101"
    )

    assert structure.rank1(
        0
    ) == 1

    assert structure.rank1(
        4
    ) == 3

    assert structure.rank1(
        8
    ) == 5


def test_rank0():
    structure = RankSelect(
        "101100101"
    )

    assert structure.rank0(
        0
    ) == 0

    assert structure.rank0(
        4
    ) == 2

    assert structure.rank0(
        8
    ) == 4


def test_select1():
    structure = RankSelect(
        "101100101"
    )

    assert structure.select1(
        1
    ) == 0

    assert structure.select1(
        2
    ) == 2

    assert structure.select1(
        5
    ) == 8


def test_select0():
    structure = RankSelect(
        "101100101"
    )

    assert structure.select0(
        1
    ) == 1

    assert structure.select0(
        4
    ) == 7


def test_generic_rank():
    structure = RankSelect(
        "101100101"
    )

    assert structure.rank(
        1,
        8,
    ) == 5

    assert structure.rank(
        0,
        8,
    ) == 4


def test_generic_select():
    structure = RankSelect(
        "101100101"
    )

    assert structure.select(
        1,
        3,
    ) == 3

    assert structure.select(
        0,
        2,
    ) == 4


def test_custom_block_sizes():
    structure = RankSelect(
        "10110010" * 20,
        superblock_size=32,
        block_size=8,
    )

    assert structure.superblock_size == 32
    assert structure.block_size == 8

    assert structure.rank1(
        159
    ) == 80


def test_all_ones():
    structure = RankSelect(
        "1" * 100
    )

    assert structure.rank1(
        99
    ) == 100

    assert structure.rank0(
        99
    ) == 0

    assert structure.select1(
        100
    ) == 99


def test_all_zeros():
    structure = RankSelect(
        "0" * 100
    )

    assert structure.rank1(
        99
    ) == 0

    assert structure.rank0(
        99
    ) == 100

    assert structure.select0(
        100
    ) == 99


def test_empty_input_rejected():
    with pytest.raises(
        ValueError
    ):
        RankSelect(
            ""
        )


def test_invalid_block_sizes():
    with pytest.raises(
        ValueError
    ):
        RankSelect(
            "101",
            superblock_size=64,
            block_size=0,
        )

    with pytest.raises(
        ValueError
    ):
        RankSelect(
            "101",
            superblock_size=100,
            block_size=64,
        )

    with pytest.raises(
        ValueError
    ):
        RankSelect(
            "101",
            superblock_size=64,
            block_size=10,
        )


def test_invalid_rank_index():
    structure = RankSelect(
        "101"
    )

    with pytest.raises(
        IndexError
    ):
        structure.rank1(
            -1
        )

    with pytest.raises(
        IndexError
    ):
        structure.rank1(
            3
        )


def test_invalid_select_occurrence():
    structure = RankSelect(
        "101"
    )

    with pytest.raises(
        IndexError
    ):
        structure.select1(
            0
        )

    with pytest.raises(
        IndexError
    ):
        structure.select1(
            3
        )


def test_invalid_generic_bit():
    structure = RankSelect(
        "101"
    )

    with pytest.raises(
        ValueError
    ):
        structure.rank(
            2,
            1,
        )

    with pytest.raises(
        ValueError
    ):
        structure.select(
            2,
            1,
        )


def test_randomized_rank_matches_python():
    rng = random.Random(
        5300
    )

    bits = [
        rng.randint(
            0,
            1,
        )
        for _ in range(
            2000
        )
    ]

    structure = RankSelect(
        bits
    )

    for _ in range(
        500
    ):
        index = rng.randrange(
            len(
                bits
            )
        )

        prefix = bits[
            : index + 1
        ]

        assert structure.rank1(
            index
        ) == sum(
            prefix
        )

        assert structure.rank0(
            index
        ) == (
            len(
                prefix
            )
            - sum(
                prefix
            )
        )


def test_randomized_select_matches_positions():
    rng = random.Random(
        2026
    )

    bits = [
        rng.randint(
            0,
            1,
        )
        for _ in range(
            1500
        )
    ]

    structure = RankSelect(
        bits
    )

    one_positions = [
        index
        for index, bit in enumerate(
            bits
        )
        if bit == 1
    ]

    zero_positions = [
        index
        for index, bit in enumerate(
            bits
        )
        if bit == 0
    ]

    for occurrence, position in enumerate(
        one_positions,
        start=1,
    ):
        assert structure.select1(
            occurrence
        ) == position

    for occurrence, position in enumerate(
        zero_positions,
        start=1,
    ):
        assert structure.select0(
            occurrence
        ) == position