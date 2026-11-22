"""Tests for the Week 13 BitVector implementation."""

import pytest

from AdvancedDataStructures.advds.succinct.bit_vector import (
    BitVector,
)


def test_string_construction():
    bits = BitVector(
        "101100101"
    )

    assert len(bits) == 9
    assert bits.to01() == "101100101"


def test_list_construction():
    bits = BitVector(
        [1, 0, 1, 1]
    )

    assert bits.to_list() == [
        1,
        0,
        1,
        1,
    ]


def test_index_access():
    bits = BitVector(
        "10101"
    )

    assert bits[0] == 1
    assert bits[1] == 0
    assert bits[4] == 1


def test_iteration():
    bits = BitVector(
        "11001"
    )

    assert list(bits) == [
        1,
        1,
        0,
        0,
        1,
    ]


def test_bit_alias():
    bits = BitVector(
        "010"
    )

    assert bits.bit(1) == 1


def test_count_ones_and_zeros():
    bits = BitVector(
        "101100101"
    )

    assert bits.count_ones() == 5
    assert bits.count_zeros() == 4


def test_byte_count():
    assert BitVector(
        "1"
    ).byte_count == 1

    assert BitVector(
        "10101010"
    ).byte_count == 1

    assert BitVector(
        "101010101"
    ).byte_count == 2


def test_storage_bits():
    bits = BitVector(
        "101010101"
    )

    assert bits.storage_bits == 16


def test_packed_bytes():
    bits = BitVector(
        "101100101"
    )

    assert list(
        bits.packed_bytes()
    ) == [
        178,
        128,
    ]


def test_byte_at():
    bits = BitVector(
        "111100001"
    )

    assert bits.byte_at(
        0
    ) == 240

    assert bits.byte_at(
        1
    ) == 128


def test_empty_vector():
    bits = BitVector(
        ""
    )

    assert len(bits) == 0
    assert bits.to_list() == []
    assert bits.count_ones() == 0
    assert bits.byte_count == 0


def test_invalid_string_rejected():
    with pytest.raises(
        ValueError
    ):
        BitVector(
            "10201"
        )


def test_invalid_values_rejected():
    with pytest.raises(
        ValueError
    ):
        BitVector(
            [1, 0, 2, 1]
        )


def test_invalid_index():
    bits = BitVector(
        "101"
    )

    with pytest.raises(
        IndexError
    ):
        _ = bits[-1]

    with pytest.raises(
        IndexError
    ):
        _ = bits[3]


def test_non_integer_index():
    bits = BitVector(
        "101"
    )

    with pytest.raises(
        TypeError
    ):
        _ = bits[1.5]


def test_repr():
    bits = BitVector(
        "101"
    )

    assert repr(bits) == "BitVector('101')"