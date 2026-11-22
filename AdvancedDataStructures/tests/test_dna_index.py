"""Tests for the Week 13 DNAIndex application."""

import random

import pytest

from AdvancedDataStructures.advds.applications.dna_index import (
    DNAIndex,
)


def test_build_and_length():
    index = DNAIndex(
        "GATTACA"
    )

    assert len(index) == 7
    assert index.sequence == "GATTACA"


def test_lowercase_is_normalized():
    index = DNAIndex(
        "gattaca"
    )

    assert index.sequence == "GATTACA"


def test_nucleotide_at():
    index = DNAIndex(
        "GATTACA"
    )

    assert index.nucleotide_at(
        0
    ) == "G"

    assert index.nucleotide_at(
        3
    ) == "T"

    assert index.nucleotide_at(
        6
    ) == "A"


def test_full_counts():
    index = DNAIndex(
        "GATTACA"
    )

    assert index.counts() == {
        "A": 3,
        "C": 1,
        "G": 1,
        "T": 2,
    }


def test_partial_counts():
    index = DNAIndex(
        "GATTACA"
    )

    assert index.counts(
        1,
        5,
    ) == {
        "A": 2,
        "C": 1,
        "G": 0,
        "T": 2,
    }


def test_single_nucleotide_count():
    index = DNAIndex(
        "GATTACA"
    )

    assert index.count(
        "A"
    ) == 3

    assert index.count(
        "T"
    ) == 2


def test_case_insensitive_nucleotide():
    index = DNAIndex(
        "GATTACA"
    )

    assert index.count(
        "a"
    ) == 3


def test_positions():
    index = DNAIndex(
        "GATTACAGATTACA"
    )

    assert index.positions(
        "G"
    ) == [
        0,
        7,
    ]

    assert index.positions(
        "C"
    ) == [
        5,
        12,
    ]


def test_positions_in_range():
    index = DNAIndex(
        "GATTACAGATTACA"
    )

    assert index.positions(
        "A",
        4,
        10,
    ) == [
        4,
        6,
        8,
    ]


def test_positions_when_absent():
    index = DNAIndex(
        "AAAAAA"
    )

    assert index.positions(
        "G"
    ) == []


def test_kth_nucleotide():
    index = DNAIndex(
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

    for k, nucleotide in enumerate(
        expected,
        start=1,
    ):
        assert index.kth_nucleotide(
            0,
            6,
            k,
        ) == nucleotide


def test_partial_kth_nucleotide():
    index = DNAIndex(
        "GATTACA"
    )

    section = sorted(
        "ATTAC"
    )

    for k, nucleotide in enumerate(
        section,
        start=1,
    ):
        assert index.kth_nucleotide(
            1,
            5,
            k,
        ) == nucleotide


def test_pattern_frequency():
    index = DNAIndex(
        "GATTACAGATTACA"
    )

    assert index.pattern_frequency(
        "GAT"
    ) == 2

    assert index.pattern_frequency(
        "ATA"
    ) == 0

    assert index.pattern_frequency(
        "TAC"
    ) == 2


def test_overlapping_patterns():
    index = DNAIndex(
        "AAAAA"
    )

    assert index.pattern_frequency(
        "AAA"
    ) == 3


def test_pattern_frequency_in_range():
    index = DNAIndex(
        "GATGATGAT"
    )

    assert index.pattern_frequency(
        "GAT",
        0,
        5,
    ) == 2

    assert index.pattern_frequency(
        "GAT",
        3,
        8,
    ) == 2


def test_pattern_longer_than_range():
    index = DNAIndex(
        "GATTACA"
    )

    assert index.pattern_frequency(
        "GATT",
        1,
        3,
    ) == 0


def test_gc_content():
    index = DNAIndex(
        "GATTACA"
    )

    assert index.gc_content() == pytest.approx(
        2 / 7
    )


def test_partial_gc_content():
    index = DNAIndex(
        "GGCCAAAA"
    )

    assert index.gc_content(
        0,
        3,
    ) == pytest.approx(
        1.0
    )

    assert index.gc_content(
        4,
        7,
    ) == pytest.approx(
        0.0
    )


def test_wavelet_bits():
    index = DNAIndex(
        "GATTACA"
    )

    assert index.wavelet_bits() == 14


def test_empty_sequence_rejected():
    with pytest.raises(
        ValueError
    ):
        DNAIndex(
            ""
        )


def test_non_string_sequence_rejected():
    with pytest.raises(
        TypeError
    ):
        DNAIndex(
            123
        )


def test_invalid_sequence_symbol():
    with pytest.raises(
        ValueError
    ):
        DNAIndex(
            "GATTAN"
        )


def test_invalid_nucleotide():
    index = DNAIndex(
        "GATTACA"
    )

    with pytest.raises(
        ValueError
    ):
        index.count(
            "N"
        )


def test_invalid_index():
    index = DNAIndex(
        "GATTACA"
    )

    with pytest.raises(
        IndexError
    ):
        index.nucleotide_at(
            -1
        )

    with pytest.raises(
        IndexError
    ):
        index.nucleotide_at(
            7
        )


def test_invalid_range():
    index = DNAIndex(
        "GATTACA"
    )

    with pytest.raises(
        ValueError
    ):
        index.count(
            "A",
            5,
            2,
        )


def test_empty_pattern_rejected():
    index = DNAIndex(
        "GATTACA"
    )

    with pytest.raises(
        ValueError
    ):
        index.pattern_frequency(
            ""
        )


def test_invalid_pattern_rejected():
    index = DNAIndex(
        "GATTACA"
    )

    with pytest.raises(
        ValueError
    ):
        index.pattern_frequency(
            "GAN"
        )


def test_non_string_pattern_rejected():
    index = DNAIndex(
        "GATTACA"
    )

    with pytest.raises(
        TypeError
    ):
        index.pattern_frequency(
            123
        )


def test_randomized_counts_match_python():
    rng = random.Random(
        5300
    )

    alphabet = [
        "A",
        "C",
        "G",
        "T",
    ]

    sequence = "".join(
        rng.choice(
            alphabet
        )
        for _ in range(
            600
        )
    )

    index = DNAIndex(
        sequence
    )

    for _ in range(
        300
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

        nucleotide = rng.choice(
            alphabet
        )

        expected = sequence[
            left : right + 1
        ].count(
            nucleotide
        )

        assert index.count(
            nucleotide,
            left,
            right,
        ) == expected


def test_randomized_positions_match_python():
    rng = random.Random(
        2026
    )

    alphabet = [
        "A",
        "C",
        "G",
        "T",
    ]

    sequence = "".join(
        rng.choice(
            alphabet
        )
        for _ in range(
            400
        )
    )

    index = DNAIndex(
        sequence
    )

    for nucleotide in alphabet:
        expected = [
            position
            for position, symbol in enumerate(
                sequence
            )
            if symbol == nucleotide
        ]

        assert index.positions(
            nucleotide
        ) == expected


def test_randomized_quantiles_match_python():
    rng = random.Random(
        1337
    )

    alphabet = [
        "A",
        "C",
        "G",
        "T",
    ]

    sequence = "".join(
        rng.choice(
            alphabet
        )
        for _ in range(
            400
        )
    )

    index = DNAIndex(
        sequence
    )

    for _ in range(
        200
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

        assert index.kth_nucleotide(
            left,
            right,
            k,
        ) == section[
            k - 1
        ]


def test_randomized_pattern_frequency_matches_python():
    rng = random.Random(
        8675309
    )

    alphabet = [
        "A",
        "C",
        "G",
        "T",
    ]

    sequence = "".join(
        rng.choice(
            alphabet
        )
        for _ in range(
            300
        )
    )

    index = DNAIndex(
        sequence
    )

    for _ in range(
        150
    ):
        pattern_length = rng.randint(
            1,
            5,
        )

        pattern = "".join(
            rng.choice(
                alphabet
            )
            for _ in range(
                pattern_length
            )
        )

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

        expected = 0

        last_start = (
            right
            - len(
                pattern
            )
            + 1
        )

        if last_start >= left:
            for start in range(
                left,
                last_start + 1,
            ):
                if sequence[
                    start : start + len(
                        pattern
                    )
                ] == pattern:
                    expected += 1

        assert index.pattern_frequency(
            pattern,
            left,
            right,
        ) == expected