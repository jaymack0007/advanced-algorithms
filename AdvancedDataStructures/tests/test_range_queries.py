"""Tests for the Week 13 RangeQueryEngine application."""

import random

import pytest

from AdvancedDataStructures.advds.applications.range_queries import (
    RangeQueryEngine,
)


def test_build_and_length():
    engine = RangeQueryEngine(
        [4, 2, 7, 1, 9]
    )

    assert len(engine) == 5
    assert engine.version_count == 1
    assert engine.latest_version == 0


def test_initial_sum_queries_agree():
    engine = RangeQueryEngine(
        [4, 2, 7, 1, 9]
    )

    assert engine.range_sum(
        1,
        3,
        method="fenwick",
    ) == 10

    assert engine.range_sum(
        1,
        3,
        method="segment",
    ) == 10


def test_initial_min_and_max():
    engine = RangeQueryEngine(
        [4, 2, 7, 1, 9]
    )

    assert engine.range_min(
        1,
        4,
    ) == 1

    assert engine.range_max(
        1,
        4,
    ) == 9


def test_combined_query():
    engine = RangeQueryEngine(
        [4, 2, 7, 1, 9]
    )

    assert engine.query(
        1,
        3,
    ) == (
        10,
        1,
        7,
    )


def test_update_changes_all_structures():
    engine = RangeQueryEngine(
        [1, 2, 3, 4]
    )

    version = engine.update(
        2,
        10,
    )

    assert version == 1

    assert engine.to_list() == [
        1,
        2,
        10,
        4,
    ]

    assert engine.range_sum(
        0,
        3,
        method="fenwick",
    ) == 17

    assert engine.range_sum(
        0,
        3,
        method="segment",
    ) == 17

    assert engine.verify_consistency()


def test_add_changes_all_structures():
    engine = RangeQueryEngine(
        [1, 2, 3, 4]
    )

    engine.add(
        1,
        5,
    )

    assert engine.to_list() == [
        1,
        7,
        3,
        4,
    ]

    assert engine.get(
        1
    ) == 7

    assert engine.verify_consistency()


def test_multiple_updates_create_versions():
    engine = RangeQueryEngine(
        [2, 4, 6]
    )

    version1 = engine.update(
        0,
        10,
    )

    version2 = engine.update(
        2,
        20,
    )

    assert version1 == 1
    assert version2 == 2
    assert engine.version_count == 3
    assert engine.latest_version == 2


def test_historical_lists():
    engine = RangeQueryEngine(
        [2, 4, 6]
    )

    version1 = engine.update(
        0,
        10,
    )

    version2 = engine.update(
        2,
        20,
    )

    assert engine.historical_list(
        0
    ) == [
        2,
        4,
        6,
    ]

    assert engine.historical_list(
        version1
    ) == [
        10,
        4,
        6,
    ]

    assert engine.historical_list(
        version2
    ) == [
        10,
        4,
        20,
    ]


def test_historical_query():
    engine = RangeQueryEngine(
        [5, 1, 9, 3]
    )

    version = engine.update(
        2,
        20,
    )

    assert engine.historical_query(
        0,
        1,
        3,
    ) == (
        13,
        1,
        9,
    )

    assert engine.historical_query(
        version,
        1,
        3,
    ) == (
        24,
        1,
        20,
    )


def test_historical_helpers():
    engine = RangeQueryEngine(
        [5, 1, 9, 3]
    )

    engine.update(
        2,
        20,
    )

    assert engine.historical_sum(
        0,
        0,
        3,
    ) == 18

    assert engine.historical_min(
        0,
        0,
        3,
    ) == 1

    assert engine.historical_max(
        0,
        0,
        3,
    ) == 9


def test_historical_get():
    engine = RangeQueryEngine(
        [8, 6, 4]
    )

    version = engine.update(
        1,
        100,
    )

    assert engine.historical_get(
        0,
        1,
    ) == 6

    assert engine.historical_get(
        version,
        1,
    ) == 100


def test_negative_values():
    engine = RangeQueryEngine(
        [-5, -2, -8, -1]
    )

    assert engine.range_sum(
        0,
        3,
    ) == -16

    assert engine.range_min(
        0,
        3,
    ) == -8

    assert engine.range_max(
        0,
        3,
    ) == -1


def test_float_values():
    engine = RangeQueryEngine(
        [
            1.5,
            2.5,
            3.5,
        ]
    )

    engine.update(
        1,
        4.5,
    )

    assert engine.range_sum(
        0,
        2,
    ) == pytest.approx(
        9.5
    )

    assert engine.verify_consistency()


def test_empty_input_rejected():
    with pytest.raises(
        ValueError
    ):
        RangeQueryEngine(
            []
        )


def test_non_numeric_input_rejected():
    with pytest.raises(
        TypeError
    ):
        RangeQueryEngine(
            [
                1,
                "bad",
                3,
            ]
        )


def test_invalid_method():
    engine = RangeQueryEngine(
        [1, 2, 3]
    )

    with pytest.raises(
        ValueError
    ):
        engine.range_sum(
            0,
            2,
            method="bad",
        )


def test_non_string_method():
    engine = RangeQueryEngine(
        [1, 2, 3]
    )

    with pytest.raises(
        TypeError
    ):
        engine.range_sum(
            0,
            2,
            method=123,
        )


def test_invalid_update_index():
    engine = RangeQueryEngine(
        [1, 2, 3]
    )

    with pytest.raises(
        IndexError
    ):
        engine.update(
            3,
            5,
        )


def test_non_numeric_update():
    engine = RangeQueryEngine(
        [1, 2, 3]
    )

    with pytest.raises(
        TypeError
    ):
        engine.update(
            1,
            "bad",
        )


def test_randomized_updates_and_queries():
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

    engine = RangeQueryEngine(
        values
    )

    versions = [
        list(
            values
        )
    ]

    for _ in range(
        200
    ):
        index = rng.randrange(
            len(
                values
            )
        )

        new_value = rng.randint(
            -150,
            150,
        )

        engine.update(
            index,
            new_value,
        )

        values[
            index
        ] = new_value

        versions.append(
            list(
                values
            )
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

        expected_section = values[
            left : right + 1
        ]

        assert engine.range_sum(
            left,
            right,
            method="fenwick",
        ) == sum(
            expected_section
        )

        assert engine.range_sum(
            left,
            right,
            method="segment",
        ) == sum(
            expected_section
        )

        assert engine.range_min(
            left,
            right,
        ) == min(
            expected_section
        )

        assert engine.range_max(
            left,
            right,
        ) == max(
            expected_section
        )

        assert engine.verify_consistency()

    for _ in range(
        100
    ):
        version = rng.randrange(
            len(
                versions
            )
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

        expected = versions[
            version
        ][
            left : right + 1
        ]

        assert engine.historical_query(
            version,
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