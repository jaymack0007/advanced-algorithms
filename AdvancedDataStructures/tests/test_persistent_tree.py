"""Tests for the Week 13 PersistentSegmentTree."""

import random

import pytest

from AdvancedDataStructures.advds.trees.persistent_tree import (
    PersistentNode,
    PersistentSegmentTree,
)


def test_build_and_initial_version():
    tree = PersistentSegmentTree(
        [4, 2, 7, 1, 9]
    )

    assert len(tree) == 5
    assert tree.version_count == 1
    assert tree.latest_version == 0


def test_initial_queries():
    tree = PersistentSegmentTree(
        [4, 2, 7, 1, 9]
    )

    assert tree.range_sum(
        0,
        4,
        version=0,
    ) == 23

    assert tree.range_min(
        0,
        4,
        version=0,
    ) == 1

    assert tree.range_max(
        0,
        4,
        version=0,
    ) == 9


def test_update_creates_new_version():
    tree = PersistentSegmentTree(
        [1, 2, 3, 4]
    )

    version = tree.update(
        2,
        10,
    )

    assert version == 1
    assert tree.version_count == 2
    assert tree.latest_version == 1


def test_old_version_remains_unchanged():
    tree = PersistentSegmentTree(
        [1, 2, 3, 4]
    )

    version = tree.update(
        2,
        10,
    )

    assert tree.to_list(
        version=0
    ) == [
        1,
        2,
        3,
        4,
    ]

    assert tree.to_list(
        version=version
    ) == [
        1,
        2,
        10,
        4,
    ]


def test_multiple_versions():
    tree = PersistentSegmentTree(
        [2, 4, 6, 8]
    )

    version1 = tree.update(
        0,
        10,
    )

    version2 = tree.update(
        3,
        20,
    )

    assert tree.to_list(
        version=0
    ) == [
        2,
        4,
        6,
        8,
    ]

    assert tree.to_list(
        version=version1
    ) == [
        10,
        4,
        6,
        8,
    ]

    assert tree.to_list(
        version=version2
    ) == [
        10,
        4,
        6,
        20,
    ]


def test_branch_from_old_version():
    tree = PersistentSegmentTree(
        [1, 2, 3]
    )

    version1 = tree.update(
        0,
        9,
    )

    version2 = tree.update(
        2,
        8,
    )

    branch_version = tree.update(
        1,
        7,
        base_version=0,
    )

    assert tree.to_list(
        version=version1
    ) == [
        9,
        2,
        3,
    ]

    assert tree.to_list(
        version=version2
    ) == [
        9,
        2,
        8,
    ]

    assert tree.to_list(
        version=branch_version
    ) == [
        1,
        7,
        3,
    ]


def test_partial_range_queries_by_version():
    tree = PersistentSegmentTree(
        [5, 1, 9, 3, 7]
    )

    version1 = tree.update(
        2,
        20,
    )

    assert tree.query(
        1,
        3,
        version=0,
    ) == (
        13,
        1,
        9,
    )

    assert tree.query(
        1,
        3,
        version=version1,
    ) == (
        24,
        1,
        20,
    )


def test_get_by_version():
    tree = PersistentSegmentTree(
        [8, 6, 4, 2]
    )

    version = tree.update(
        1,
        100,
    )

    assert tree.get(
        1,
        version=0,
    ) == 6

    assert tree.get(
        1,
        version=version,
    ) == 100


def test_structural_sharing_on_left_update():
    tree = PersistentSegmentTree(
        [1, 2, 3, 4]
    )

    root0 = tree.root(
        0
    )

    version1 = tree.update(
        0,
        10,
    )

    root1 = tree.root(
        version1
    )

    assert root0 is not root1

    assert root0.right is root1.right

    assert root0.left is not root1.left


def test_structural_sharing_on_right_update():
    tree = PersistentSegmentTree(
        [1, 2, 3, 4]
    )

    root0 = tree.root(
        0
    )

    version1 = tree.update(
        3,
        10,
    )

    root1 = tree.root(
        version1
    )

    assert root0 is not root1

    assert root0.left is root1.left

    assert root0.right is not root1.right


def test_nodes_are_immutable():
    tree = PersistentSegmentTree(
        [1, 2, 3]
    )

    root = tree.root(
        0
    )

    with pytest.raises(
        AttributeError
    ):
        root.total = 999


def test_root_type():
    tree = PersistentSegmentTree(
        [1, 2, 3]
    )

    assert isinstance(
        tree.root(0),
        PersistentNode,
    )


def test_negative_values():
    tree = PersistentSegmentTree(
        [-5, -2, -8, -1]
    )

    assert tree.range_sum(
        0,
        3,
    ) == -16

    assert tree.range_min(
        0,
        3,
    ) == -8

    assert tree.range_max(
        0,
        3,
    ) == -1


def test_float_values():
    tree = PersistentSegmentTree(
        [
            1.5,
            2.5,
            3.5,
        ]
    )

    version = tree.update(
        1,
        4.5,
    )

    assert tree.range_sum(
        0,
        2,
        version=version,
    ) == pytest.approx(
        9.5
    )


def test_empty_input_rejected():
    with pytest.raises(
        ValueError
    ):
        PersistentSegmentTree(
            []
        )


def test_non_numeric_input_rejected():
    with pytest.raises(
        TypeError
    ):
        PersistentSegmentTree(
            [
                1,
                "bad",
                3,
            ]
        )


def test_invalid_index():
    tree = PersistentSegmentTree(
        [1, 2, 3]
    )

    with pytest.raises(
        IndexError
    ):
        tree.update(
            -1,
            5,
        )

    with pytest.raises(
        IndexError
    ):
        tree.update(
            3,
            5,
        )


def test_invalid_version():
    tree = PersistentSegmentTree(
        [1, 2, 3]
    )

    with pytest.raises(
        IndexError
    ):
        tree.query(
            0,
            2,
            version=1,
        )

    with pytest.raises(
        IndexError
    ):
        tree.root(
            -1
        )


def test_invalid_range():
    tree = PersistentSegmentTree(
        [1, 2, 3]
    )

    with pytest.raises(
        ValueError
    ):
        tree.range_sum(
            2,
            1,
        )


def test_non_numeric_update_rejected():
    tree = PersistentSegmentTree(
        [1, 2, 3]
    )

    with pytest.raises(
        TypeError
    ):
        tree.update(
            1,
            "bad",
        )


def test_randomized_versions_match_plain_lists():
    rng = random.Random(
        5300
    )

    initial = [
        rng.randint(
            -50,
            50,
        )
        for _ in range(
            32
        )
    ]

    tree = PersistentSegmentTree(
        initial
    )

    versions = [
        list(
            initial
        )
    ]

    for _ in range(
        100
    ):
        base_version = rng.randrange(
            len(
                versions
            )
        )

        index = rng.randrange(
            len(
                initial
            )
        )

        value = rng.randint(
            -100,
            100,
        )

        new_version = tree.update(
            index,
            value,
            base_version=base_version,
        )

        expected = list(
            versions[
                base_version
            ]
        )

        expected[
            index
        ] = value

        versions.append(
            expected
        )

        assert new_version == (
            len(
                versions
            )
            - 1
        )

        assert tree.to_list(
            version=new_version
        ) == expected

    for version, expected in enumerate(
        versions
    ):
        left = rng.randrange(
            len(
                expected
            )
        )

        right = rng.randrange(
            left,
            len(
                expected
            ),
        )

        section = expected[
            left : right + 1
        ]

        assert tree.query(
            left,
            right,
            version=version,
        ) == (
            sum(
                section
            ),
            min(
                section
            ),
            max(
                section
            ),
        )