"""Fenwick Tree (Binary Indexed Tree) implementation."""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Real


class FenwickTree:
    """Fenwick Tree supporting point updates and prefix/range sums."""

    def __init__(
        self,
        values: Iterable[Real],
    ) -> None:
        data = list(values)

        if not data:
            raise ValueError(
                "FenwickTree requires at least one value."
            )

        if not all(
            isinstance(value, Real)
            for value in data
        ):
            raise TypeError(
                "FenwickTree values must be numeric."
            )

        self._size = len(data)

        self._tree = [
            0
        ] * (
            self._size + 1
        )

        self._values = list(
            data
        )

        for index, value in enumerate(
            data
        ):
            self._add_internal(
                index,
                value,
            )

    def __len__(
        self,
    ) -> int:
        """Return the number of stored values."""
        return self._size

    def _validate_index(
        self,
        index: int,
    ) -> None:
        """Validate a zero-based public index."""
        if not isinstance(
            index,
            int,
        ):
            raise TypeError(
                "Index must be an integer."
            )

        if index < 0 or index >= self._size:
            raise IndexError(
                "Index is outside the Fenwick Tree."
            )

    def _validate_range(
        self,
        left: int,
        right: int,
    ) -> None:
        """Validate an inclusive range."""
        self._validate_index(
            left
        )

        self._validate_index(
            right
        )

        if left > right:
            raise ValueError(
                "Left index cannot exceed right index."
            )

    def _add_internal(
        self,
        index: int,
        delta: Real,
    ) -> None:
        """Add delta using the internal 1-based representation."""
        tree_index = (
            index + 1
        )

        while tree_index <= self._size:
            self._tree[
                tree_index
            ] += delta

            tree_index += (
                tree_index
                & -tree_index
            )

    def add(
        self,
        index: int,
        delta: Real,
    ) -> None:
        """Add delta to one position."""
        self._validate_index(
            index
        )

        if not isinstance(
            delta,
            Real,
        ):
            raise TypeError(
                "Update value must be numeric."
            )

        self._values[
            index
        ] += delta

        self._add_internal(
            index,
            delta,
        )

    def update(
        self,
        index: int,
        value: Real,
    ) -> None:
        """Set one position to a new value."""
        self._validate_index(
            index
        )

        if not isinstance(
            value,
            Real,
        ):
            raise TypeError(
                "Update value must be numeric."
            )

        delta = (
            value
            - self._values[
                index
            ]
        )

        self._values[
            index
        ] = value

        self._add_internal(
            index,
            delta,
        )

    def prefix_sum(
        self,
        index: int,
    ) -> Real:
        """Return the sum from index 0 through index, inclusive."""
        self._validate_index(
            index
        )

        result = 0

        tree_index = (
            index + 1
        )

        while tree_index > 0:
            result += self._tree[
                tree_index
            ]

            tree_index -= (
                tree_index
                & -tree_index
            )

        return result

    def range_sum(
        self,
        left: int,
        right: int,
    ) -> Real:
        """Return the sum over inclusive range [left, right]."""
        self._validate_range(
            left,
            right,
        )

        if left == 0:
            return self.prefix_sum(
                right
            )

        return (
            self.prefix_sum(
                right
            )
            - self.prefix_sum(
                left - 1
            )
        )

    def get(
        self,
        index: int,
    ) -> Real:
        """Return the current value at one index."""
        self._validate_index(
            index
        )

        return self._values[
            index
        ]

    def to_list(
        self,
    ) -> list[Real]:
        """Return the current values."""
        return list(
            self._values
        )