"""Range-query engine combining multiple advanced tree structures."""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Real

from ..trees.fenwick_tree import FenwickTree
from ..trees.persistent_tree import PersistentSegmentTree
from ..trees.segment_tree import SegmentTree


class RangeQueryEngine:
    """
    Combine Segment, Fenwick, and Persistent Segment Trees.

    Current-state sums can be answered by either SegmentTree or FenwickTree.
    Minimum and maximum queries use SegmentTree.
    Historical queries use PersistentSegmentTree versions.
    """

    def __init__(
        self,
        values: Iterable[Real],
    ) -> None:
        data = list(values)

        if not data:
            raise ValueError(
                "RangeQueryEngine requires at least one value."
            )

        if not all(
            isinstance(value, Real)
            for value in data
        ):
            raise TypeError(
                "RangeQueryEngine values must be numeric."
            )

        self._values = list(
            data
        )

        self._segment = SegmentTree(
            data
        )

        self._fenwick = FenwickTree(
            data
        )

        self._persistent = PersistentSegmentTree(
            data
        )

    def __len__(
        self,
    ) -> int:
        """Return the number of stored values."""
        return len(
            self._values
        )

    @property
    def version_count(
        self,
    ) -> int:
        """Return the number of historical versions."""
        return self._persistent.version_count

    @property
    def latest_version(
        self,
    ) -> int:
        """Return the most recent persistent version number."""
        return self._persistent.latest_version

    def _validate_index(
        self,
        index: int,
    ) -> None:
        """Validate one zero-based index."""
        if not isinstance(
            index,
            int,
        ):
            raise TypeError(
                "Index must be an integer."
            )

        if index < 0 or index >= len(
            self._values
        ):
            raise IndexError(
                "Index is outside the range-query engine."
            )

    def _validate_method(
        self,
        method: str,
    ) -> str:
        """Validate the selected range-sum implementation."""
        if not isinstance(
            method,
            str,
        ):
            raise TypeError(
                "Query method must be a string."
            )

        method = method.lower()

        if method not in {
            "segment",
            "fenwick",
        }:
            raise ValueError(
                "Method must be 'segment' or 'fenwick'."
            )

        return method

    def update(
        self,
        index: int,
        value: Real,
    ) -> int:
        """
        Set one position to a new value.

        Returns the newly created persistent version number.
        """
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

        old_value = self._values[
            index
        ]

        delta = (
            value
            - old_value
        )

        self._values[
            index
        ] = value

        self._segment.range_add(
            index,
            index,
            delta,
        )

        self._fenwick.update(
            index,
            value,
        )

        return self._persistent.update(
            index,
            value,
        )

    def add(
        self,
        index: int,
        delta: Real,
    ) -> int:
        """
        Add delta to one position.

        Returns the newly created persistent version number.
        """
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

        return self.update(
            index,
            self._values[
                index
            ] + delta,
        )

    def range_sum(
        self,
        left: int,
        right: int,
        *,
        method: str = "fenwick",
    ) -> Real:
        """Return the current range sum."""
        method = self._validate_method(
            method
        )

        if method == "segment":
            return self._segment.range_sum(
                left,
                right,
            )

        return self._fenwick.range_sum(
            left,
            right,
        )

    def range_min(
        self,
        left: int,
        right: int,
    ) -> Real:
        """Return the current range minimum."""
        return self._segment.range_min(
            left,
            right,
        )

    def range_max(
        self,
        left: int,
        right: int,
    ) -> Real:
        """Return the current range maximum."""
        return self._segment.range_max(
            left,
            right,
        )

    def query(
        self,
        left: int,
        right: int,
    ) -> tuple[Real, Real, Real]:
        """Return current (sum, minimum, maximum)."""
        return self._segment.query(
            left,
            right,
        )

    def historical_query(
        self,
        version: int,
        left: int,
        right: int,
    ) -> tuple[Real, Real, Real]:
        """Return (sum, minimum, maximum) from an older version."""
        return self._persistent.query(
            left,
            right,
            version=version,
        )

    def historical_sum(
        self,
        version: int,
        left: int,
        right: int,
    ) -> Real:
        """Return a range sum from an older version."""
        return self._persistent.range_sum(
            left,
            right,
            version=version,
        )

    def historical_min(
        self,
        version: int,
        left: int,
        right: int,
    ) -> Real:
        """Return a range minimum from an older version."""
        return self._persistent.range_min(
            left,
            right,
            version=version,
        )

    def historical_max(
        self,
        version: int,
        left: int,
        right: int,
    ) -> Real:
        """Return a range maximum from an older version."""
        return self._persistent.range_max(
            left,
            right,
            version=version,
        )

    def get(
        self,
        index: int,
    ) -> Real:
        """Return the current value at one position."""
        self._validate_index(
            index
        )

        return self._values[
            index
        ]

    def historical_get(
        self,
        version: int,
        index: int,
    ) -> Real:
        """Return one value from a historical version."""
        return self._persistent.get(
            index,
            version=version,
        )

    def to_list(
        self,
    ) -> list[Real]:
        """Return the current values."""
        return list(
            self._values
        )

    def historical_list(
        self,
        version: int,
    ) -> list[Real]:
        """Return all values from a historical version."""
        return self._persistent.to_list(
            version=version
        )

    def verify_consistency(
        self,
    ) -> bool:
        """Check that all three structures agree on current values."""
        if self._segment.to_list() != self._values:
            return False

        if self._fenwick.to_list() != self._values:
            return False

        if self._persistent.to_list() != self._values:
            return False

        return True