"""Segment tree with range queries and lazy range-add updates."""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Real


class SegmentTree:
    """Segment tree supporting sum, minimum, and maximum range queries."""

    def __init__(
        self,
        values: Iterable[Real],
    ) -> None:
        data = list(values)

        if not data:
            raise ValueError(
                "SegmentTree requires at least one value."
            )

        if not all(
            isinstance(value, Real)
            for value in data
        ):
            raise TypeError(
                "SegmentTree values must be numeric."
            )

        self._size = len(data)

        capacity = 4 * self._size

        self._sum_tree = [0] * capacity
        self._min_tree = [0] * capacity
        self._max_tree = [0] * capacity
        self._lazy = [0] * capacity

        self._build(
            node=1,
            left=0,
            right=self._size - 1,
            values=data,
        )

    def __len__(self) -> int:
        """Return the number of stored values."""
        return self._size

    def _build(
        self,
        node: int,
        left: int,
        right: int,
        values: list[Real],
    ) -> None:
        """Build the tree recursively in O(n)."""
        if left == right:
            value = values[left]

            self._sum_tree[node] = value
            self._min_tree[node] = value
            self._max_tree[node] = value
            return

        middle = (left + right) // 2

        self._build(
            node * 2,
            left,
            middle,
            values,
        )

        self._build(
            node * 2 + 1,
            middle + 1,
            right,
            values,
        )

        self._pull(node)

    def _pull(
        self,
        node: int,
    ) -> None:
        """Recalculate a parent from its two children."""
        left_child = node * 2
        right_child = left_child + 1

        self._sum_tree[node] = (
            self._sum_tree[left_child]
            + self._sum_tree[right_child]
        )

        self._min_tree[node] = min(
            self._min_tree[left_child],
            self._min_tree[right_child],
        )

        self._max_tree[node] = max(
            self._max_tree[left_child],
            self._max_tree[right_child],
        )

    def _apply(
        self,
        node: int,
        left: int,
        right: int,
        delta: Real,
    ) -> None:
        """Apply a pending range addition to one tree node."""
        segment_length = right - left + 1

        self._sum_tree[node] += delta * segment_length
        self._min_tree[node] += delta
        self._max_tree[node] += delta
        self._lazy[node] += delta

    def _push(
        self,
        node: int,
        left: int,
        right: int,
    ) -> None:
        """Push a lazy update from a parent to its children."""
        pending = self._lazy[node]

        if pending == 0 or left == right:
            return

        middle = (left + right) // 2

        self._apply(
            node * 2,
            left,
            middle,
            pending,
        )

        self._apply(
            node * 2 + 1,
            middle + 1,
            right,
            pending,
        )

        self._lazy[node] = 0

    def _validate_range(
        self,
        left: int,
        right: int,
    ) -> None:
        """Validate an inclusive query or update range."""
        if not isinstance(left, int) or not isinstance(right, int):
            raise TypeError(
                "Range indices must be integers."
            )

        if left < 0:
            raise IndexError(
                "Left index cannot be negative."
            )

        if right >= self._size:
            raise IndexError(
                "Right index is outside the tree."
            )

        if left > right:
            raise ValueError(
                "Left index cannot exceed right index."
            )

    def _query(
        self,
        node: int,
        left: int,
        right: int,
        query_left: int,
        query_right: int,
    ) -> tuple[Real, Real, Real] | None:
        """Return sum, minimum, and maximum for an inclusive range."""
        if query_right < left or right < query_left:
            return None

        if query_left <= left and right <= query_right:
            return (
                self._sum_tree[node],
                self._min_tree[node],
                self._max_tree[node],
            )

        self._push(
            node,
            left,
            right,
        )

        middle = (left + right) // 2

        left_result = self._query(
            node * 2,
            left,
            middle,
            query_left,
            query_right,
        )

        right_result = self._query(
            node * 2 + 1,
            middle + 1,
            right,
            query_left,
            query_right,
        )

        if left_result is None:
            return right_result

        if right_result is None:
            return left_result

        return (
            left_result[0] + right_result[0],
            min(
                left_result[1],
                right_result[1],
            ),
            max(
                left_result[2],
                right_result[2],
            ),
        )

    def query(
        self,
        left: int,
        right: int,
    ) -> tuple[Real, Real, Real]:
        """
        Return (sum, minimum, maximum) for inclusive range [left, right].
        """
        self._validate_range(
            left,
            right,
        )

        result = self._query(
            node=1,
            left=0,
            right=self._size - 1,
            query_left=left,
            query_right=right,
        )

        if result is None:
            raise RuntimeError(
                "Unexpected empty query result."
            )

        return result

    def range_sum(
        self,
        left: int,
        right: int,
    ) -> Real:
        """Return the sum over inclusive range [left, right]."""
        return self.query(
            left,
            right,
        )[0]

    def range_min(
        self,
        left: int,
        right: int,
    ) -> Real:
        """Return the minimum over inclusive range [left, right]."""
        return self.query(
            left,
            right,
        )[1]

    def range_max(
        self,
        left: int,
        right: int,
    ) -> Real:
        """Return the maximum over inclusive range [left, right]."""
        return self.query(
            left,
            right,
        )[2]

    def _range_add(
        self,
        node: int,
        left: int,
        right: int,
        update_left: int,
        update_right: int,
        delta: Real,
    ) -> None:
        """Apply a lazy range-add update recursively."""
        if update_right < left or right < update_left:
            return

        if update_left <= left and right <= update_right:
            self._apply(
                node,
                left,
                right,
                delta,
            )
            return

        self._push(
            node,
            left,
            right,
        )

        middle = (left + right) // 2

        self._range_add(
            node * 2,
            left,
            middle,
            update_left,
            update_right,
            delta,
        )

        self._range_add(
            node * 2 + 1,
            middle + 1,
            right,
            update_left,
            update_right,
            delta,
        )

        self._pull(node)

    def range_add(
        self,
        left: int,
        right: int,
        delta: Real,
    ) -> None:
        """Add delta to every value in inclusive range [left, right]."""
        self._validate_range(
            left,
            right,
        )

        if not isinstance(delta, Real):
            raise TypeError(
                "Update value must be numeric."
            )

        self._range_add(
            node=1,
            left=0,
            right=self._size - 1,
            update_left=left,
            update_right=right,
            delta=delta,
        )

    def range_update(
        self,
        left: int,
        right: int,
        delta: Real,
    ) -> None:
        """Alias for range_add."""
        self.range_add(
            left,
            right,
            delta,
        )

    def get(
        self,
        index: int,
    ) -> Real:
        """Return the value at one index."""
        return self.range_sum(
            index,
            index,
        )

    def to_list(
        self,
    ) -> list[Real]:
        """Return the current values represented by the tree."""
        return [
            self.get(index)
            for index in range(self._size)
        ]