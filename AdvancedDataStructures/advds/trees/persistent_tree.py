"""Persistent segment tree with immutable shared nodes."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from collections.abc import Iterable


@dataclass(frozen=True, slots=True)
class PersistentNode:
    """Immutable node used by the persistent segment tree."""

    left: PersistentNode | None
    right: PersistentNode | None
    total: Real
    minimum: Real
    maximum: Real


class PersistentSegmentTree:
    """Persistent segment tree supporting point updates and range queries."""

    def __init__(
        self,
        values: Iterable[Real],
    ) -> None:
        data = list(values)

        if not data:
            raise ValueError(
                "PersistentSegmentTree requires at least one value."
            )

        if not all(
            isinstance(value, Real)
            for value in data
        ):
            raise TypeError(
                "PersistentSegmentTree values must be numeric."
            )

        self._size = len(data)

        first_root = self._build(
            data,
            0,
            self._size - 1,
        )

        self._roots = [
            first_root
        ]

    def __len__(
        self,
    ) -> int:
        """Return the number of stored values."""
        return self._size

    @property
    def version_count(
        self,
    ) -> int:
        """Return the number of stored versions."""
        return len(
            self._roots
        )

    @property
    def latest_version(
        self,
    ) -> int:
        """Return the index of the newest version."""
        return (
            len(
                self._roots
            )
            - 1
        )

    def _build(
        self,
        values: list[Real],
        left: int,
        right: int,
    ) -> PersistentNode:
        """Build the initial immutable tree."""
        if left == right:
            value = values[
                left
            ]

            return PersistentNode(
                left=None,
                right=None,
                total=value,
                minimum=value,
                maximum=value,
            )

        middle = (
            left
            + right
        ) // 2

        left_node = self._build(
            values,
            left,
            middle,
        )

        right_node = self._build(
            values,
            middle + 1,
            right,
        )

        return self._combine(
            left_node,
            right_node,
        )

    def _combine(
        self,
        left_node: PersistentNode,
        right_node: PersistentNode,
    ) -> PersistentNode:
        """Create one parent node from two children."""
        return PersistentNode(
            left=left_node,
            right=right_node,
            total=(
                left_node.total
                + right_node.total
            ),
            minimum=min(
                left_node.minimum,
                right_node.minimum,
            ),
            maximum=max(
                left_node.maximum,
                right_node.maximum,
            ),
        )

    def _validate_index(
        self,
        index: int,
    ) -> None:
        """Validate a zero-based data index."""
        if not isinstance(
            index,
            int,
        ):
            raise TypeError(
                "Index must be an integer."
            )

        if index < 0 or index >= self._size:
            raise IndexError(
                "Index is outside the persistent tree."
            )

    def _validate_version(
        self,
        version: int,
    ) -> None:
        """Validate a stored version index."""
        if not isinstance(
            version,
            int,
        ):
            raise TypeError(
                "Version must be an integer."
            )

        if version < 0 or version >= len(
            self._roots
        ):
            raise IndexError(
                "Version does not exist."
            )

    def _validate_range(
        self,
        left: int,
        right: int,
    ) -> None:
        """Validate an inclusive query range."""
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

    def _update(
        self,
        node: PersistentNode,
        left: int,
        right: int,
        index: int,
        value: Real,
    ) -> PersistentNode:
        """Return a new root path while sharing all untouched nodes."""
        if left == right:
            return PersistentNode(
                left=None,
                right=None,
                total=value,
                minimum=value,
                maximum=value,
            )

        middle = (
            left
            + right
        ) // 2

        if index <= middle:
            if node.left is None or node.right is None:
                raise RuntimeError(
                    "Invalid persistent tree structure."
                )

            new_left = self._update(
                node.left,
                left,
                middle,
                index,
                value,
            )

            return self._combine(
                new_left,
                node.right,
            )

        if node.left is None or node.right is None:
            raise RuntimeError(
                "Invalid persistent tree structure."
            )

        new_right = self._update(
            node.right,
            middle + 1,
            right,
            index,
            value,
        )

        return self._combine(
            node.left,
            new_right,
        )

    def update(
        self,
        index: int,
        value: Real,
        *,
        base_version: int | None = None,
    ) -> int:
        """
        Create a new version with one index changed.

        By default the newest version is used as the base.
        Returns the newly created version number.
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

        if base_version is None:
            base_version = self.latest_version

        self._validate_version(
            base_version
        )

        new_root = self._update(
            self._roots[
                base_version
            ],
            0,
            self._size - 1,
            index,
            value,
        )

        self._roots.append(
            new_root
        )

        return self.latest_version

    def _query(
        self,
        node: PersistentNode,
        left: int,
        right: int,
        query_left: int,
        query_right: int,
    ) -> tuple[Real, Real, Real] | None:
        """Query one immutable version recursively."""
        if (
            query_right < left
            or right < query_left
        ):
            return None

        if (
            query_left <= left
            and right <= query_right
        ):
            return (
                node.total,
                node.minimum,
                node.maximum,
            )

        if node.left is None or node.right is None:
            raise RuntimeError(
                "Invalid persistent tree structure."
            )

        middle = (
            left
            + right
        ) // 2

        left_result = self._query(
            node.left,
            left,
            middle,
            query_left,
            query_right,
        )

        right_result = self._query(
            node.right,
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
            left_result[0]
            + right_result[0],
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
        *,
        version: int | None = None,
    ) -> tuple[Real, Real, Real]:
        """
        Return (sum, minimum, maximum) for one version and inclusive range.
        """
        self._validate_range(
            left,
            right,
        )

        if version is None:
            version = self.latest_version

        self._validate_version(
            version
        )

        result = self._query(
            self._roots[
                version
            ],
            0,
            self._size - 1,
            left,
            right,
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
        *,
        version: int | None = None,
    ) -> Real:
        """Return range sum from one version."""
        return self.query(
            left,
            right,
            version=version,
        )[0]

    def range_min(
        self,
        left: int,
        right: int,
        *,
        version: int | None = None,
    ) -> Real:
        """Return range minimum from one version."""
        return self.query(
            left,
            right,
            version=version,
        )[1]

    def range_max(
        self,
        left: int,
        right: int,
        *,
        version: int | None = None,
    ) -> Real:
        """Return range maximum from one version."""
        return self.query(
            left,
            right,
            version=version,
        )[2]

    def get(
        self,
        index: int,
        *,
        version: int | None = None,
    ) -> Real:
        """Return one value from one version."""
        return self.range_sum(
            index,
            index,
            version=version,
        )

    def to_list(
        self,
        *,
        version: int | None = None,
    ) -> list[Real]:
        """Return all values from one version."""
        if version is None:
            version = self.latest_version

        self._validate_version(
            version
        )

        return [
            self.get(
                index,
                version=version,
            )
            for index in range(
                self._size
            )
        ]

    def root(
        self,
        version: int,
    ) -> PersistentNode:
        """Return a root node for structural-sharing inspection."""
        self._validate_version(
            version
        )

        return self._roots[
            version
        ]