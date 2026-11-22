"""Wavelet Tree for compact sequence indexing and range queries."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .rank_select import RankSelect


@dataclass(slots=True)
class _WaveletNode:
    """Internal Wavelet Tree node."""

    alphabet: tuple[Any, ...]
    length: int
    rank_select: RankSelect | None = None
    left: _WaveletNode | None = None
    right: _WaveletNode | None = None

    @property
    def is_leaf(self) -> bool:
        """Return True when this node represents one symbol."""
        return len(self.alphabet) == 1

    @property
    def symbol(self):
        """Return the leaf symbol, or None for an internal node."""
        if self.is_leaf:
            return self.alphabet[0]

        return None


class WaveletTree:
    """Wavelet Tree supporting compact range and quantile queries."""

    def __init__(
        self,
        sequence: Iterable[Any] | str,
    ) -> None:
        data = list(sequence)

        if not data:
            raise ValueError(
                "WaveletTree requires at least one symbol."
            )

        try:
            alphabet = tuple(
                sorted(
                    set(data)
                )
            )
        except TypeError as error:
            raise TypeError(
                "WaveletTree symbols must be mutually sortable."
            ) from error

        self._length = len(data)
        self._alphabet = alphabet
        self._alphabet_set = set(alphabet)

        self._root = self._build(
            data,
            alphabet,
        )

    def __len__(
        self,
    ) -> int:
        """Return the number of indexed symbols."""
        return self._length

    @property
    def alphabet(
        self,
    ) -> tuple[Any, ...]:
        """Return the ordered alphabet used by the tree."""
        return self._alphabet

    def _build(
        self,
        sequence: list[Any],
        alphabet: tuple[Any, ...],
    ) -> _WaveletNode:
        """Build one Wavelet Tree node recursively."""
        node = _WaveletNode(
            alphabet=alphabet,
            length=len(sequence),
        )

        if len(alphabet) == 1:
            return node

        middle = (
            len(alphabet)
            // 2
        )

        left_alphabet = alphabet[
            :middle
        ]

        right_alphabet = alphabet[
            middle:
        ]

        left_symbols = set(
            left_alphabet
        )

        bits: list[int] = []
        left_sequence: list[Any] = []
        right_sequence: list[Any] = []

        for symbol in sequence:
            if symbol in left_symbols:
                bits.append(
                    0
                )

                left_sequence.append(
                    symbol
                )

            else:
                bits.append(
                    1
                )

                right_sequence.append(
                    symbol
                )

        node.rank_select = RankSelect(
            bits
        )

        node.left = self._build(
            left_sequence,
            left_alphabet,
        )

        node.right = self._build(
            right_sequence,
            right_alphabet,
        )

        return node

    def _validate_index(
        self,
        index: int,
    ) -> None:
        """Validate a zero-based sequence index."""
        if not isinstance(
            index,
            int,
        ):
            raise TypeError(
                "Index must be an integer."
            )

        if index < 0 or index >= self._length:
            raise IndexError(
                "Index is outside the Wavelet Tree."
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

    def _validate_symbol(
        self,
        symbol,
    ) -> None:
        """Validate that a symbol exists in the indexed alphabet."""
        if symbol not in self._alphabet_set:
            raise ValueError(
                "Symbol is not present in the Wavelet Tree alphabet."
            )

    @staticmethod
    def _rank_before(
        rank_select: RankSelect,
        bit: int,
        index: int,
    ) -> int:
        """Return count of bit before index."""
        if index <= 0:
            return 0

        return rank_select.rank(
            bit,
            index - 1,
        )

    @staticmethod
    def _map_range(
        rank_select: RankSelect,
        bit: int,
        left: int,
        right: int,
    ) -> tuple[int, int] | None:
        """Map one inclusive parent range into a child sequence."""
        before_left = WaveletTree._rank_before(
            rank_select,
            bit,
            left,
        )

        through_right = rank_select.rank(
            bit,
            right,
        )

        count = (
            through_right
            - before_left
        )

        if count == 0:
            return None

        return (
            before_left,
            through_right - 1,
        )

    def access(
        self,
        index: int,
    ):
        """Return the symbol stored at one position."""
        self._validate_index(
            index
        )

        node = self._root
        local_index = index

        while not node.is_leaf:
            rank_select = node.rank_select

            if rank_select is None:
                raise RuntimeError(
                    "Invalid Wavelet Tree node."
                )

            bit = rank_select.bit_vector[
                local_index
            ]

            mapped_index = (
                rank_select.rank(
                    bit,
                    local_index,
                )
                - 1
            )

            if bit == 0:
                if node.left is None:
                    raise RuntimeError(
                        "Invalid Wavelet Tree structure."
                    )

                node = node.left

            else:
                if node.right is None:
                    raise RuntimeError(
                        "Invalid Wavelet Tree structure."
                    )

                node = node.right

            local_index = mapped_index

        return node.symbol

    def rank(
        self,
        symbol,
        index: int,
    ) -> int:
        """Count symbol occurrences from index 0 through index, inclusive."""
        self._validate_symbol(
            symbol
        )

        self._validate_index(
            index
        )

        node = self._root
        local_index = index

        while not node.is_leaf:
            rank_select = node.rank_select

            if rank_select is None:
                raise RuntimeError(
                    "Invalid Wavelet Tree node."
                )

            middle = (
                len(node.alphabet)
                // 2
            )

            left_alphabet = node.alphabet[
                :middle
            ]

            if symbol in left_alphabet:
                count = rank_select.rank0(
                    local_index
                )

                if count == 0:
                    return 0

                local_index = (
                    count - 1
                )

                if node.left is None:
                    raise RuntimeError(
                        "Invalid Wavelet Tree structure."
                    )

                node = node.left

            else:
                count = rank_select.rank1(
                    local_index
                )

                if count == 0:
                    return 0

                local_index = (
                    count - 1
                )

                if node.right is None:
                    raise RuntimeError(
                        "Invalid Wavelet Tree structure."
                    )

                node = node.right

        return (
            local_index
            + 1
        )

    def frequency(
        self,
        symbol,
    ) -> int:
        """Return the total number of occurrences of one symbol."""
        self._validate_symbol(
            symbol
        )

        return self.rank(
            symbol,
            self._length - 1,
        )

    def range_count(
        self,
        symbol,
        left: int,
        right: int,
    ) -> int:
        """Count one symbol in inclusive range [left, right]."""
        self._validate_symbol(
            symbol
        )

        self._validate_range(
            left,
            right,
        )

        if left == 0:
            return self.rank(
                symbol,
                right,
            )

        return (
            self.rank(
                symbol,
                right,
            )
            - self.rank(
                symbol,
                left - 1,
            )
        )

    def range_quantile(
        self,
        left: int,
        right: int,
        k: int,
    ):
        """
        Return the k-th smallest symbol in inclusive range [left, right].

        k uses 1-based numbering.
        """
        self._validate_range(
            left,
            right,
        )

        if not isinstance(
            k,
            int,
        ):
            raise TypeError(
                "Quantile position must be an integer."
            )

        range_length = (
            right
            - left
            + 1
        )

        if k < 1 or k > range_length:
            raise IndexError(
                "Quantile position is outside the selected range."
            )

        node = self._root
        local_left = left
        local_right = right
        local_k = k

        while not node.is_leaf:
            rank_select = node.rank_select

            if rank_select is None:
                raise RuntimeError(
                    "Invalid Wavelet Tree node."
                )

            left_range = self._map_range(
                rank_select,
                0,
                local_left,
                local_right,
            )

            left_count = (
                0
                if left_range is None
                else (
                    left_range[1]
                    - left_range[0]
                    + 1
                )
            )

            if local_k <= left_count:
                if left_range is None or node.left is None:
                    raise RuntimeError(
                        "Invalid Wavelet Tree structure."
                    )

                local_left, local_right = left_range
                node = node.left

            else:
                right_range = self._map_range(
                    rank_select,
                    1,
                    local_left,
                    local_right,
                )

                if right_range is None or node.right is None:
                    raise RuntimeError(
                        "Invalid Wavelet Tree structure."
                    )

                local_k -= left_count
                local_left, local_right = right_range
                node = node.right

        return node.symbol

    def range_frequencies(
        self,
        left: int,
        right: int,
    ) -> dict[Any, int]:
        """Return symbol frequencies for one inclusive range."""
        self._validate_range(
            left,
            right,
        )

        return {
            symbol: count
            for symbol in self._alphabet
            if (
                count := self.range_count(
                    symbol,
                    left,
                    right,
                )
            ) > 0
        }

    def counts(
        self,
    ) -> dict[Any, int]:
        """Return total frequency for every symbol."""
        return {
            symbol: self.frequency(
                symbol
            )
            for symbol in self._alphabet
        }

    def to_list(
        self,
    ) -> list[Any]:
        """Reconstruct and return the indexed sequence."""
        return [
            self.access(
                index
            )
            for index in range(
                self._length
            )
        ]

    def bit_count(
        self,
    ) -> int:
        """Return total number of routing bits stored in internal nodes."""
        def visit(
            node: _WaveletNode,
        ) -> int:
            if node.is_leaf:
                return 0

            total = node.length

            if node.left is not None:
                total += visit(
                    node.left
                )

            if node.right is not None:
                total += visit(
                    node.right
                )

            return total

        return visit(
            self._root
        )

    def symbol_counts_direct(
        self,
    ) -> dict[Any, int]:
        """
        Return direct reconstructed counts.

        This helper is useful when validating compressed-index behavior.
        """
        return dict(
            Counter(
                self.to_list()
            )
        )