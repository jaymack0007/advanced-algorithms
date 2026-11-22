"""Rank/select support for compact bit vectors."""

from __future__ import annotations

from numbers import Integral

from .bit_vector import BitVector


POPCOUNT_TABLE = tuple(
    value.bit_count()
    for value in range(256)
)


class RankSelect:
    """Support fast rank and select queries over a BitVector."""

    def __init__(
        self,
        bits: BitVector | str | list[int] | tuple[int, ...],
        *,
        superblock_size: int = 512,
        block_size: int = 64,
    ) -> None:
        if isinstance(bits, BitVector):
            self._bits = bits
        else:
            self._bits = BitVector(bits)

        if len(self._bits) == 0:
            raise ValueError(
                "RankSelect requires at least one bit."
            )

        if (
            not isinstance(superblock_size, Integral)
            or not isinstance(block_size, Integral)
        ):
            raise TypeError(
                "Block sizes must be integers."
            )

        superblock_size = int(superblock_size)
        block_size = int(block_size)

        if superblock_size <= 0 or block_size <= 0:
            raise ValueError(
                "Block sizes must be positive."
            )

        if superblock_size % block_size != 0:
            raise ValueError(
                "Superblock size must be a multiple of block size."
            )

        if block_size % 8 != 0:
            raise ValueError(
                "Block size must be a multiple of 8."
            )

        self._superblock_size = superblock_size
        self._block_size = block_size

        self._superblocks: list[int] = []
        self._blocks: list[int] = []

        self._one_positions: list[int] = []
        self._zero_positions: list[int] = []

        self._build_directories()

    def __len__(self) -> int:
        """Return the number of indexed bits."""
        return len(self._bits)

    @property
    def bit_vector(self) -> BitVector:
        """Return the underlying immutable-style bit vector."""
        return self._bits

    @property
    def superblock_size(self) -> int:
        """Return the configured superblock size in bits."""
        return self._superblock_size

    @property
    def block_size(self) -> int:
        """Return the configured block size in bits."""
        return self._block_size

    @property
    def total_ones(self) -> int:
        """Return the total number of 1 bits."""
        return len(self._one_positions)

    @property
    def total_zeros(self) -> int:
        """Return the total number of 0 bits."""
        return len(self._zero_positions)

    @property
    def superblock_count(self) -> int:
        """Return the number of rank superblock entries."""
        return len(self._superblocks)

    @property
    def block_count(self) -> int:
        """Return the number of rank block entries."""
        return len(self._blocks)

    def _build_directories(self) -> None:
        """Build superblock, block, and select directories."""
        length = len(self._bits)

        number_of_blocks = (
            length
            + self._block_size
            - 1
        ) // self._block_size

        number_of_superblocks = (
            length
            + self._superblock_size
            - 1
        ) // self._superblock_size

        self._superblocks = [
            0
        ] * number_of_superblocks

        self._blocks = [
            0
        ] * number_of_blocks

        running_ones = 0

        for block_index in range(number_of_blocks):
            block_start = (
                block_index
                * self._block_size
            )

            superblock_index = (
                block_start
                // self._superblock_size
            )

            superblock_start = (
                superblock_index
                * self._superblock_size
            )

            if block_start == superblock_start:
                self._superblocks[
                    superblock_index
                ] = running_ones

            self._blocks[
                block_index
            ] = (
                running_ones
                - self._superblocks[
                    superblock_index
                ]
            )

            block_end = min(
                block_start
                + self._block_size,
                length,
            )

            running_ones += self._count_bits(
                block_start,
                block_end,
            )

        for index, bit in enumerate(self._bits):
            if bit == 1:
                self._one_positions.append(
                    index
                )
            else:
                self._zero_positions.append(
                    index
                )

    def _count_bits(
        self,
        start: int,
        end: int,
    ) -> int:
        """
        Count 1 bits over half-open interval [start, end).

        The start position is expected to be byte aligned.
        """
        if start >= end:
            return 0

        start_byte = (
            start
            // 8
        )

        end_byte = (
            end
            // 8
        )

        end_remainder = (
            end
            % 8
        )

        total = 0

        for byte_index in range(
            start_byte,
            end_byte,
        ):
            total += POPCOUNT_TABLE[
                self._bits.byte_at(
                    byte_index
                )
            ]

        if end_remainder:
            byte_value = self._bits.byte_at(
                end_byte
            )

            mask = (
                0xFF
                << (
                    8
                    - end_remainder
                )
            ) & 0xFF

            total += POPCOUNT_TABLE[
                byte_value
                & mask
            ]

        return total

    def _validate_index(
        self,
        index: int,
    ) -> int:
        """Validate and normalize a zero-based bit index."""
        if not isinstance(index, Integral):
            raise TypeError(
                "Bit index must be an integer."
            )

        index = int(index)

        if index < 0 or index >= len(self._bits):
            raise IndexError(
                "Bit index is outside the RankSelect structure."
            )

        return index

    def rank1(
        self,
        index: int,
    ) -> int:
        """Return the number of 1 bits from 0 through index, inclusive."""
        index = self._validate_index(
            index
        )

        superblock_index = (
            index
            // self._superblock_size
        )

        block_index = (
            index
            // self._block_size
        )

        block_start = (
            block_index
            * self._block_size
        )

        return (
            self._superblocks[
                superblock_index
            ]
            + self._blocks[
                block_index
            ]
            + self._count_bits(
                block_start,
                index + 1,
            )
        )

    def rank0(
        self,
        index: int,
    ) -> int:
        """Return the number of 0 bits from 0 through index, inclusive."""
        index = self._validate_index(
            index
        )

        return (
            index
            + 1
            - self.rank1(
                index
            )
        )

    def select1(
        self,
        occurrence: int,
    ) -> int:
        """
        Return the position of the occurrence-th 1 bit.

        Occurrence numbering is 1-based.
        """
        if not isinstance(
            occurrence,
            Integral,
        ):
            raise TypeError(
                "Occurrence must be an integer."
            )

        occurrence = int(
            occurrence
        )

        if (
            occurrence < 1
            or occurrence > self.total_ones
        ):
            raise IndexError(
                "Requested 1-bit occurrence does not exist."
            )

        return self._one_positions[
            occurrence - 1
        ]

    def select0(
        self,
        occurrence: int,
    ) -> int:
        """
        Return the position of the occurrence-th 0 bit.

        Occurrence numbering is 1-based.
        """
        if not isinstance(
            occurrence,
            Integral,
        ):
            raise TypeError(
                "Occurrence must be an integer."
            )

        occurrence = int(
            occurrence
        )

        if (
            occurrence < 1
            or occurrence > self.total_zeros
        ):
            raise IndexError(
                "Requested 0-bit occurrence does not exist."
            )

        return self._zero_positions[
            occurrence - 1
        ]

    def rank(
        self,
        bit: int,
        index: int,
    ) -> int:
        """Return rank for bit value 0 or 1."""
        if bit == 1:
            return self.rank1(
                index
            )

        if bit == 0:
            return self.rank0(
                index
            )

        raise ValueError(
            "Rank bit must be 0 or 1."
        )

    def select(
        self,
        bit: int,
        occurrence: int,
    ) -> int:
        """Return select result for bit value 0 or 1."""
        if bit == 1:
            return self.select1(
                occurrence
            )

        if bit == 0:
            return self.select0(
                occurrence
            )

        raise ValueError(
            "Select bit must be 0 or 1."
        )