"""Compact fixed-length bit-vector storage."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from numbers import Integral


class BitVector:
    """Store a fixed sequence of bits packed into bytes."""

    def __init__(
        self,
        bits: Iterable[int] | str,
    ) -> None:
        if isinstance(
            bits,
            str,
        ):
            if not all(
                character in {
                    "0",
                    "1",
                }
                for character in bits
            ):
                raise ValueError(
                    "Bit string may contain only 0 and 1."
                )

            values = [
                1
                if character == "1"
                else 0
                for character in bits
            ]

        else:
            values = list(
                bits
            )

            for bit in values:
                if (
                    not isinstance(
                        bit,
                        Integral,
                    )
                    or bit not in (
                        0,
                        1,
                    )
                ):
                    raise ValueError(
                        "BitVector values must be 0 or 1."
                    )

            values = [
                int(
                    bit
                )
                for bit in values
            ]

        self._length = len(
            values
        )

        self._bytes = bytearray(
            (
                self._length
                + 7
            )
            // 8
        )

        for index, bit in enumerate(
            values
        ):
            if bit:
                byte_index = (
                    index
                    // 8
                )

                bit_offset = (
                    7
                    - (
                        index
                        % 8
                    )
                )

                self._bytes[
                    byte_index
                ] |= (
                    1
                    << bit_offset
                )

    def __len__(
        self,
    ) -> int:
        """Return the number of stored bits."""
        return self._length

    def __iter__(
        self,
    ) -> Iterator[int]:
        """Iterate over bits from left to right."""
        for index in range(
            self._length
        ):
            yield self[
                index
            ]

    def _validate_index(
        self,
        index: int,
    ) -> None:
        """Validate a zero-based bit index."""
        if not isinstance(
            index,
            Integral,
        ):
            raise TypeError(
                "Bit index must be an integer."
            )

        if index < 0 or index >= self._length:
            raise IndexError(
                "Bit index is outside the BitVector."
            )

    def __getitem__(
        self,
        index: int,
    ) -> int:
        """Return one bit using zero-based indexing."""
        self._validate_index(
            index
        )

        index = int(
            index
        )

        byte_index = (
            index
            // 8
        )

        bit_offset = (
            7
            - (
                index
                % 8
            )
        )

        return (
            self._bytes[
                byte_index
            ]
            >> bit_offset
        ) & 1

    def bit(
        self,
        index: int,
    ) -> int:
        """Return one bit."""
        return self[
            index
        ]

    @property
    def byte_count(
        self,
    ) -> int:
        """Return the number of packed bytes used for bit storage."""
        return len(
            self._bytes
        )

    @property
    def storage_bits(
        self,
    ) -> int:
        """Return the number of allocated packed-storage bits."""
        return (
            len(
                self._bytes
            )
            * 8
        )

    def byte_at(
        self,
        byte_index: int,
    ) -> int:
        """Return one packed byte as an integer from 0 through 255."""
        if not isinstance(
            byte_index,
            Integral,
        ):
            raise TypeError(
                "Byte index must be an integer."
            )

        if (
            byte_index < 0
            or byte_index >= len(
                self._bytes
            )
        ):
            raise IndexError(
                "Byte index is outside the BitVector."
            )

        return int(
            self._bytes[
                int(
                    byte_index
                )
            ]
        )

    def packed_bytes(
        self,
    ) -> bytes:
        """Return an immutable copy of the packed byte representation."""
        return bytes(
            self._bytes
        )

    def count_ones(
        self,
    ) -> int:
        """Return the total number of 1 bits."""
        return sum(
            byte.bit_count()
            for byte in self._bytes
        )

    def count_zeros(
        self,
    ) -> int:
        """Return the total number of 0 bits."""
        return (
            self._length
            - self.count_ones()
        )

    def to_list(
        self,
    ) -> list[int]:
        """Return the unpacked bits as a list."""
        return list(
            self
        )

    def to01(
        self,
    ) -> str:
        """Return the bit vector as a string of 0 and 1 characters."""
        return "".join(
            str(
                bit
            )
            for bit in self
        )

    def __repr__(
        self,
    ) -> str:
        """Return a compact debugging representation."""
        return (
            f"BitVector('{self.to01()}')"
        )