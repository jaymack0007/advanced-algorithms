"""DNA sequence indexing with Wavelet Trees and rank/select bit vectors."""

from __future__ import annotations

from ..succinct.rank_select import RankSelect
from ..succinct.wavelet_tree import WaveletTree


DNA_ALPHABET = (
    "A",
    "C",
    "G",
    "T",
)


class DNAIndex:
    """Index DNA sequences for range, quantile, and pattern queries."""

    def __init__(
        self,
        sequence: str,
    ) -> None:
        if not isinstance(
            sequence,
            str,
        ):
            raise TypeError(
                "DNA sequence must be a string."
            )

        sequence = sequence.upper()

        if not sequence:
            raise ValueError(
                "DNA sequence cannot be empty."
            )

        invalid = {
            symbol
            for symbol in sequence
            if symbol not in DNA_ALPHABET
        }

        if invalid:
            raise ValueError(
                "DNA sequence may contain only A, C, G, and T."
            )

        self._sequence = sequence

        self._wavelet = WaveletTree(
            sequence
        )

        self._masks = {
            nucleotide: RankSelect(
                [
                    1
                    if symbol == nucleotide
                    else 0
                    for symbol in sequence
                ]
            )
            for nucleotide in DNA_ALPHABET
        }

    def __len__(
        self,
    ) -> int:
        """Return the DNA sequence length."""
        return len(
            self._sequence
        )

    @property
    def sequence(
        self,
    ) -> str:
        """Return the indexed DNA sequence."""
        return self._sequence

    def _validate_nucleotide(
        self,
        nucleotide: str,
    ) -> str:
        """Validate and normalize one nucleotide."""
        if not isinstance(
            nucleotide,
            str,
        ):
            raise TypeError(
                "Nucleotide must be a string."
            )

        nucleotide = nucleotide.upper()

        if nucleotide not in DNA_ALPHABET:
            raise ValueError(
                "Nucleotide must be A, C, G, or T."
            )

        return nucleotide

    def _validate_index(
        self,
        index: int,
    ) -> None:
        """Validate one zero-based sequence index."""
        if not isinstance(
            index,
            int,
        ):
            raise TypeError(
                "Index must be an integer."
            )

        if index < 0 or index >= len(
            self._sequence
        ):
            raise IndexError(
                "Index is outside the DNA sequence."
            )

    def _validate_range(
        self,
        left: int,
        right: int,
    ) -> None:
        """Validate an inclusive DNA range."""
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

    def nucleotide_at(
        self,
        index: int,
    ) -> str:
        """Return the nucleotide stored at one index."""
        self._validate_index(
            index
        )

        return self._wavelet.access(
            index
        )

    def count(
        self,
        nucleotide: str,
        left: int = 0,
        right: int | None = None,
    ) -> int:
        """Count one nucleotide in inclusive range [left, right]."""
        nucleotide = self._validate_nucleotide(
            nucleotide
        )

        if right is None:
            right = (
                len(
                    self._sequence
                )
                - 1
            )

        self._validate_range(
            left,
            right,
        )

        mask = self._masks[
            nucleotide
        ]

        right_count = mask.rank1(
            right
        )

        if left == 0:
            return right_count

        return (
            right_count
            - mask.rank1(
                left - 1
            )
        )

    def counts(
        self,
        left: int = 0,
        right: int | None = None,
    ) -> dict[str, int]:
        """Return counts for A, C, G, and T in one range."""
        if right is None:
            right = (
                len(
                    self._sequence
                )
                - 1
            )

        self._validate_range(
            left,
            right,
        )

        return {
            nucleotide: self.count(
                nucleotide,
                left,
                right,
            )
            for nucleotide in DNA_ALPHABET
        }

    def kth_nucleotide(
        self,
        left: int,
        right: int,
        k: int,
    ) -> str:
        """
        Return the k-th nucleotide in sorted order within a range.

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
                "k must be an integer."
            )

        return self._wavelet.range_quantile(
            left,
            right,
            k,
        )

    def positions(
        self,
        nucleotide: str,
        left: int = 0,
        right: int | None = None,
    ) -> list[int]:
        """Return positions of one nucleotide inside an inclusive range."""
        nucleotide = self._validate_nucleotide(
            nucleotide
        )

        if right is None:
            right = (
                len(
                    self._sequence
                )
                - 1
            )

        self._validate_range(
            left,
            right,
        )

        mask = self._masks[
            nucleotide
        ]

        first_occurrence = (
            1
            if left == 0
            else (
                mask.rank1(
                    left - 1
                )
                + 1
            )
        )

        last_occurrence = mask.rank1(
            right
        )

        if first_occurrence > last_occurrence:
            return []

        return [
            mask.select1(
                occurrence
            )
            for occurrence in range(
                first_occurrence,
                last_occurrence + 1,
            )
        ]

    def pattern_frequency(
        self,
        pattern: str,
        left: int = 0,
        right: int | None = None,
    ) -> int:
        """
        Count overlapping pattern occurrences fully contained in a range.

        Rank/select finds candidate positions for the pattern's first
        nucleotide. The full pattern is then verified against the sequence.
        """
        if not isinstance(
            pattern,
            str,
        ):
            raise TypeError(
                "DNA pattern must be a string."
            )

        pattern = pattern.upper()

        if not pattern:
            raise ValueError(
                "DNA pattern cannot be empty."
            )

        if any(
            symbol not in DNA_ALPHABET
            for symbol in pattern
        ):
            raise ValueError(
                "DNA pattern may contain only A, C, G, and T."
            )

        if right is None:
            right = (
                len(
                    self._sequence
                )
                - 1
            )

        self._validate_range(
            left,
            right,
        )

        pattern_length = len(
            pattern
        )

        last_start = (
            right
            - pattern_length
            + 1
        )

        if last_start < left:
            return 0

        candidates = self.positions(
            pattern[0],
            left,
            last_start,
        )

        matches = 0

        for start in candidates:
            if self._sequence[
                start : start + pattern_length
            ] == pattern:
                matches += 1

        return matches

    def gc_content(
        self,
        left: int = 0,
        right: int | None = None,
    ) -> float:
        """Return the fraction of G and C nucleotides in one range."""
        if right is None:
            right = (
                len(
                    self._sequence
                )
                - 1
            )

        self._validate_range(
            left,
            right,
        )

        length = (
            right
            - left
            + 1
        )

        gc_count = (
            self.count(
                "G",
                left,
                right,
            )
            + self.count(
                "C",
                left,
                right,
            )
        )

        return (
            gc_count
            / length
        )

    def wavelet_bits(
        self,
    ) -> int:
        """Return the number of routing bits stored by the Wavelet Tree."""
        return self._wavelet.bit_count()