"""Naive and recursive cache-oblivious-style matrix operations."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real


Matrix = list[list[Real]]


def _validate_matrix(
    matrix: Sequence[Sequence[Real]],
    *,
    name: str = "Matrix",
) -> tuple[int, int]:
    """Validate a non-empty rectangular numeric matrix."""
    if not isinstance(
        matrix,
        Sequence,
    ) or isinstance(
        matrix,
        (str, bytes),
    ):
        raise TypeError(
            f"{name} must be a sequence of rows."
        )

    if len(matrix) == 0:
        raise ValueError(
            f"{name} cannot be empty."
        )

    first_row = matrix[0]

    if not isinstance(
        first_row,
        Sequence,
    ) or isinstance(
        first_row,
        (str, bytes),
    ):
        raise TypeError(
            f"{name} rows must be sequences."
        )

    if len(first_row) == 0:
        raise ValueError(
            f"{name} rows cannot be empty."
        )

    column_count = len(
        first_row
    )

    for row in matrix:
        if not isinstance(
            row,
            Sequence,
        ) or isinstance(
            row,
            (str, bytes),
        ):
            raise TypeError(
                f"{name} rows must be sequences."
            )

        if len(row) != column_count:
            raise ValueError(
                f"{name} must be rectangular."
            )

        for value in row:
            if not isinstance(
                value,
                Real,
            ):
                raise TypeError(
                    f"{name} values must be numeric."
                )

    return (
        len(matrix),
        column_count,
    )


def naive_matrix_multiply(
    first: Sequence[Sequence[Real]],
    second: Sequence[Sequence[Real]],
) -> Matrix:
    """Multiply two matrices using the standard triple-loop algorithm."""
    first_rows, first_columns = _validate_matrix(
        first,
        name="First matrix",
    )

    second_rows, second_columns = _validate_matrix(
        second,
        name="Second matrix",
    )

    if first_columns != second_rows:
        raise ValueError(
            "Matrix dimensions are incompatible for multiplication."
        )

    result: Matrix = [
        [
            0
            for _ in range(
                second_columns
            )
        ]
        for _ in range(
            first_rows
        )
    ]

    for row in range(
        first_rows
    ):
        for shared in range(
            first_columns
        ):
            first_value = first[
                row
            ][
                shared
            ]

            for column in range(
                second_columns
            ):
                result[
                    row
                ][
                    column
                ] += (
                    first_value
                    * second[
                        shared
                    ][
                        column
                    ]
                )

    return result


def cache_oblivious_matrix_multiply(
    first: Sequence[Sequence[Real]],
    second: Sequence[Sequence[Real]],
    *,
    base_case: int = 16,
) -> Matrix:
    """
    Multiply matrices using recursive divide-and-conquer traversal.

    The recursion repeatedly divides the largest active dimension.
    """
    first_rows, first_columns = _validate_matrix(
        first,
        name="First matrix",
    )

    second_rows, second_columns = _validate_matrix(
        second,
        name="Second matrix",
    )

    if first_columns != second_rows:
        raise ValueError(
            "Matrix dimensions are incompatible for multiplication."
        )

    if not isinstance(
        base_case,
        int,
    ):
        raise TypeError(
            "Base-case size must be an integer."
        )

    if base_case <= 0:
        raise ValueError(
            "Base-case size must be positive."
        )

    result: Matrix = [
        [
            0
            for _ in range(
                second_columns
            )
        ]
        for _ in range(
            first_rows
        )
    ]

    def multiply_range(
        row_start: int,
        row_end: int,
        shared_start: int,
        shared_end: int,
        column_start: int,
        column_end: int,
    ) -> None:
        row_size = (
            row_end
            - row_start
        )

        shared_size = (
            shared_end
            - shared_start
        )

        column_size = (
            column_end
            - column_start
        )

        if (
            row_size <= base_case
            and shared_size <= base_case
            and column_size <= base_case
        ):
            for row in range(
                row_start,
                row_end,
            ):
                for shared in range(
                    shared_start,
                    shared_end,
                ):
                    first_value = first[
                        row
                    ][
                        shared
                    ]

                    for column in range(
                        column_start,
                        column_end,
                    ):
                        result[
                            row
                        ][
                            column
                        ] += (
                            first_value
                            * second[
                                shared
                            ][
                                column
                            ]
                        )

            return

        if (
            row_size >= shared_size
            and row_size >= column_size
            and row_size > 1
        ):
            middle = (
                row_start
                + row_end
            ) // 2

            multiply_range(
                row_start,
                middle,
                shared_start,
                shared_end,
                column_start,
                column_end,
            )

            multiply_range(
                middle,
                row_end,
                shared_start,
                shared_end,
                column_start,
                column_end,
            )

            return

        if (
            column_size >= shared_size
            and column_size > 1
        ):
            middle = (
                column_start
                + column_end
            ) // 2

            multiply_range(
                row_start,
                row_end,
                shared_start,
                shared_end,
                column_start,
                middle,
            )

            multiply_range(
                row_start,
                row_end,
                shared_start,
                shared_end,
                middle,
                column_end,
            )

            return

        if shared_size > 1:
            middle = (
                shared_start
                + shared_end
            ) // 2

            multiply_range(
                row_start,
                row_end,
                shared_start,
                middle,
                column_start,
                column_end,
            )

            multiply_range(
                row_start,
                row_end,
                middle,
                shared_end,
                column_start,
                column_end,
            )

            return

        for row in range(
            row_start,
            row_end,
        ):
            for shared in range(
                shared_start,
                shared_end,
            ):
                first_value = first[
                    row
                ][
                    shared
                ]

                for column in range(
                    column_start,
                    column_end,
                ):
                    result[
                        row
                    ][
                        column
                    ] += (
                        first_value
                        * second[
                            shared
                        ][
                            column
                        ]
                    )

    multiply_range(
        0,
        first_rows,
        0,
        first_columns,
        0,
        second_columns,
    )

    return result


def naive_transpose(
    matrix: Sequence[Sequence[Real]],
) -> Matrix:
    """Transpose a matrix using ordinary row-major loops."""
    rows, columns = _validate_matrix(
        matrix
    )

    result: Matrix = [
        [
            0
            for _ in range(
                rows
            )
        ]
        for _ in range(
            columns
        )
    ]

    for row in range(
        rows
    ):
        for column in range(
            columns
        ):
            result[
                column
            ][
                row
            ] = matrix[
                row
            ][
                column
            ]

    return result


def cache_oblivious_transpose(
    matrix: Sequence[Sequence[Real]],
    *,
    base_case: int = 16,
) -> Matrix:
    """Transpose a matrix using recursive rectangular subdivision."""
    rows, columns = _validate_matrix(
        matrix
    )

    if not isinstance(
        base_case,
        int,
    ):
        raise TypeError(
            "Base-case size must be an integer."
        )

    if base_case <= 0:
        raise ValueError(
            "Base-case size must be positive."
        )

    result: Matrix = [
        [
            0
            for _ in range(
                rows
            )
        ]
        for _ in range(
            columns
        )
    ]

    def transpose_range(
        row_start: int,
        row_end: int,
        column_start: int,
        column_end: int,
    ) -> None:
        row_size = (
            row_end
            - row_start
        )

        column_size = (
            column_end
            - column_start
        )

        if (
            row_size <= base_case
            and column_size <= base_case
        ):
            for row in range(
                row_start,
                row_end,
            ):
                for column in range(
                    column_start,
                    column_end,
                ):
                    result[
                        column
                    ][
                        row
                    ] = matrix[
                        row
                    ][
                        column
                    ]

            return

        if (
            row_size >= column_size
            and row_size > 1
        ):
            middle = (
                row_start
                + row_end
            ) // 2

            transpose_range(
                row_start,
                middle,
                column_start,
                column_end,
            )

            transpose_range(
                middle,
                row_end,
                column_start,
                column_end,
            )

            return

        if column_size > 1:
            middle = (
                column_start
                + column_end
            ) // 2

            transpose_range(
                row_start,
                row_end,
                column_start,
                middle,
            )

            transpose_range(
                row_start,
                row_end,
                middle,
                column_end,
            )

            return

        for row in range(
            row_start,
            row_end,
        ):
            for column in range(
                column_start,
                column_end,
            ):
                result[
                    column
                ][
                    row
                ] = matrix[
                    row
                ][
                    column
                ]

    transpose_range(
        0,
        rows,
        0,
        columns,
    )

    return result


def matrices_equal(
    first: Sequence[Sequence[Real]],
    second: Sequence[Sequence[Real]],
    *,
    tolerance: float = 1e-9,
) -> bool:
    """Return True when two numeric matrices are equal within tolerance."""
    try:
        first_rows, first_columns = _validate_matrix(
            first,
            name="First matrix",
        )

        second_rows, second_columns = _validate_matrix(
            second,
            name="Second matrix",
        )

    except (
        TypeError,
        ValueError,
    ):
        return False

    if (
        first_rows != second_rows
        or first_columns != second_columns
    ):
        return False

    for row in range(
        first_rows
    ):
        for column in range(
            first_columns
        ):
            if abs(
                first[
                    row
                ][
                    column
                ]
                - second[
                    row
                ][
                    column
                ]
            ) > tolerance:
                return False

    return True