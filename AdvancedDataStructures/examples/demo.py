"""Small demonstration of the Week 13 advanced data structures project."""

from AdvancedDataStructures.advds import (
    DNAIndex,
    PersistentVersionControl,
    RangeQueryEngine,
    WaveletTree,
)


def main() -> None:
    """Run a few examples from the project."""

    print("=== Range Query Engine ===")

    engine = RangeQueryEngine(
        [2, 1, 5, 3, 4]
    )

    print(
        "Initial:",
        engine.to_list(),
    )

    print(
        "Sum [1, 3]:",
        engine.range_sum(
            1,
            3,
        ),
    )

    version = engine.update(
        2,
        15,
    )

    print(
        "Current:",
        engine.to_list(),
    )

    print(
        "Version 0:",
        engine.historical_list(
            0
        ),
    )

    print(
        f"Version {version}:",
        engine.historical_list(
            version
        ),
    )

    print()
    print("=== Wavelet Tree ===")

    wavelet = WaveletTree(
        "GATTACA"
    )

    print(
        "Alphabet:",
        wavelet.alphabet,
    )

    print(
        "Counts:",
        wavelet.counts(),
    )

    print(
        "4th smallest:",
        wavelet.range_quantile(
            0,
            6,
            4,
        ),
    )

    print()
    print("=== DNA Index ===")

    dna = DNAIndex(
        "GATTACAGATTACA"
    )

    print(
        "DNA counts:",
        dna.counts(),
    )

    print(
        "G positions:",
        dna.positions(
            "G"
        ),
    )

    print(
        "GAT frequency:",
        dna.pattern_frequency(
            "GAT"
        ),
    )

    print()
    print("=== Persistent Version Control ===")

    vcs = PersistentVersionControl()

    first = vcs.commit(
        {
            "notes.txt": "first version",
            "code.py": "print(1)",
        },
        message="Add files",
    )

    second = vcs.commit(
        {
            "notes.txt": "second version",
            "code.py": None,
        },
        message="Update files",
    )

    print(
        f"Commit {first}:",
        vcs.checkout(
            first
        ),
    )

    print(
        f"Commit {second}:",
        vcs.checkout(
            second
        ),
    )

    print(
        "Diff:",
        vcs.diff(
            first,
            second,
        ),
    )


if __name__ == "__main__":
    main()