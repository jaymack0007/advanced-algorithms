"""Tiny Git-like version-control system using persistent trees."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..trees.persistent_tree import PersistentSegmentTree


@dataclass(frozen=True, slots=True)
class Commit:
    """Metadata for one version-control commit."""

    commit_id: int
    parent_id: int | None
    tree_version: int
    message: str
    changed_files: tuple[str, ...]


class PersistentVersionControl:
    """
    Small version-control prototype backed by a persistent segment tree.

    Each filename receives a stable numeric slot. The persistent tree stores
    content IDs in those slots. Old tree versions remain available, allowing
    previous commits to be reconstructed without copying full snapshots.
    """

    def __init__(
        self,
        *,
        max_files: int = 128,
    ) -> None:
        if not isinstance(
            max_files,
            int,
        ):
            raise TypeError(
                "Maximum file count must be an integer."
            )

        if max_files <= 0:
            raise ValueError(
                "Maximum file count must be positive."
            )

        self._max_files = max_files

        self._tree = PersistentSegmentTree(
            [0] * max_files
        )

        self._file_slots: dict[
            str,
            int,
        ] = {}

        self._next_slot = 0

        self._content_to_id: dict[
            str,
            int,
        ] = {}

        self._id_to_content: dict[
            int,
            str,
        ] = {}

        self._next_content_id = 1

        initial_commit = Commit(
            commit_id=0,
            parent_id=None,
            tree_version=0,
            message="Initial commit",
            changed_files=(),
        )

        self._commits: list[
            Commit
        ] = [
            initial_commit
        ]

        self._head = 0

    @property
    def head(
        self,
    ) -> int:
        """Return the current HEAD commit ID."""
        return self._head

    @property
    def commit_count(
        self,
    ) -> int:
        """Return the total number of commits."""
        return len(
            self._commits
        )

    @property
    def max_files(
        self,
    ) -> int:
        """Return the file-slot capacity."""
        return self._max_files

    def _validate_commit(
        self,
        commit_id: int,
    ) -> None:
        """Validate one commit ID."""
        if not isinstance(
            commit_id,
            int,
        ):
            raise TypeError(
                "Commit ID must be an integer."
            )

        if (
            commit_id < 0
            or commit_id >= len(
                self._commits
            )
        ):
            raise IndexError(
                "Commit does not exist."
            )

    def _validate_filename(
        self,
        filename: str,
    ) -> None:
        """Validate one filename."""
        if not isinstance(
            filename,
            str,
        ):
            raise TypeError(
                "Filename must be a string."
            )

        if not filename.strip():
            raise ValueError(
                "Filename cannot be empty."
            )

    def _content_id(
        self,
        content: str,
    ) -> int:
        """Return a reusable numeric ID for file content."""
        existing = self._content_to_id.get(
            content
        )

        if existing is not None:
            return existing

        content_id = self._next_content_id

        self._next_content_id += 1

        self._content_to_id[
            content
        ] = content_id

        self._id_to_content[
            content_id
        ] = content

        return content_id

    def _ensure_file_slots(
        self,
        filenames: list[str],
    ) -> None:
        """Assign stable slots to newly seen filenames."""
        new_files = [
            filename
            for filename in filenames
            if filename not in self._file_slots
        ]

        if (
            self._next_slot
            + len(
                new_files
            )
            > self._max_files
        ):
            raise ValueError(
                "Version-control file capacity has been reached."
            )

        for filename in new_files:
            self._file_slots[
                filename
            ] = self._next_slot

            self._next_slot += 1

    def commit(
        self,
        changes: Mapping[
            str,
            str | None,
        ],
        *,
        message: str = "",
        base_commit: int | None = None,
    ) -> int:
        """
        Create a commit containing file changes.

        A string stores/replaces file content.
        None represents deletion.

        base_commit may be used to branch from an older commit.
        """
        if not isinstance(
            changes,
            Mapping,
        ):
            raise TypeError(
                "Changes must be a mapping."
            )

        if not isinstance(
            message,
            str,
        ):
            raise TypeError(
                "Commit message must be a string."
            )

        if base_commit is None:
            base_commit = self._head

        self._validate_commit(
            base_commit
        )

        filenames = list(
            changes.keys()
        )

        for filename in filenames:
            self._validate_filename(
                filename
            )

            content = changes[
                filename
            ]

            if (
                content is not None
                and not isinstance(
                    content,
                    str,
                )
            ):
                raise TypeError(
                    "File content must be a string or None."
                )

        self._ensure_file_slots(
            filenames
        )

        base_tree_version = self._commits[
            base_commit
        ].tree_version

        current_tree_version = base_tree_version

        for filename, content in changes.items():
            slot = self._file_slots[
                filename
            ]

            if content is None:
                content_id = 0
            else:
                content_id = self._content_id(
                    content
                )

            current_tree_version = self._tree.update(
                slot,
                content_id,
                base_version=current_tree_version,
            )

        commit_id = len(
            self._commits
        )

        new_commit = Commit(
            commit_id=commit_id,
            parent_id=base_commit,
            tree_version=current_tree_version,
            message=message,
            changed_files=tuple(
                filenames
            ),
        )

        self._commits.append(
            new_commit
        )

        self._head = commit_id

        return commit_id

    def commit_info(
        self,
        commit_id: int,
    ) -> Commit:
        """Return metadata for one commit."""
        self._validate_commit(
            commit_id
        )

        return self._commits[
            commit_id
        ]

    def checkout(
        self,
        commit_id: int,
    ) -> dict[str, str]:
        """Return the complete file snapshot for one commit."""
        self._validate_commit(
            commit_id
        )

        tree_version = self._commits[
            commit_id
        ].tree_version

        snapshot: dict[
            str,
            str,
        ] = {}

        for filename, slot in self._file_slots.items():
            content_id = int(
                self._tree.get(
                    slot,
                    version=tree_version,
                )
            )

            if content_id != 0:
                snapshot[
                    filename
                ] = self._id_to_content[
                    content_id
                ]

        return snapshot

    def get_file(
        self,
        filename: str,
        *,
        commit_id: int | None = None,
    ) -> str | None:
        """Return file content from one commit, or None when absent."""
        self._validate_filename(
            filename
        )

        if commit_id is None:
            commit_id = self._head

        self._validate_commit(
            commit_id
        )

        if filename not in self._file_slots:
            return None

        slot = self._file_slots[
            filename
        ]

        tree_version = self._commits[
            commit_id
        ].tree_version

        content_id = int(
            self._tree.get(
                slot,
                version=tree_version,
            )
        )

        if content_id == 0:
            return None

        return self._id_to_content[
            content_id
        ]

    def list_files(
        self,
        *,
        commit_id: int | None = None,
    ) -> list[str]:
        """Return sorted filenames present in one commit."""
        if commit_id is None:
            commit_id = self._head

        return sorted(
            self.checkout(
                commit_id
            )
        )

    def diff(
        self,
        older_commit: int,
        newer_commit: int,
    ) -> dict[
        str,
        tuple[
            str | None,
            str | None,
        ],
    ]:
        """
        Return files that differ between two commits.

        Values are (older_content, newer_content).
        """
        self._validate_commit(
            older_commit
        )

        self._validate_commit(
            newer_commit
        )

        differences: dict[
            str,
            tuple[
                str | None,
                str | None,
            ],
        ] = {}

        older_version = self._commits[
            older_commit
        ].tree_version

        newer_version = self._commits[
            newer_commit
        ].tree_version

        for filename, slot in self._file_slots.items():
            older_id = int(
                self._tree.get(
                    slot,
                    version=older_version,
                )
            )

            newer_id = int(
                self._tree.get(
                    slot,
                    version=newer_version,
                )
            )

            if older_id == newer_id:
                continue

            older_content = (
                None
                if older_id == 0
                else self._id_to_content[
                    older_id
                ]
            )

            newer_content = (
                None
                if newer_id == 0
                else self._id_to_content[
                    newer_id
                ]
            )

            differences[
                filename
            ] = (
                older_content,
                newer_content,
            )

        return differences

    def log(
        self,
        *,
        start_commit: int | None = None,
    ) -> list[Commit]:
        """Return commit history from a commit back through its parents."""
        if start_commit is None:
            start_commit = self._head

        self._validate_commit(
            start_commit
        )

        history: list[
            Commit
        ] = []

        current: int | None = start_commit

        while current is not None:
            commit = self._commits[
                current
            ]

            history.append(
                commit
            )

            current = commit.parent_id

        return history

    def history_graph(
        self,
    ) -> dict[int, int | None]:
        """Return a simple commit-to-parent graph."""
        return {
            commit.commit_id: commit.parent_id
            for commit in self._commits
        }