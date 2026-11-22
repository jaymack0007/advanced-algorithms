"""Tests for the Week 13 persistent version-control application."""

import pytest

from AdvancedDataStructures.advds.applications.version_control import (
    Commit,
    PersistentVersionControl,
)


def test_initial_repository():
    vcs = PersistentVersionControl()

    assert vcs.head == 0
    assert vcs.commit_count == 1
    assert vcs.checkout(0) == {}


def test_initial_commit_metadata():
    vcs = PersistentVersionControl()

    commit = vcs.commit_info(
        0
    )

    assert isinstance(
        commit,
        Commit,
    )

    assert commit.commit_id == 0
    assert commit.parent_id is None
    assert commit.tree_version == 0
    assert commit.message == "Initial commit"


def test_add_file():
    vcs = PersistentVersionControl()

    commit_id = vcs.commit(
        {
            "notes.txt": "hello"
        },
        message="Add notes",
    )

    assert commit_id == 1
    assert vcs.head == 1

    assert vcs.checkout(
        commit_id
    ) == {
        "notes.txt": "hello"
    }


def test_add_multiple_files():
    vcs = PersistentVersionControl()

    commit_id = vcs.commit(
        {
            "a.txt": "A",
            "b.txt": "B",
            "c.txt": "C",
        }
    )

    assert vcs.checkout(
        commit_id
    ) == {
        "a.txt": "A",
        "b.txt": "B",
        "c.txt": "C",
    }


def test_modify_file():
    vcs = PersistentVersionControl()

    first = vcs.commit(
        {
            "notes.txt": "first"
        }
    )

    second = vcs.commit(
        {
            "notes.txt": "second"
        }
    )

    assert vcs.get_file(
        "notes.txt",
        commit_id=first,
    ) == "first"

    assert vcs.get_file(
        "notes.txt",
        commit_id=second,
    ) == "second"


def test_delete_file():
    vcs = PersistentVersionControl()

    first = vcs.commit(
        {
            "notes.txt": "hello"
        }
    )

    second = vcs.commit(
        {
            "notes.txt": None
        }
    )

    assert vcs.get_file(
        "notes.txt",
        commit_id=first,
    ) == "hello"

    assert vcs.get_file(
        "notes.txt",
        commit_id=second,
    ) is None

    assert vcs.checkout(
        second
    ) == {}


def test_old_snapshot_remains_unchanged():
    vcs = PersistentVersionControl()

    first = vcs.commit(
        {
            "a.txt": "one",
            "b.txt": "two",
        }
    )

    second = vcs.commit(
        {
            "a.txt": "changed"
        }
    )

    third = vcs.commit(
        {
            "b.txt": None
        }
    )

    assert vcs.checkout(
        first
    ) == {
        "a.txt": "one",
        "b.txt": "two",
    }

    assert vcs.checkout(
        second
    ) == {
        "a.txt": "changed",
        "b.txt": "two",
    }

    assert vcs.checkout(
        third
    ) == {
        "a.txt": "changed",
    }


def test_branch_from_old_commit():
    vcs = PersistentVersionControl()

    first = vcs.commit(
        {
            "story.txt": "version one"
        }
    )

    second = vcs.commit(
        {
            "story.txt": "main branch"
        }
    )

    branch = vcs.commit(
        {
            "story.txt": "alternate branch",
            "branch.txt": "branch only",
        },
        base_commit=first,
        message="Branch from first",
    )

    assert vcs.checkout(
        second
    ) == {
        "story.txt": "main branch"
    }

    assert vcs.checkout(
        branch
    ) == {
        "story.txt": "alternate branch",
        "branch.txt": "branch only",
    }

    assert vcs.commit_info(
        branch
    ).parent_id == first


def test_head_moves_to_new_branch_commit():
    vcs = PersistentVersionControl()

    first = vcs.commit(
        {
            "file.txt": "one"
        }
    )

    vcs.commit(
        {
            "file.txt": "two"
        }
    )

    branch = vcs.commit(
        {
            "file.txt": "branch"
        },
        base_commit=first,
    )

    assert vcs.head == branch


def test_diff_modified_file():
    vcs = PersistentVersionControl()

    first = vcs.commit(
        {
            "a.txt": "old"
        }
    )

    second = vcs.commit(
        {
            "a.txt": "new"
        }
    )

    assert vcs.diff(
        first,
        second,
    ) == {
        "a.txt": (
            "old",
            "new",
        )
    }


def test_diff_added_and_deleted_files():
    vcs = PersistentVersionControl()

    first = vcs.commit(
        {
            "old.txt": "old"
        }
    )

    second = vcs.commit(
        {
            "old.txt": None,
            "new.txt": "new",
        }
    )

    assert vcs.diff(
        first,
        second,
    ) == {
        "old.txt": (
            "old",
            None,
        ),
        "new.txt": (
            None,
            "new",
        ),
    }


def test_diff_identical_commits():
    vcs = PersistentVersionControl()

    first = vcs.commit(
        {
            "a.txt": "same"
        }
    )

    assert vcs.diff(
        first,
        first,
    ) == {}


def test_get_missing_file():
    vcs = PersistentVersionControl()

    assert vcs.get_file(
        "missing.txt"
    ) is None


def test_list_files():
    vcs = PersistentVersionControl()

    commit_id = vcs.commit(
        {
            "z.txt": "Z",
            "a.txt": "A",
            "m.txt": "M",
        }
    )

    assert vcs.list_files(
        commit_id=commit_id
    ) == [
        "a.txt",
        "m.txt",
        "z.txt",
    ]


def test_commit_metadata():
    vcs = PersistentVersionControl()

    commit_id = vcs.commit(
        {
            "a.txt": "A",
            "b.txt": "B",
        },
        message="Add two files",
    )

    commit = vcs.commit_info(
        commit_id
    )

    assert commit.commit_id == commit_id
    assert commit.parent_id == 0
    assert commit.message == "Add two files"

    assert commit.changed_files == (
        "a.txt",
        "b.txt",
    )


def test_linear_log():
    vcs = PersistentVersionControl()

    vcs.commit(
        {
            "a.txt": "one"
        }
    )

    vcs.commit(
        {
            "a.txt": "two"
        }
    )

    vcs.commit(
        {
            "a.txt": "three"
        }
    )

    assert [
        commit.commit_id
        for commit in vcs.log()
    ] == [
        3,
        2,
        1,
        0,
    ]


def test_branch_log_follows_parent_chain():
    vcs = PersistentVersionControl()

    first = vcs.commit(
        {
            "a.txt": "one"
        }
    )

    vcs.commit(
        {
            "a.txt": "two"
        }
    )

    branch = vcs.commit(
        {
            "a.txt": "branch"
        },
        base_commit=first,
    )

    assert [
        commit.commit_id
        for commit in vcs.log(
            start_commit=branch
        )
    ] == [
        branch,
        first,
        0,
    ]


def test_history_graph():
    vcs = PersistentVersionControl()

    first = vcs.commit(
        {
            "a.txt": "one"
        }
    )

    second = vcs.commit(
        {
            "a.txt": "two"
        }
    )

    branch = vcs.commit(
        {
            "a.txt": "branch"
        },
        base_commit=first,
    )

    assert vcs.history_graph() == {
        0: None,
        first: 0,
        second: first,
        branch: first,
    }


def test_same_content_can_be_reused():
    vcs = PersistentVersionControl()

    first = vcs.commit(
        {
            "a.txt": "shared content"
        }
    )

    second = vcs.commit(
        {
            "b.txt": "shared content"
        }
    )

    assert vcs.checkout(
        first
    ) == {
        "a.txt": "shared content"
    }

    assert vcs.checkout(
        second
    ) == {
        "a.txt": "shared content",
        "b.txt": "shared content",
    }


def test_file_capacity():
    vcs = PersistentVersionControl(
        max_files=2
    )

    vcs.commit(
        {
            "a.txt": "A",
            "b.txt": "B",
        }
    )

    with pytest.raises(
        ValueError
    ):
        vcs.commit(
            {
                "c.txt": "C"
            }
        )


def test_existing_files_do_not_consume_new_slots():
    vcs = PersistentVersionControl(
        max_files=1
    )

    vcs.commit(
        {
            "a.txt": "one"
        }
    )

    vcs.commit(
        {
            "a.txt": "two"
        }
    )

    assert vcs.get_file(
        "a.txt"
    ) == "two"


def test_empty_change_commit():
    vcs = PersistentVersionControl()

    commit_id = vcs.commit(
        {},
        message="No changes",
    )

    assert commit_id == 1

    assert vcs.checkout(
        commit_id
    ) == {}

    assert vcs.commit_info(
        commit_id
    ).changed_files == ()


def test_invalid_max_files():
    with pytest.raises(
        ValueError
    ):
        PersistentVersionControl(
            max_files=0
        )

    with pytest.raises(
        TypeError
    ):
        PersistentVersionControl(
            max_files=1.5
        )


def test_invalid_changes_type():
    vcs = PersistentVersionControl()

    with pytest.raises(
        TypeError
    ):
        vcs.commit(
            [
                (
                    "a.txt",
                    "A",
                )
            ]
        )


def test_invalid_filename():
    vcs = PersistentVersionControl()

    with pytest.raises(
        ValueError
    ):
        vcs.commit(
            {
                "": "content"
            }
        )

    with pytest.raises(
        TypeError
    ):
        vcs.commit(
            {
                123: "content"
            }
        )


def test_invalid_content():
    vcs = PersistentVersionControl()

    with pytest.raises(
        TypeError
    ):
        vcs.commit(
            {
                "a.txt": 123
            }
        )


def test_invalid_commit_id():
    vcs = PersistentVersionControl()

    with pytest.raises(
        IndexError
    ):
        vcs.checkout(
            100
        )

    with pytest.raises(
        IndexError
    ):
        vcs.commit_info(
            -1
        )


def test_invalid_commit_message():
    vcs = PersistentVersionControl()

    with pytest.raises(
        TypeError
    ):
        vcs.commit(
            {
                "a.txt": "A"
            },
            message=123,
        )