"""Binary-tree layouts and simple cache-locality simulation."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable


def _validate_perfect_tree_size(
    node_count: int,
) -> int:
    """Return tree height for a perfect binary tree."""
    if not isinstance(
        node_count,
        int,
    ):
        raise TypeError(
            "Node count must be an integer."
        )

    if node_count <= 0:
        raise ValueError(
            "Node count must be positive."
        )

    power = (
        node_count
        + 1
    )

    if (
        power
        & (
            power - 1
        )
    ) != 0:
        raise ValueError(
            "vEB layout requires a perfect binary tree."
        )

    return (
        power.bit_length()
        - 1
    )


def heap_layout(
    node_count: int,
) -> list[int]:
    """Return ordinary array-heap layout."""
    if not isinstance(
        node_count,
        int,
    ):
        raise TypeError(
            "Node count must be an integer."
        )

    if node_count <= 0:
        raise ValueError(
            "Node count must be positive."
        )

    return list(
        range(
            node_count
        )
    )


def _descendants_at_depth(
    root: int,
    depth: int,
) -> list[int]:
    """Return heap-index descendants exactly depth levels below root."""
    nodes = [
        root
    ]

    for _ in range(
        depth
    ):
        next_nodes: list[int] = []

        for node in nodes:
            next_nodes.extend(
                [
                    2 * node + 1,
                    2 * node + 2,
                ]
            )

        nodes = next_nodes

    return nodes


def _veb_subtree(
    root: int,
    height: int,
) -> list[int]:
    """Recursively create vEB order for one perfect subtree."""
    if height == 1:
        return [
            root
        ]

    top_height = (
        height
        + 1
    ) // 2

    bottom_height = (
        height
        - top_height
    )

    layout = _veb_subtree(
        root,
        top_height,
    )

    if bottom_height == 0:
        return layout

    bottom_roots = _descendants_at_depth(
        root,
        top_height,
    )

    for bottom_root in bottom_roots:
        layout.extend(
            _veb_subtree(
                bottom_root,
                bottom_height,
            )
        )

    return layout


def van_emde_boas_layout(
    node_count: int,
) -> list[int]:
    """
    Return van Emde Boas layout for a perfect binary tree.

    Nodes are identified by their ordinary heap indices.
    """
    height = _validate_perfect_tree_size(
        node_count
    )

    layout = _veb_subtree(
        0,
        height,
    )

    if len(layout) != node_count:
        raise RuntimeError(
            "Unexpected vEB layout size."
        )

    return layout


def layout_positions(
    layout: Iterable[int],
) -> dict[int, int]:
    """Map each logical node index to its physical layout position."""
    values = list(
        layout
    )

    if not values:
        raise ValueError(
            "Layout cannot be empty."
        )

    if len(
        set(
            values
        )
    ) != len(
        values
    ):
        raise ValueError(
            "Layout cannot contain duplicate nodes."
        )

    return {
        node: position
        for position, node in enumerate(
            values
        )
    }


def root_to_node_path(
    node_count: int,
    target: int,
) -> list[int]:
    """Return logical heap indices along the root-to-target path."""
    if not isinstance(
        node_count,
        int,
    ):
        raise TypeError(
            "Node count must be an integer."
        )

    if node_count <= 0:
        raise ValueError(
            "Node count must be positive."
        )

    if not isinstance(
        target,
        int,
    ):
        raise TypeError(
            "Target node must be an integer."
        )

    if target < 0 or target >= node_count:
        raise IndexError(
            "Target node is outside the tree."
        )

    path: list[int] = []
    node = target

    while True:
        path.append(
            node
        )

        if node == 0:
            break

        node = (
            node - 1
        ) // 2

    path.reverse()

    return path


def leaf_indices(
    node_count: int,
) -> list[int]:
    """Return leaf indices for a perfect binary tree."""
    _validate_perfect_tree_size(
        node_count
    )

    first_leaf = (
        node_count
        // 2
    )

    return list(
        range(
            first_leaf,
            node_count,
        )
    )


def leaf_search_sequence(
    node_count: int,
) -> list[int]:
    """
    Return one access sequence containing root-to-leaf searches.

    Every leaf is searched from left to right.
    """
    sequence: list[int] = []

    for leaf in leaf_indices(
        node_count
    ):
        sequence.extend(
            root_to_node_path(
                node_count,
                leaf,
            )
        )

    return sequence


def simulate_cache_misses(
    access_sequence: Iterable[int],
    layout: Iterable[int],
    *,
    block_size: int = 4,
    cache_blocks: int = 8,
) -> int:
    """
    Simulate LRU cache misses for logical node accesses.

    block_size is measured in stored tree nodes.
    """
    if not isinstance(
        block_size,
        int,
    ):
        raise TypeError(
            "Block size must be an integer."
        )

    if not isinstance(
        cache_blocks,
        int,
    ):
        raise TypeError(
            "Cache capacity must be an integer."
        )

    if block_size <= 0:
        raise ValueError(
            "Block size must be positive."
        )

    if cache_blocks <= 0:
        raise ValueError(
            "Cache capacity must be positive."
        )

    positions = layout_positions(
        layout
    )

    cache: OrderedDict[
        int,
        None,
    ] = OrderedDict()

    misses = 0

    for node in access_sequence:
        if node not in positions:
            raise ValueError(
                "Access sequence contains a node not present in layout."
            )

        physical_position = positions[
            node
        ]

        block = (
            physical_position
            // block_size
        )

        if block in cache:
            cache.move_to_end(
                block
            )

        else:
            misses += 1

            cache[
                block
            ] = None

            if len(
                cache
            ) > cache_blocks:
                cache.popitem(
                    last=False
                )

    return misses


def cache_statistics(
    access_sequence: Iterable[int],
    layout: Iterable[int],
    *,
    block_size: int = 4,
    cache_blocks: int = 8,
) -> dict[str, float | int]:
    """Return access, hit, miss, and miss-rate statistics."""
    accesses = list(
        access_sequence
    )

    misses = simulate_cache_misses(
        accesses,
        layout,
        block_size=block_size,
        cache_blocks=cache_blocks,
    )

    hits = (
        len(
            accesses
        )
        - misses
    )

    miss_rate = (
        0.0
        if not accesses
        else (
            misses
            / len(
                accesses
            )
        )
    )

    return {
        "accesses": len(
            accesses
        ),
        "hits": hits,
        "misses": misses,
        "miss_rate": miss_rate,
    }


def compare_heap_and_veb(
    node_count: int,
    access_sequence: Iterable[int] | None = None,
    *,
    block_size: int = 4,
    cache_blocks: int = 8,
) -> dict[str, dict[str, float | int]]:
    """Compare simulated cache behavior of heap and vEB layouts."""
    _validate_perfect_tree_size(
        node_count
    )

    if access_sequence is None:
        accesses = leaf_search_sequence(
            node_count
        )

    else:
        accesses = list(
            access_sequence
        )

    return {
        "heap": cache_statistics(
            accesses,
            heap_layout(
                node_count
            ),
            block_size=block_size,
            cache_blocks=cache_blocks,
        ),
        "veb": cache_statistics(
            accesses,
            van_emde_boas_layout(
                node_count
            ),
            block_size=block_size,
            cache_blocks=cache_blocks,
        ),
    }