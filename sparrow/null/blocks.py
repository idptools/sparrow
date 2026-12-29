"""Cutting a sequence into blocks of ``k`` residues.

The block shuffle and the background k-mer model both build a null from
blocks, and both take ``k`` as one block size or several. With one size,
``k=3``, the sequence is cut into blocks of 3, and whatever is left over -
fewer than 3 residues - is one shorter block. With several, ``k=[2, 3]``, it is
cut into blocks of each size, with each size covering as close to an equal
share of the residues as whole blocks allow, and a shorter block only if no
mix of the sizes adds up to the length.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from sparrow.sparrow_exceptions import SparrowException

__all__ = ["check_block_sizes", "plan_blocks"]


def check_block_sizes(k: int | Sequence[int], name: str = "k", maximum: int | None = None) -> tuple[int, ...]:
    """The block sizes ``k`` names, checked.

    Parameters
    ----------
    k : int or sequence of int
        One block size, or several different ones.
    name : str, optional
        What the sizes are called in error messages. Default ``"k"``.
    maximum : int or None, optional
        The largest size allowed, or None for no limit. Default None.

    Returns
    -------
    tuple of int
        The sizes, smallest first.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If a size is not a positive integer or is larger than ``maximum``, no
        size is given, or a size is given twice.
    """
    if isinstance(k, (int, np.integer)):
        sizes = [k]
    elif isinstance(k, Iterable) and not isinstance(k, str):
        sizes = list(k)
    else:
        raise SparrowException(f"{name} must be a block size, or a list of them, not {k!r}")
    if not sizes:
        raise SparrowException(f"{name} must be a block size, or a list of them; an empty list was given")

    for size in sizes:
        # bool is an int, but a block of True residues is a mistake
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
            raise SparrowException(f"Each block size in {name} must be a positive integer, not {size!r}")
        if maximum is not None and size > maximum:
            raise SparrowException(f"Block sizes in {name} can be at most {maximum}, not {size}")

    if len(set(sizes)) != len(sizes):
        raise SparrowException(f"{name} names the same block size more than once: {sizes}")

    return tuple(sorted(int(size) for size in sizes))


def plan_blocks(length: int, block_sizes: tuple[int, ...]) -> list[int]:
    """The sizes of the blocks a sequence is cut into, in no particular order.

    Each size covers as close to an equal share of the residues as it can,
    with no residues left over if any mix of the sizes adds up to ``length``.
    Any that are left over make one shorter block, as when ``length`` is odd
    and the only size is 2.

    Parameters
    ----------
    length : int
        The number of residues, at least 1.
    block_sizes : tuple of int
        The sizes, smallest first, from :func:`check_block_sizes`.

    Returns
    -------
    list of int
        One size for each block, summing to ``length``: the largest blocks
        first, then any shorter block last.
    """
    smallest, larger = block_sizes[0], block_sizes[1:]
    share = length / len(block_sizes)

    # Every size but the smallest has close to the number of blocks nearest its
    # share, and the smallest takes whatever residues are left. Trying up to
    # (smallest - 1) blocks either side of the nearest lets those leftover
    # residues fall into any remainder modulo the smallest size, so the plan
    # with none left over is found whenever there is one. At least one either
    # side is tried, so that sizes that each round up can still fit together.
    reach = max(1, smallest - 1)

    # For each number of residues the larger sizes can cover between them, the
    # most even way to: how far each size is from its share, in all, and the
    # number of blocks of each. Sizes are added one at a time, keeping only the
    # best way to each number, so many sizes take little longer than a few.
    most_even: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
    for size in larger:
        nearest = round(share / size)
        with_this_size: dict[int, tuple[float, tuple[int, ...]]] = {}
        for used_before, (unevenness, counts) in most_even.items():
            for count in range(max(0, nearest - reach), nearest + reach + 1):
                used = used_before + count * size
                way = (unevenness + abs(count * size - share), (*counts, count))
                if used <= length and (used not in with_this_size or way < with_this_size[used]):
                    with_this_size[used] = way
        most_even = with_this_size

    # fewest residues left over first, then the most even shares
    plans = []
    for used, (unevenness, counts) in most_even.items():
        smallest_count, leftover = divmod(length - used, smallest)
        plans.append((leftover, unevenness + abs(smallest_count * smallest - share), (smallest_count, *counts)))
    leftover, _, best_counts = min(plans, key=lambda plan: (plan[0], plan[1], plan[2][1:]))

    plan = [size for size, count in reversed(list(zip(block_sizes, best_counts))) for _ in range(count)]
    if leftover > 0:
        plan.append(leftover)
    return plan
