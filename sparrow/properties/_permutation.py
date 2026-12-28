"""Exact mean and variance of patterning statistics under random permutation.

A patterning z-score asks how far a sequence's statistic sits from the values its
own shuffles would give. Shuffling many times estimates that null mean and
variance; the functions here compute them exactly, by averaging over every
arrangement of the same composition at once. Nothing is sampled, so there is no
seed and no Monte Carlo noise.

* :func:`iwd_moments` - the inverse-weighted distance
  (:func:`sparrow.properties.patterning.iwd`).
* :func:`window_moments` - the windowed asymmetry behind NARDINI's omega and pair
  features (:func:`sparrow.properties.patterning.window_delta`).

Both are checked against exhaustive enumeration of every arrangement of short
sequences in ``test_nardini.py`` and ``test_properties_patterning.py``.
"""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from functools import lru_cache
from math import comb, lcm

import numpy as np
from numpy.typing import NDArray

#: How many ``(composition, length, window)`` combinations :func:`window_moments`
#: remembers. The features of one sequence, and similar sequences in a batch, often
#: share one.
_MOMENT_CACHE_SIZE = 512

#: Residue counts of ``(group a, group b, everything else)``.
_Counts = tuple[int, int, int]


# =====================================================================
# inverse-weighted distance
# =====================================================================


def iwd_moments(length: int, marked_counts: NDArray[np.integer]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact null mean and variance of the inverse-weighted distance (IWD).

    With ``k`` marked positions, IWD is ``(2 / k) * S``, where ``S`` sums
    ``w_ij = 1 / |i - j|`` over the marked pairs. The null places the ``k`` marks
    uniformly at random. Each weight is split into an overall mean, one effect per
    position and a residual, ``w_ij = m + v_i + v_j + r_ij``, with the ``v_i``
    summing to zero and the ``r_ij`` summing to zero at every position. The position
    and residual parts of ``S`` are then uncorrelated, so their variances add.

    Parameters
    ----------
    length : int
        Sequence length, in residues. Must be at least 2.
    marked_counts : numpy.ndarray
        Number of marked (target) residues, one entry per result wanted, each
        between 0 and ``length``.

    Returns
    -------
    tuple of numpy.ndarray
        ``(mean, variance)``, each the shape of ``marked_counts``. The variance is
        exactly 0 where IWD cannot vary: fewer than two marks, or every position
        marked.
    """
    assert length >= 2, f"IWD moments need at least two residues, got {length}"

    distances = np.arange(1, length, dtype=float)
    inverse_distances = 1 / distances
    pairs_at_distance = length - distances
    mean_weight = (pairs_at_distance @ inverse_distances) / comb(length, 2)

    mean = np.maximum(marked_counts - 1, 0) * mean_weight
    variance = np.zeros_like(mean)
    if length == 2:
        return mean, variance

    # the weights at position i sum to H(i) + H(length - 1 - i), H being the harmonic
    # numbers, which gives each position's effect v_i
    harmonic_numbers = np.r_[0, np.cumsum(inverse_distances)]
    position_effects = (harmonic_numbers + harmonic_numbers[::-1] - (length - 1) * mean_weight) / (length - 2)
    position_sum_of_squares = position_effects @ position_effects

    can_vary = (marked_counts >= 2) & (marked_counts < length)
    marked = marked_counts[can_vary].astype(float)
    unmarked = length - marked

    # each marked position sits in (marked - 1) marked pairs, hence the square
    pair_sum_variance = (marked - 1) ** 2 * marked * unmarked / (length * (length - 1)) * position_sum_of_squares
    if length >= 4:
        # the residuals vanish for three positions, and need four to vary
        residual_sum_of_squares = (
            pairs_at_distance @ ((inverse_distances - mean_weight) ** 2) - (length - 2) * position_sum_of_squares
        )
        pair_sum_variance += (
            marked * (marked - 1) * unmarked * (unmarked - 1) * residual_sum_of_squares / (24 * comb(length, 4))
        )

    variance[can_vary] = (2 / marked) ** 2 * pair_sum_variance
    return mean, variance


# =====================================================================
# windowed asymmetry
# =====================================================================


def _region_draws(available: _Counts, size: int) -> Iterator[tuple[int, int, _Counts, int]]:
    """Every way of filling ``size`` positions from the residues available.

    Parameters
    ----------
    available : tuple of int
        Residues left to draw from, as ``(group a, group b, everything else)``.
    size : int
        Number of positions to fill.

    Yields
    ------
    tuple
        ``(drawn_a, drawn_b, remaining, num_ways)``: how many of each group were
        drawn, the counts left over, and how many choices of residues give that
        draw.
    """
    available_a, available_b, available_other = available
    for drawn_a in range(max(0, size - available_b - available_other), min(available_a, size) + 1):
        for drawn_b in range(max(0, size - drawn_a - available_other), min(available_b, size - drawn_a) + 1):
            drawn_other = size - drawn_a - drawn_b
            remaining = (available_a - drawn_a, available_b - drawn_b, available_other - drawn_other)
            num_ways = comb(available_a, drawn_a) * comb(available_b, drawn_b) * comb(available_other, drawn_other)
            yield drawn_a, drawn_b, remaining, num_ways


def _integer_window_scores(counts: _Counts, window_size: int) -> tuple[dict[tuple[int, int], int], int]:
    """Squared deviation of a window's asymmetry, for every possible window content.

    Parameters
    ----------
    counts : tuple of int
        Whole-sequence counts of ``(group a, group b, everything else)``.
    window_size : int
        Window width, in residues.

    Returns
    -------
    tuple
        ``(scores, scale)``. ``scores`` maps a window's ``(count a, count b)`` onto
        ``(scale * (window asymmetry - sequence asymmetry))**2``, where ``scale`` is
        the integer that makes every score a whole number.
    """
    count_a, count_b, _ = counts
    length = sum(counts)
    in_either = count_a + count_b
    sequence_asymmetry = Fraction((count_a - count_b) ** 2, length * in_either) if in_either else Fraction(0)

    # Whole numbers keep the variance exact: a statistic that cannot vary then has a
    # variance of exactly zero, rather than a rounding error to be divided by.
    scale = lcm(sequence_asymmetry.denominator, window_size * lcm(*range(1, window_size + 1)))
    scaled_sequence_asymmetry = int(scale * sequence_asymmetry)

    scores = {}
    for window_a, window_b, _, _ in _region_draws(counts, window_size):
        scaled_window_asymmetry = 0
        if window_a + window_b:
            scaled_window_asymmetry = (window_a - window_b) ** 2 * (scale // (window_size * (window_a + window_b)))
        scores[window_a, window_b] = (scaled_window_asymmetry - scaled_sequence_asymmetry) ** 2
    return scores, scale


def _score_product_sum(counts: _Counts, scores: dict[tuple[int, int], int], shared: int, exclusive: int) -> int:
    """Sum of the product of two windows' scores, over every way of filling them.

    The two windows overlap in ``shared`` positions and each has ``exclusive``
    positions of its own. The three regions are filled in turn from the residues the
    earlier ones left behind.

    Parameters
    ----------
    counts : tuple of int
        Whole-sequence counts of ``(group a, group b, everything else)``.
    scores : dict
        Window scores, from :func:`_integer_window_scores`.
    shared, exclusive : int
        Sizes of the overlap and of each window's own part, in residues.

    Returns
    -------
    int
        The sum, each term weighted by the number of ways of drawing it.
    """
    total = 0
    for shared_a, shared_b, after_shared, shared_ways in _region_draws(counts, shared):
        for left_a, left_b, after_left, left_ways in _region_draws(after_shared, exclusive):
            right_sum = sum(
                right_ways * scores[shared_a + right_a, shared_b + right_b]
                for right_a, right_b, _, right_ways in _region_draws(after_left, exclusive)
            )
            total += shared_ways * left_ways * scores[shared_a + left_a, shared_b + left_b] * right_sum
    return total


def _num_window_pairs(num_windows: int, window_size: int, shared: int) -> int:
    """Number of ordered pairs of windows that overlap in exactly ``shared`` positions.

    Parameters
    ----------
    num_windows : int
        Number of complete windows in the sequence.
    window_size : int
        Window width, in residues.
    shared : int
        Overlap, from 0 (disjoint) to ``window_size`` (a window with itself).

    Returns
    -------
    int
    """
    if shared == 0:
        return (num_windows - window_size) * (num_windows - window_size + 1)
    if shared == window_size:
        return num_windows
    offset = window_size - shared
    return 2 * (num_windows - offset)


@lru_cache(maxsize=_MOMENT_CACHE_SIZE)
def window_moments(count_a: int, count_b: int, length: int, window_size: int) -> tuple[float, float]:
    """Exact null mean and variance of the windowed asymmetry between two groups.

    The statistic is delta, the mean over the ``length - window_size + 1`` complete
    windows of the squared difference between the window's asymmetry and the whole
    sequence's. The null is every arrangement of the same residues, equally likely.

    The mean needs only one window, since every window has the same distribution of
    contents. The variance needs the average product of two windows' scores, which
    depends only on how many positions they share, so the pairs are grouped by their
    overlap. The cost therefore grows with the window size but barely with the
    sequence length. The arithmetic is in integers and fractions until the end.

    Parameters
    ----------
    count_a, count_b : int
        Residues in each group. The statistic is symmetric in the two, so callers can
        pass them in sorted order to share cached results.
    length : int
        Sequence length, in residues.
    window_size : int
        Window width, in residues.

    Returns
    -------
    tuple of float
        ``(mean, variance)``. The variance is exactly 0 if the statistic cannot vary.
    """
    assert 1 <= window_size <= length, f"window of {window_size} does not fit a sequence of {length}"
    assert min(count_a, count_b) >= 0 and count_a + count_b <= length, "group counts exceed the sequence length"

    counts = (count_a, count_b, length - count_a - count_b)
    num_windows = length - window_size + 1
    scores, scale = _integer_window_scores(counts, window_size)

    score_sum = sum(num_ways * scores[a, b] for a, b, _, num_ways in _region_draws(counts, window_size))
    mean_score = Fraction(score_sum, comb(length, window_size))

    mean_product_sum = Fraction(0)
    for shared in range(max(0, 2 * window_size - length), window_size + 1):
        exclusive = window_size - shared
        num_draws = comb(length, shared) * comb(length - shared, exclusive) * comb(length - window_size, exclusive)
        num_pairs = _num_window_pairs(num_windows, window_size, shared)
        mean_product_sum += Fraction(num_pairs * _score_product_sum(counts, scores, shared, exclusive), num_draws)

    variance = mean_product_sum / num_windows**2 - mean_score**2
    return float(mean_score / scale**2), float(variance / scale**4)
