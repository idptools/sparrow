"""Population moments under uniform permutations of a fixed composition."""

from fractions import Fraction
from functools import lru_cache
from math import comb, lcm

import numpy as np


def iwd_moments(length, marked):
    """Mean and variance of ordinary IWD for each target count at one length."""
    distances = np.arange(1, length, dtype=float)
    weights = 1 / distances
    multiplicities = length - distances
    mean_edge = (multiplicities @ weights) / comb(length, 2)
    mean = np.maximum(marked - 1, 0) * mean_edge
    variance = np.zeros_like(mean)
    if length == 2:
        return mean, variance

    # Split edge weights into their mean, two vertex effects and a residual
    # with zero incident sums. The two random contributions are orthogonal.
    harmonics = np.r_[0, np.cumsum(weights)]
    vertex = (harmonics + harmonics[::-1] - (length - 1) * mean_edge) / (length - 2)
    vertex_norm = vertex @ vertex
    variable = (marked >= 2) & (marked < length)
    k = marked[variable].astype(float)
    unmarked = length - k
    spread = (k - 1) ** 2 * k * unmarked / (length * (length - 1)) * vertex_norm
    if length >= 4:
        residual = multiplicities @ ((weights - mean_edge) ** 2) - (length - 2) * vertex_norm
        spread += k * (k - 1) * unmarked * (unmarked - 1) * residual / (24 * comb(length, 4))
    variance[variable] = (2 / k) ** 2 * spread
    return mean, variance


def _draw(counts, size):
    """Feasible class counts in a region and the number of ways to choose them."""
    a, b, c = counts
    for i in range(max(0, size - b - c), min(a, size) + 1):
        for j in range(max(0, size - i - c), min(b, size - i) + 1):
            k = size - i - j
            yield i, j, (a - i, b - j, c - k), comb(a, i) * comb(b, j) * comb(c, k)


@lru_cache(maxsize=512)
def window_moments(a, b, length, width):
    """Mean and variance of Sparrow's complete-window NARDINI asymmetry."""
    counts = a, b, length - a - b
    windows = length - width + 1
    whole = Fraction((a - b) ** 2, length * (a + b)) if a + b else Fraction(0)
    # Scale every score to integers before subtracting E[D]^2. Constant
    # statistics then have exactly zero variance even at nonzero means.
    unit = lcm(whole.denominator, width * lcm(*range(1, width + 1)))
    reference = int(unit * whole)
    scores = {}
    first = 0
    for i, j, _, ways in _draw(counts, width):
        local = (i - j) ** 2 * (unit // (width * (i + j))) if i + j else 0
        scores[i, j] = (local - reference) ** 2
        first += ways * scores[i, j]
    mean = Fraction(first, comb(length, width))

    second = Fraction(0)
    for shared in range(max(0, 2 * width - length), width + 1):
        exclusive = width - shared
        if shared == 0:
            pairs = (windows - width) * (windows - width + 1)
        else:
            pairs = windows if exclusive == 0 else 2 * (windows - exclusive)
        # Sample shared, left-only and right-only sites without replacement.
        joint = 0
        for i, j, remaining, ways in _draw(counts, shared):
            for p, q, rest, left_ways in _draw(remaining, exclusive):
                right = sum(n * scores[i + x, j + y] for x, y, _, n in _draw(rest, exclusive))
                joint += ways * left_ways * scores[i + p, j + q] * right
        draws = comb(length, shared) * comb(length - shared, exclusive) * comb(length - width, exclusive)
        second += Fraction(pairs * joint, draws)
    return float(mean / unit**2), float((second / windows**2 - mean**2) / unit**4)
