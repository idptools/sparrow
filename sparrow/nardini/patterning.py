"""NARDINI patterning asymmetries and permutation z-scores.

This module implements the patterning half of NARDINI: for each residue type and
each pair of types, quantify how unevenly that type (or pair) is distributed
along the sequence, then convert the value into a z-score against the
distribution obtained from randomly scrambled versions of the *same* sequence.

Because scrambling preserves composition exactly, the z-score isolates
*patterning* from composition: a large positive z-score means the residues of
that type are more segregated (blockier) than composition alone would predict,
and a large negative z-score means they are more evenly interspersed.

What is z-scored is **delta**: the mean squared deviation of the per-window
asymmetry from the whole-sequence asymmetry, unnormalized. Dividing it by
``delta_max`` first, to get Das & Pappu's kappa, would not change the z-score: the
divisor depends only on composition, and every scramble shares the sequence's
composition, so it cancels. See :ref:`nardini-delta-vs-kappa`.

The two underlying statistics, both evaluated over sliding windows ("blobs") of
``blob_size`` residues:

* **omega** (diagonal features) - asymmetry of one type against all other
  residues::

      sigma_all    = (f - (1 - f))^2
      sigma_window = (c/b - (1 - c/b))^2
      omega        = mean over windows of (sigma_window - sigma_all)^2

  where ``f`` is the type's whole-sequence fraction, ``c`` its count in a window
  and ``b`` the window size.

* **kappa** (off-diagonal features) - asymmetry between two types::

      sigma_all    = (f1 - f2)^2 / (f1 + f2)
      sigma_window = (c1/b - c2/b)^2 / (c1/b + c2/b)      [0 if c1 + c2 == 0]
      kappa        = mean over windows of (sigma_window - sigma_all)^2

The windows are the ``n - b + 1`` complete windows of ``b`` consecutive residues
in a sequence of length ``n``, as in Das & Pappu's kappa and in the NARDINI+
notebooks (Ruff et al. 2026). The ``nardini`` package (v1.1.1, ``core.py``) loops
one step further, to ``n - b + 2``, which adds a window holding only the last
``b - 1`` residues but still divides its counts by ``b``. That window is an
off-by-one rather than a modelling choice - its fractions are understated by
construction - so sparrow does not reproduce it.

It matters for GIN because the published GIN vectors were computed with that
extra window: they agree with an ``n - b + 2`` recomputation to within Monte Carlo
noise, and not with ``n - b + 1``. sparrow therefore ships GIN centroids refit to
the complete windows, one set for each null method below - see
:mod:`sparrow.nardini.gin`.

A feature is only evaluated when the type is abundant enough to be meaningful:
the whole-sequence fraction must *exceed* ``min_fraction`` (both fractions must,
for a pair). Features that fail this test are reported as a raw value of 0.0 and
a z-score of 0.0.

The null mean and variance each value is z-scored against come from one of two
null methods, chosen with ``null_method``:

* ``'analytical'`` (the default) computes them in closed form, over every
  arrangement of the sequence's composition at once
  (``sparrow.properties._permutation``). It needs no scrambles and no seed.
* ``'scramble'`` draws ``num_scrambles`` random shuffles and fits a three-parameter
  gamma distribution (shape, location, scale) to them by maximum likelihood, exactly
  as the reference implementation does. The z-score uses the *fitted* mean and
  variance rather than the sample moments.

The raw values are the same either way. For IDR-like sequences of 30 residues or more
the z-scores agree to about the Monte Carlo noise of the scrambles. They can differ by
much more for sequences of about 15 residues or fewer, and for ones made almost
entirely of one or two residues, because there the statistic takes only a few distinct
values and a gamma distribution describes them poorly. The analytical z-scores are the
exact ones. See :ref:`nardini-null-methods`.

Implementation note
-------------------
The residue groupings are exact partitions of the 20 amino acids, so a sequence
reduces to an array of integer type labels. Scrambling is then a permutation of
that label array, and all window counts for all types follow from one cumulative
sum. This makes the calculation tens of times faster than the loop-based
reference implementation, while agreeing with it to rounding error, which matters
because the published protocol uses 100,000 scrambles per sequence.

Omega and the pair features are both Das & Pappu's delta, computed from the
window counts by :func:`sparrow.properties.patterning.window_delta` - the same
function behind ``kappa_x``, ``delta`` and ``patterning_percentile``. The
``'iwd'`` backend also scores a whole block of scrambles per call, so the two
backends cost about the same when scrambling.

Whatever the backend, the observed sequence is scored as a block of one by the
same function that scores its scrambles, so the value and its null distribution
cannot drift apart.
"""

import numpy as np
from scipy import stats

from sparrow.nardini.groups import (
    DEFAULT_TYPESET,
    resolve_typeset,
    patterning_feature_names,
    typeset_label,
)
from sparrow.properties import encoding
from sparrow.properties._permutation import iwd_moments, window_moments
from sparrow.properties.patterning import asymmetry, iwd_from_masks, window_delta
from sparrow.properties.windows import label_window_counts
from sparrow.sparrow_exceptions import SparrowException

__all__ = [
    "DEFAULT_BLOB_SIZE",
    "DEFAULT_MIN_FRACTION",
    "DEFAULT_NUM_SCRAMBLES",
    "DEFAULT_BACKEND",
    "PATTERNING_BACKENDS",
    "NULL_METHODS",
    "resolve_backend",
    "resolve_null_method",
    "check_blob_size",
    "recorded_settings",
    "encode_types",
    "type_fractions",
    "patterning_values",
    "patterning_zscores",
]

#: The patterning statistic used unless another is requested.
DEFAULT_BACKEND = "nardini"

#: Available patterning backends - what the features measure - mapped to a one-line
#: summary. :ref:`nardini-backends` compares them.
#:
#: * ``'nardini'`` - the published NARDINI omega/kappa window asymmetry: how unevenly
#:   a type is spread over windows of ``blob_size`` residues or, for a pair, how
#:   segregated the two types are from each other. This is the only backend whose
#:   z-scores live in the space the bundled GIN centroids were defined in, so it is
#:   required for GIN cluster assignment.
#: * ``'iwd'`` - sparrow's inverse-weighted distance: how close together the residues
#:   of a type are. For a pair, the two types are pooled into one group, so it does not
#:   say whether they are segregated from each other. It has no window, and ignores
#:   ``blob_size``.
PATTERNING_BACKENDS = {
    "nardini": "published NARDINI omega/kappa window asymmetry (required for GIN)",
    "iwd": "sparrow inverse-weighted distance (window-size independent)",
}

#: Ways of finding the null mean and variance, mapped to a one-line summary. Either
#: works with either backend, and the null is the same: every order of the sequence's
#: own residues, equally likely. :ref:`nardini-null-methods` compares them.
#:
#: * ``'analytical'`` - calculated exactly. It takes no ``num_scrambles``, and a
#:   ``seed`` does nothing.
#: * ``'scramble'`` - estimated from ``num_scrambles`` random shuffles, as the original
#:   NARDINI does. Pass a ``seed`` to get the same answer twice.
NULL_METHODS = {
    "analytical": "exact moments over every arrangement of the composition",
    "scramble": "moments of a gamma distribution fitted to random scrambles",
}


def resolve_null_method(null_method=None, num_scrambles=None):
    """Work out which null method a set of options asks for, and check they agree.

    Scrambles have to be asked for by name. ``num_scrambles`` without
    ``null_method='scramble'`` is refused rather than taken as a request for them, so
    the null method never changes without the caller saying so.

    Parameters
    ----------
    null_method : {'analytical', 'scramble'}, optional
        The method asked for. Default None, which is ``'analytical'``.
    num_scrambles : int, optional
        The number of scrambles asked for, or None if it was left to the default.

    Returns
    -------
    str
        ``'analytical'`` or ``'scramble'``.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If ``null_method`` is not recognized, if ``num_scrambles`` is given for the
        analytical null (asked for or by default), or if it is less than 1.

    Examples
    --------
    >>> resolve_null_method()
    'analytical'
    >>> resolve_null_method("scramble", num_scrambles=10000)
    'scramble'
    """
    if null_method is None:
        null_method = "analytical"

    if null_method not in NULL_METHODS:
        raise SparrowException(f"Unknown null_method '{null_method}'. Must be one of {sorted(NULL_METHODS)}.")
    if null_method == "analytical" and num_scrambles is not None:
        raise SparrowException(
            "num_scrambles requires null_method='scramble'. Pass both to use scrambles, or leave "
            "num_scrambles out to use the analytical null, which is the default."
        )
    if num_scrambles is not None and num_scrambles < 1:
        raise SparrowException(f"num_scrambles must be >= 1 (got {num_scrambles})")
    return null_method


def resolve_backend(backend):
    """Normalize a patterning backend name.

    Case and surrounding whitespace are ignored, so ``' IWD '`` resolves to
    ``'iwd'``.

    Parameters
    ----------
    backend : str
        Backend name.

    Returns
    -------
    str
        The canonical backend name.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If the name is not recognized.
    """
    key = str(backend).strip().lower()

    if key not in PATTERNING_BACKENDS:
        raise SparrowException(
            f"Unknown patterning backend '{backend}'. Must be one of {sorted(PATTERNING_BACKENDS)}."
        )
    return key


def check_blob_size(blob_size, backend):
    """Check that a window size can be used, for a backend that has windows.

    Parameters
    ----------
    blob_size : int
        Sliding-window size, in residues.
    backend : str
        Canonical backend name. ``'iwd'`` has no window, so it accepts anything.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If ``backend`` is ``'nardini'`` and ``blob_size`` is below 2.
    """
    if backend == "nardini" and blob_size < 2:
        raise SparrowException(f"blob_size must be >= 2 (got {blob_size})")


def recorded_settings(backend, typeset, blob_size, min_fraction):
    """The settings that decide what each patterning feature means, as plain values.

    Kept on a :class:`~sparrow.nardini.vectors.NardiniResult` and on a
    :class:`~sparrow.nardini.gin.GINReference`, so that vectors are only compared
    with centroids that were built the same way.

    Parameters
    ----------
    backend : str
        Canonical backend name.
    typeset : {'8', '9'} or dict
        Residue grouping, see :func:`sparrow.nardini.groups.resolve_typeset`.
    blob_size : int
        Sliding-window size, in residues.
    min_fraction : float
        Abundance threshold for evaluating a feature.

    Returns
    -------
    dict
        ``'typeset'`` (a :func:`~sparrow.nardini.groups.typeset_label`),
        ``'min_fraction'`` and, for a backend that has windows, ``'blob_size'``.
    """
    settings = {"typeset": typeset_label(typeset), "min_fraction": float(min_fraction)}
    if backend == "nardini":
        settings["blob_size"] = int(blob_size)
    return settings


#: Sliding-window ("blob") size used for the asymmetry calculations.
DEFAULT_BLOB_SIZE = 5

#: A type must exceed this whole-sequence fraction for its features to be scored.
DEFAULT_MIN_FRACTION = 0.10

#: Number of scrambles used to build the null distribution. The NARDINI paper
#: uses 100,000; the NARDINI+ notebook offers 1,000 / 10,000 / 100,000 and
#: defaults to 10,000, which is a reasonable speed/precision compromise.
DEFAULT_NUM_SCRAMBLES = 10000

# scrambles are processed in blocks so that memory stays bounded regardless of
# num_scrambles while still getting the benefit of vectorization
_SCRAMBLE_BLOCK = 512


def encode_types(sequence, typeset=DEFAULT_TYPESET):
    """Encode a sequence as an array of integer residue-type labels.

    Parameters
    ----------
    sequence : str
        Amino acid sequence (upper case, standard residues only).
    typeset : {'8', '9'} or dict, optional
        Residue grouping, see :func:`sparrow.nardini.groups.resolve_typeset`.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(len(sequence),)`` and dtype ``int8`` where each element
        is the index of that residue's type within the grouping.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If the sequence contains anything other than the 20 standard amino acids
        (see :func:`sparrow.properties.encoding.residue_codes`).
    """
    groups = resolve_typeset(typeset)

    # residue code -> type index. resolve_typeset has already checked the grouping is
    # an exact partition of the 20 amino acids, so every residue gets a type.
    type_of_residue = np.full(encoding.NUM_RESIDUES, encoding.NOT_A_RESIDUE, dtype=np.int8)
    for index, residues in enumerate(groups.values()):
        for residue in residues:
            type_of_residue[encoding.RESIDUES.index(residue)] = index
    assert np.all(type_of_residue != encoding.NOT_A_RESIDUE), "typeset is not a partition"

    return type_of_residue[encoding.residue_codes(sequence)]


def type_fractions(labels, num_types):
    """Return the whole-sequence fraction of each residue type.

    Parameters
    ----------
    labels : numpy.ndarray
        Integer type labels, as returned by :func:`encode_types`.
    num_types : int
        Number of residue types in the grouping.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(num_types,)`` of fractions summing to 1.
    """
    counts = np.bincount(labels, minlength=num_types).astype(np.float64)
    return counts / labels.size


def _asymmetries_from_counts(counts, type_counts, pair_index, blob_size, mask=None, slot_of=None):
    """Compute all patterning features from precomputed window counts.

    Both statistics are Das & Pappu's delta, computed by
    :func:`sparrow.properties.patterning.window_delta` - the same function behind
    ``kappa_x`` and ``patterning_percentile`` - from the counts of the two groups
    being compared:

    * **omega** compares type ``i`` with every other residue. A window of ``b``
      residues holding ``c`` of type ``i`` has ``a - b = c - (b - c) = 2c - b``
      and ``a + b = b``.
    * a **pair** compares type ``i`` with type ``j``: ``a - b = c_i - c_j`` and
      ``a + b = c_i + c_j``.

    Parameters
    ----------
    counts : numpy.ndarray
        Window counts of shape ``(n_sequences, n_types, n_windows)``, from
        :func:`sparrow.properties.windows.label_window_counts`.
    type_counts : numpy.ndarray
        Whole-sequence count of each residue type, shape ``(num_types,)``.
        Scrambling preserves composition, so one set applies to every row.
    pair_index : list of tuple
        ``(i, j)`` type-index pairs in canonical feature order.
    blob_size : int
        Window size.
    mask : numpy.ndarray, optional
        Boolean mask over ``pair_index``. Features that are False are left at 0.0
        rather than computed, which is what the caller would do with them anyway.
    slot_of : numpy.ndarray, optional
        Maps a residue-type index onto its row in ``counts``, for when ``counts``
        covers only a subset of types. Default None (row == type index).

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_sequences, len(pair_index))`` of raw asymmetries;
        features excluded by ``mask`` are 0.0.
    """
    n_seqs = counts.shape[0]
    out = np.zeros((n_seqs, len(pair_index)), dtype=np.float64)
    length = int(np.sum(type_counts))

    # the asymmetry arithmetic is done in float64, which holds these counts
    # exactly; converting once here saves converting per feature
    window_counts = counts.astype(np.float64)

    # `counts` may cover only some types, in which case slot_of maps a type index
    # onto its row. Without it, the type index is the row.
    def row(type_index):
        return type_index if slot_of is None else slot_of[type_index]

    for feature, (i, j) in enumerate(pair_index):
        # Skipping unevaluated features is the single biggest saving on the
        # scramble path: their values are discarded by the caller anyway, and a
        # typical IDR evaluates only a third of the 36.
        if mask is not None and not mask[feature]:
            continue

        if i == j:
            # omega: one type against everything else
            whole = asymmetry(2 * type_counts[i] - length, length, float(length))
            in_window = window_counts[:, row(i), :]
            out[:, feature] = window_delta(2.0 * in_window - blob_size, float(blob_size), blob_size, whole)
        else:
            # pair: type i against type j
            if type_counts[i] + type_counts[j] == 0:
                # cannot happen for gated features, but keep it defined
                continue
            whole = asymmetry(type_counts[i] - type_counts[j], type_counts[i] + type_counts[j], float(length))
            in_i = window_counts[:, row(i), :]
            in_j = window_counts[:, row(j), :]
            out[:, feature] = window_delta(in_i - in_j, in_i + in_j, blob_size, whole)

    return out


def _pair_index(num_types):
    """Return canonical ``(i, j)`` type pairs (upper triangle, row-major)."""
    return [(i, j) for i in range(num_types) for j in range(i, num_types)]


def _evaluated_mask(fractions, pair_index, min_fraction):
    """Boolean mask of which features clear the abundance threshold."""
    mask = np.zeros(len(pair_index), dtype=bool)
    for feature, (i, j) in enumerate(pair_index):
        if i == j:
            mask[feature] = fractions[i] > min_fraction
        else:
            mask[feature] = fractions[i] > min_fraction and fractions[j] > min_fraction
    return mask


def _prepare_sequence(sequence, typeset, blob_size, min_fraction, backend):
    """Validate a sequence and work out which of its features are evaluated.

    Everything here depends only on the sequence's composition, so it is shared
    by the observed sequence and every one of its scrambles.

    Parameters
    ----------
    sequence : str
        Amino acid sequence.
    typeset : {'8', '9'} or dict
        Residue grouping, see :func:`sparrow.nardini.groups.resolve_typeset`.
    blob_size : int
        Sliding-window size. Only checked for ``'nardini'``, as ``'iwd'`` has no window.
    min_fraction : float
        Abundance threshold a type's fraction must exceed to be evaluated.
    backend : str
        Canonical backend name.

    Returns
    -------
    tuple
        ``(groups, labels, fractions, pairs, evaluated)``: the residue grouping,
        the integer type label of each residue, each type's whole-sequence
        fraction, the canonical ``(i, j)`` feature pairs, and the boolean mask of
        features that clear ``min_fraction``.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If the sequence is empty or contains a non-standard residue or, for the
        ``'nardini'`` backend, if ``blob_size`` is below 2 or the sequence is shorter
        than it.
    """
    groups = resolve_typeset(typeset)

    check_blob_size(blob_size, backend)
    if len(sequence) == 0:
        raise SparrowException("The sequence is empty; patterning cannot be computed.")
    if backend == "nardini" and len(sequence) < blob_size:
        raise SparrowException(
            f"Sequence of length {len(sequence)} is shorter than blob_size {blob_size}; patterning cannot be computed."
        )

    labels = encode_types(sequence, typeset)
    fractions = type_fractions(labels, len(groups))
    pairs = _pair_index(len(groups))
    evaluated = _evaluated_mask(fractions, pairs, min_fraction)
    return groups, labels, fractions, pairs, evaluated


def _encode_arrangement(sequence, labels, backend):
    """The array that gets scrambled: type labels for NARDINI, residue codes otherwise.

    The ``'nardini'`` statistic depends only on which *type* sits at each
    position, so permuting the type labels is equivalent to permuting the
    residues. The ``'iwd'`` routine takes residue codes
    (:func:`sparrow.properties.encoding.residue_codes`).

    Parameters
    ----------
    sequence : str
        Amino acid sequence, already validated.
    labels : numpy.ndarray
        Its type labels, from :func:`encode_types`.
    backend : str
        Canonical backend name.

    Returns
    -------
    numpy.ndarray
        1D ``int8`` type labels, or ``int8`` residue codes.
    """
    if backend == "nardini":
        return labels
    return encoding.residue_codes(sequence)


def _nardini_values(labels_2d, num_types, fractions, pairs, evaluated, blob_size):
    """NARDINI omega/kappa asymmetries for a block of type-label arrays.

    Only the evaluated features are ever looked at, so only the residue types
    they refer to are counted. On a typical IDR that is around a third of the
    features and half the types, and this is the inner loop of the whole
    calculation - the published protocol runs it 100,000 times per sequence.

    Parameters
    ----------
    labels_2d : numpy.ndarray
        Integer type labels of shape ``(n_arrangements, length)``.
    num_types : int
        Number of residue types in the grouping.
    fractions : numpy.ndarray
        Whole-sequence type fractions, shared by every arrangement.
    pairs : list of tuple
        ``(i, j)`` type-index pairs in canonical feature order.
    evaluated : numpy.ndarray
        Boolean mask of features to compute.
    blob_size : int
        Window size.

    Returns
    -------
    numpy.ndarray
        ``(n_arrangements, len(pairs))`` raw asymmetries; features excluded by
        ``evaluated`` are 0.0.
    """
    needed_types = sorted({t for feature, pair in enumerate(pairs) if evaluated[feature] for t in pair})
    slot_of = np.full(num_types, -1, dtype=np.intp)
    for slot, residue_type in enumerate(needed_types):
        slot_of[residue_type] = slot

    # every arrangement is a permutation of the same sequence, so any row gives
    # the whole-sequence type counts
    type_counts = np.bincount(labels_2d[0], minlength=num_types)
    counts = label_window_counts(labels_2d, needed_types, blob_size)
    return _asymmetries_from_counts(counts, type_counts, pairs, blob_size, mask=evaluated, slot_of=slot_of)


def _iwd_values(codes, groups, pairs, evaluated):
    """``'iwd'`` values for a block of residue-code arrays.

    These come from :func:`sparrow.properties.patterning.iwd_from_masks`, the batch
    IWD behind the ``Protein`` IWD methods, which scores a whole block per call. For
    a pair of types, the two are merged into one group.

    Parameters
    ----------
    codes : numpy.ndarray
        Residue codes of shape ``(n_arrangements, length)``.
    groups : collections.OrderedDict
        The residue grouping.
    pairs : list of tuple
        ``(i, j)`` type-index pairs in canonical feature order.
    evaluated : numpy.ndarray
        Boolean mask of features to compute.

    Returns
    -------
    numpy.ndarray
        ``(n_arrangements, len(pairs))`` raw values; features excluded by
        ``evaluated`` are 0.0.
    """
    group_lists = [sorted(residues) for residues in groups.values()]
    values = np.zeros((codes.shape[0], len(pairs)), dtype=np.float64)

    for feature, (i, j) in enumerate(pairs):
        if not evaluated[feature]:
            continue

        targets = group_lists[i] if i == j else sorted(set(group_lists[i]) | set(group_lists[j]))
        values[:, feature] = iwd_from_masks(encoding.residue_membership(targets)[codes])

    return values


def _score_arrangements(arrangements, groups, fractions, pairs, evaluated, backend, blob_size):
    """Raw patterning values for a block of arrangements of one sequence.

    Scores the observed sequence (as a block of one) and its scrambles alike, so
    a value and its null distribution always come from the same code.

    Parameters
    ----------
    arrangements : numpy.ndarray
        Array of shape ``(n_arrangements, length)``, encoded as by
        :func:`_encode_arrangement`.
    groups : collections.OrderedDict
        The residue grouping.
    fractions : numpy.ndarray
        Whole-sequence type fractions.
    pairs : list of tuple
        ``(i, j)`` type-index pairs in canonical feature order.
    evaluated : numpy.ndarray
        Boolean mask of features to compute.
    backend : str
        Canonical backend name.
    blob_size : int
        Window size.

    Returns
    -------
    numpy.ndarray
        ``(n_arrangements, len(pairs))`` raw values; unevaluated features are 0.0.
    """
    if backend == "nardini":
        return _nardini_values(arrangements, len(groups), fractions, pairs, evaluated, blob_size)
    return _iwd_values(arrangements, groups, pairs, evaluated)


def patterning_values(
    sequence,
    typeset=DEFAULT_TYPESET,
    blob_size=DEFAULT_BLOB_SIZE,
    min_fraction=DEFAULT_MIN_FRACTION,
    backend=DEFAULT_BACKEND,
):
    """Compute the raw (un-z-scored) patterning values for a sequence.

    Parameters
    ----------
    sequence : str
        Amino acid sequence.
    typeset : {'8', '9'} or dict, optional
        Residue grouping, see :func:`sparrow.nardini.groups.resolve_typeset`.
    blob_size : int, optional
        Sliding-window size. Default 5. Ignored by the ``'iwd'`` backend.
    min_fraction : float, optional
        A type's whole-sequence fraction must exceed this for its features to be
        evaluated; others are returned as 0.0. Default 0.10.
    backend : str, optional
        What the patterning features measure. ``'nardini'`` (default) is the
        published statistic: how unevenly each type, or pair of types, is spread
        over windows of ``blob_size`` residues. GIN assignment needs it. ``'iwd'`` is
        how close together the residues of a type are, with no window; for a pair,
        the two types are pooled. See :ref:`nardini-backends`.

    Returns
    -------
    numpy.ndarray
        Raw value per feature, in the order given by
        :func:`sparrow.nardini.groups.patterning_feature_names`. Length 36 for
        the default 8-type grouping.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If the sequence is empty, contains a non-standard residue, or (for
        ``'nardini'``) is shorter than ``blob_size``, or if ``backend`` is unknown.

    Examples
    --------
    >>> from sparrow.nardini.patterning import patterning_values
    >>> values = patterning_values("MEEEKKKKSSSTTTDDDQQQQNNNN")
    >>> len(values)
    36
    """
    backend = resolve_backend(backend)
    groups, labels, fractions, pairs, evaluated = _prepare_sequence(
        sequence, typeset, blob_size, min_fraction, backend
    )

    observed = _encode_arrangement(sequence, labels, backend)[None, :]
    return _score_arrangements(observed, groups, fractions, pairs, evaluated, backend, blob_size)[0]


#: A null distribution whose standard deviation is below this fraction of its own
#: mean is treated as a point mass. Some statistics genuinely cannot vary under
#: scrambling for some sequences - IWD on a sequence whose target group covers
#: every position, for instance - and the resulting spread is pure floating-point
#: noise, not signal.
_DEGENERATE_SCALE = 1e-12

#: A gamma fit is rejected if its mean differs from the sample mean by more than
#: this factor in either direction. Good fits agree with the sample mean to
#: several decimal places, so this only ever catches a failed optimization.
_GAMMA_MEAN_TOLERANCE = 2.0

#: As above, for the variance. Looser, because a legitimately skewed gamma fit
#: can differ from the sample variance by a fair margin.
_GAMMA_VAR_TOLERANCE = 10.0


def _fit_gamma_moments(column):
    """Fit a 3-parameter gamma by MLE and return its ``(mean, variance)``.

    The reference implementation summarizes each scramble distribution this way,
    and the fitted moments (not the sample moments) go into the z-score.

    Two safeguards are applied that the reference implementation lacks, because
    ``scipy.stats.gamma.fit`` is not reliable on these distributions:

    1. A fit that raises - notably ``FitError``, which the reference
       implementation propagates and which aborts the whole analysis - falls back
       to the sample moments.
    2. A fit that *converges* but to a clearly wrong answer is also rejected.
       The 3-parameter MLE with a free location occasionally lands in a bad local
       optimum and returns moments that do not describe the data at all (a mean
       6x and a variance 170x the sample values has been observed), which
       silently produces a z-score that is wrong by more than an order of
       magnitude. Fitted moments are therefore sanity-checked against the sample
       moments and discarded if they disagree beyond
       :data:`_GAMMA_MEAN_TOLERANCE` / :data:`_GAMMA_VAR_TOLERANCE`.

    Returns
    -------
    tuple of float
        ``(mean, variance)`` of the fitted gamma, or of the sample if the fit was
        rejected. ``(nan, nan)`` if the input is not finite.
    """
    if not np.all(np.isfinite(column)):
        return float("nan"), float("nan")

    sample_mean = float(np.mean(column))
    sample_var = float(np.var(column))

    # A gamma cannot be fit to a point mass, and there is no scale to z-score
    # against. Test the spread rather than `sample_var == 0`: np.var over N
    # identical values is not exactly zero, because subtracting the mean rounds.
    # A 2000-scramble null of a single repeated value came back with a variance
    # of 3e-30, which sailed past an equality test and left the caller dividing a
    # ~1e-15 numerator by a ~1e-15 denominator - reporting a confident-looking
    # z of 2.0 for a statistic that cannot vary at all.
    if np.ptp(column) == 0:
        return sample_mean, 0.0
    if np.sqrt(sample_var) <= _DEGENERATE_SCALE * max(1.0, abs(sample_mean)):
        return sample_mean, 0.0

    try:
        shape, loc, scale = stats.gamma.fit(column)
        fitted_mean = float(stats.gamma.mean(shape, loc, scale))
        fitted_var = float(stats.gamma.var(shape, loc, scale))
    except Exception:
        return sample_mean, sample_var

    if not np.isfinite(fitted_mean) or not np.isfinite(fitted_var) or fitted_var <= 0:
        return sample_mean, sample_var

    # reject a converged-but-nonsense fit
    if sample_mean > 0:
        mean_ratio = fitted_mean / sample_mean
        if not (1.0 / _GAMMA_MEAN_TOLERANCE <= mean_ratio <= _GAMMA_MEAN_TOLERANCE):
            return sample_mean, sample_var

    var_ratio = fitted_var / sample_var
    if not (1.0 / _GAMMA_VAR_TOLERANCE <= var_ratio <= _GAMMA_VAR_TOLERANCE):
        return sample_mean, sample_var

    return fitted_mean, fitted_var


def _scramble_values(arrangement, groups, fractions, pairs, evaluated, backend, blob_size, num_scrambles, seed):
    """Raw patterning values of random scrambles of one sequence.

    Parameters
    ----------
    arrangement : numpy.ndarray
        The observed sequence, encoded as by :func:`_encode_arrangement`.
    groups : collections.OrderedDict
        The residue grouping.
    fractions : numpy.ndarray
        Whole-sequence type fractions.
    pairs : list of tuple
        ``(i, j)`` type-index pairs in canonical feature order.
    evaluated : numpy.ndarray
        Boolean mask of features to compute.
    backend : str
        Canonical backend name.
    blob_size : int
        Window size.
    num_scrambles : int
        Number of scrambles to draw.
    seed : int or None
        Seed for the scramble generator.

    Returns
    -------
    numpy.ndarray
        ``(num_scrambles, len(pairs))`` raw values; unevaluated features are 0.0.
    """
    n_features = len(pairs)
    # build the null distribution from scrambles, in memory-bounded blocks
    rng = np.random.default_rng(seed)
    scramble_values = np.zeros((num_scrambles, n_features), dtype=np.float64)

    # Permuting into a preallocated C-ordered buffer, rather than letting
    # rng.permuted allocate: it returns an F-contiguous array when handed a
    # broadcast view, and downstream row-wise cumsums and FFTs are both slower
    # and - for the FFT - not bit-reproducible across row counts on a
    # non-C-contiguous input.
    scramble_buffer = np.empty((_SCRAMBLE_BLOCK, arrangement.size), dtype=arrangement.dtype)

    done = 0
    while done < num_scrambles:
        block = min(_SCRAMBLE_BLOCK, num_scrambles - done)

        # rng.permuted shuffles each row independently by Fisher-Yates, which is
        # O(n) per row and allocates once. The previous approach - argsort of a
        # block of uniform randoms - was O(n log n) and allocated two large
        # temporaries, and was the single largest cost here.
        permuted = rng.permuted(
            np.broadcast_to(arrangement, (block, arrangement.size)),
            axis=1,
            out=scramble_buffer[:block],
        )

        scramble_values[done : done + block] = _score_arrangements(
            permuted, groups, fractions, pairs, evaluated, backend, blob_size
        )
        done += block

    return scramble_values


def patterning_zscores(
    sequence,
    num_scrambles=None,
    typeset=DEFAULT_TYPESET,
    blob_size=DEFAULT_BLOB_SIZE,
    min_fraction=DEFAULT_MIN_FRACTION,
    seed=None,
    backend=DEFAULT_BACKEND,
    return_details=False,
    null_method=None,
):
    """Compute patterning z-scores for one sequence.

    Each feature is compared with random arrangements of the same residues, so the
    null is specific to this sequence's composition and length. No external
    background is needed or used.

    Parameters
    ----------
    sequence : str
        Amino acid sequence.
    null_method : {'analytical', 'scramble'}, optional
        How the mean and variance over shuffles of the sequence are found, for
        either backend. ``'analytical'`` (default) calculates them exactly and
        needs no seed. ``'scramble'`` estimates them from ``num_scrambles`` random
        shuffles, as the original NARDINI does. See :ref:`nardini-null-methods`.
    num_scrambles : int, optional
        Number of scrambles for the ``'scramble'`` null. Only allowed with that null.
        Default 10,000. The published protocol uses 100,000. More are slower and
        give less noisy z-scores.
    typeset : {'8', '9'} or dict, optional
        Residue grouping, see :func:`sparrow.nardini.groups.resolve_typeset`.
    blob_size : int, optional
        Sliding-window size. Default 5. Ignored by the ``'iwd'`` backend.
    min_fraction : float, optional
        Abundance threshold below which a feature is not evaluated (its z-score
        is reported as 0.0). Default 0.10.
    seed : int or None, optional
        Seed for the scramble generator. Pass an integer for reproducible
        results. The analytical null does not use it. Default None.
    backend : str, optional
        What the patterning features measure. ``'nardini'`` (default) is the
        published statistic: how unevenly each type, or pair of types, is spread
        over windows of ``blob_size`` residues. GIN assignment needs it. ``'iwd'`` is
        how close together the residues of a type are, with no window; for a pair,
        the two types are pooled. See :ref:`nardini-backends`.
    return_details : bool, optional
        If True, also return the intermediate quantities (see Returns).
        Default False.

    Returns
    -------
    numpy.ndarray or tuple
        By default, the z-score per feature in canonical feature order (length 36
        for the 8-type grouping).

        If ``return_details`` is True, returns
        ``(zscores, details)`` where ``details`` is a dict with keys:

        * ``'raw'`` : raw asymmetries for the real sequence
        * ``'scramble_values'`` : ``(num_scrambles, n_features)`` null values,
          or None for the analytical null
        * ``'null_mean'`` / ``'null_var'`` : null mean/variance per
          feature (NaN for features that were not evaluated)
        * ``'evaluated'`` : boolean mask of features that cleared
          ``min_fraction``
        * ``'type_fractions'`` : whole-sequence fraction of each residue type
        * ``'null_method'`` : the null method used
        * ``'backend'`` : the backend used
        * ``'feature_names'`` : the name of each feature, in order

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If the null options conflict (see :func:`resolve_null_method`), or the
        sequence is empty, contains non-standard residues, or (for ``'nardini'``) is
        shorter than ``blob_size``.

    Examples
    --------
    >>> from sparrow.nardini.patterning import patterning_zscores
    >>> z = patterning_zscores("MEEEKKKK" * 6)
    >>> len(z)
    36
    """
    backend = resolve_backend(backend)
    null_method = resolve_null_method(null_method, num_scrambles)

    groups, labels, fractions, pairs, evaluated = _prepare_sequence(
        sequence, typeset, blob_size, min_fraction, backend
    )
    n_features = len(pairs)

    arrangement = _encode_arrangement(sequence, labels, backend)
    raw = _score_arrangements(arrangement[None, :], groups, fractions, pairs, evaluated, backend, blob_size)[0]

    null_mean = np.full(n_features, np.nan)
    null_var = np.full(n_features, np.nan)
    zscores = np.zeros(n_features, dtype=np.float64)

    active = np.flatnonzero(evaluated)
    if null_method == "scramble":
        if num_scrambles is None:
            num_scrambles = DEFAULT_NUM_SCRAMBLES
        scramble_values = _scramble_values(
            arrangement, groups, fractions, pairs, evaluated, backend, blob_size, num_scrambles, seed
        )
        for feature in active:
            null_mean[feature], null_var[feature] = _fit_gamma_moments(scramble_values[:, feature])
    else:
        scramble_values = None
        counts = np.bincount(labels, minlength=len(groups))
        length = len(labels)
        if backend == "iwd":
            marked = np.array(
                [counts[i] if i == j else counts[i] + counts[j] for i, j in (pairs[f] for f in active)], dtype=int
            )
            # a lone residue has no pairs, so its IWD is 0 and cannot vary
            null_mean[active], null_var[active] = iwd_moments(length, marked) if length > 1 else (0.0, 0.0)
        else:
            for feature in active:
                i, j = pairs[feature]
                count_a = int(counts[i])
                # omega compares a type with everything else, a pair with the other type
                count_b = length - count_a if i == j else int(counts[j])
                # delta is symmetric in the two groups, so sorting them shares cached moments
                smaller, larger = sorted((count_a, count_b))
                null_mean[feature], null_var[feature] = window_moments(smaller, larger, length, blob_size)

    for feature in active:
        # a raw value of exactly zero means a perfectly uniform arrangement;
        # report 0 rather than a spurious z-score, matching the reference
        # implementation
        if raw[feature] == 0:
            continue
        variance = null_var[feature]
        if not np.isfinite(variance) or variance <= 0:
            continue
        zscores[feature] = (raw[feature] - null_mean[feature]) / np.sqrt(variance)

    if not return_details:
        return zscores

    details = {
        "raw": raw,
        "scramble_values": scramble_values,
        "null_mean": null_mean,
        "null_var": null_var,
        "evaluated": evaluated,
        "type_fractions": fractions,
        "feature_names": patterning_feature_names(typeset),
        "backend": backend,
        "null_method": null_method,
    }
    return zscores, details
