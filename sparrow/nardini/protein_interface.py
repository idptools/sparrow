"""NARDINI access from a :class:`sparrow.protein.Protein` object.

Reached as the cached ``Protein.nardini`` accessor rather than constructed
directly::

    from sparrow import Protein

    p = Protein("MENDPRVRKFASDGAQWAIK...")

    p.nardini.vector()             # 90-feature NARDINI+ z-score vector
    p.nardini.patterning()         # just the 36 patterning z-scores
    p.nardini.composition()        # just the 54 compositional z-scores
    p.nardini.gin_cluster()        # nearest human GIN grammar
    print(p.nardini.gin_report())  # the same, in prose, with the caveats

Everything returns a :class:`~sparrow.nardini.table.FeatureVector` - a labelled
NumPy array you can index by feature name - or, for the GIN call, a plain dict.

This module is a thin adapter: it resolves the ``background`` argument, calls
:func:`sparrow.nardini.vectors.nardini_vectors` on the one sequence, and slices
the answer. The work happens in the modules behind it.

Caching
-------
Results are memoized per unique set of options, keyed on the *contents* of the
background rather than its identity, so asking for the vector, the patterning half
and the GIN label with the same arguments computes the underlying analysis once.
``patterning()`` will also reuse a cached full result, because the patterning half
does not depend on the background.

For many proteins, :func:`sparrow.nardini.batch.nardini_proteins` computes the
vectors in parallel and stores them here directly, so the calls above become free.
That is sound because a sequence's vector does not depend on how it was batched -
see :mod:`sparrow.nardini.vectors`.

The background
--------------
Compositional z-scores need a reference set of IDRs to be scored against. For a
single protein there is nothing sensible to build one from, so these methods
default to the **published human IDRome background** that ships with sparrow.
That is also the space the GIN centroids live in, so it is the right default for
cluster assignment. Pass ``background=`` to override with another bundled species
or one of your own::

    p.nardini.vector(background="yeast")
    p.nardini.vector(background=my_background)

The patterning half never uses the background - it is z-scored against scrambles
of the sequence itself - so ``patterning()`` gives identical answers regardless.
"""

import hashlib
import os

import numpy as np

from sparrow.nardini.background import (
    NardiniBackground,
    load_reference_background,
)
from sparrow.nardini.patterning import (
    DEFAULT_BACKEND,
    DEFAULT_BLOB_SIZE,
    DEFAULT_MIN_FRACTION,
    DEFAULT_NUM_SCRAMBLES,
    resolve_backend,
    resolve_null_method,
)
from sparrow.sparrow_exceptions import SparrowException
from sparrow.tools.utilities import copy_of

__all__ = ["ProteinNardini"]

#: Background used when none is given. The published human IDRome prior, which is
#: also the space the GIN centroids were defined in.
DEFAULT_REFERENCE = "human"


def _background_key(background):
    """Return a stable cache key identifying a background by its *contents*.

    Its ``id()`` would not do for a :class:`NardiniBackground`. The cache stores
    only the key, so it keeps no reference to the background: once the caller
    drops theirs the object is collected, and CPython is free to allocate the next
    background at the same address, which would then be given the first one's
    results.

    Hashing the mean/std arrays avoids that, and has the side benefit that two
    separately-built but identical backgrounds share a cache entry.

    Parameters
    ----------
    background : NardiniBackground, str, os.PathLike, or None
        The ``background`` argument as passed by the caller.

    Returns
    -------
    hashable
        A key that depends on the background's contents rather than its identity.
        Species names and paths are keyed by their own string value.
    """
    if background is None:
        return None

    if isinstance(background, NardiniBackground):
        digest = hashlib.blake2b(digest_size=16)
        digest.update(repr(background.feature_names).encode("utf-8"))
        for array in (background.mean, background.std):
            digest.update(np.ascontiguousarray(array, dtype=np.float64).tobytes())
        return digest.hexdigest()

    if isinstance(background, os.PathLike):
        # so Path("bg.npz") and "bg.npz" share a cache entry
        return os.fspath(background)

    return background


def resolve_background(background):
    """Turn a ``background`` argument into a NardiniBackground, or None.

    Accepts a bundled species key, a path to a saved ``.npz`` (``str`` or
    :class:`os.PathLike`), an existing
    :class:`~sparrow.nardini.background.NardiniBackground`, or None.

    Shared with :func:`sparrow.nardini.batch.nardini_proteins`, which resolves the
    background once in the parent process so that workers receive a small pickled
    object instead of each re-reading a file or re-deriving a species key.

    Parameters
    ----------
    background : str, os.PathLike, NardiniBackground, or None

    Returns
    -------
    NardiniBackground or None

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If the argument is none of the accepted forms.
    """
    if background is None:
        return None
    if isinstance(background, NardiniBackground):
        return background
    if isinstance(background, os.PathLike):
        # a path object can only be a saved background, never a species key
        return NardiniBackground.load(background)
    if isinstance(background, str):
        # a bundled species key, or a path to a saved background
        if background.endswith(".npz"):
            return NardiniBackground.load(background)
        return load_reference_background(background)
    raise SparrowException(
        "background must be a species name, a path to a saved .npz "
        f"background, a NardiniBackground, or None - got {type(background).__name__}"
    )


class ProteinNardini:
    """NARDINI / NARDINI+ calculations for a single protein.

    Not constructed directly - reached as ``Protein.nardini``. Results are
    memoized per unique set of options, so repeated access is free.

    Parameters
    ----------
    protein_obj : sparrow.protein.Protein
        The protein these calculations describe.
    """

    def __init__(self, protein_obj):
        self.__protein = protein_obj
        self.__cache = {}
        # composition needs no scrambles, so it is kept apart from the results
        # above, which _find searches by their options
        self.__composition_cache = {}

    # .................................................................
    #
    def __repr__(self):
        return f"ProteinNardini|L = {len(self.__protein)}"

    @staticmethod
    def _cache_key(background, num_scrambles, seed, typeset, blob_size, min_fraction, backend, null_method=None):
        """The memoization key for one set of options.

        Shared with :func:`sparrow.nardini.batch.nardini_proteins`, which computes
        results out-of-process and stores them here. Both must agree on the key or
        a precomputed result would be invisible and get recomputed.
        """
        backend = resolve_backend(backend)
        null_method = resolve_null_method(null_method, num_scrambles)
        if null_method == "analytical":
            num_scrambles = seed = None
        elif num_scrambles is None:
            # leaving the count out and asking for the default are the same request
            num_scrambles = DEFAULT_NUM_SCRAMBLES
        return (
            _background_key(background),
            num_scrambles,
            seed,
            str(typeset),
            blob_size,
            min_fraction,
            backend,
            null_method,
        )

    def _store(self, result, **options):
        """Adopt an externally computed NardiniResult for this protein.

        Used by :func:`sparrow.nardini.batch.nardini_proteins` to attach results
        computed in worker processes. The stored result must be exactly what this
        protein would have computed for itself with the same options - which holds
        because per-sequence seeds derive from the sequence rather than its
        position in a batch, so a vector does not depend on how it was batched.

        Parameters
        ----------
        result : sparrow.nardini.vectors.NardiniResult
            A single-sequence result for this protein's sequence.
        **options
            The option set it was computed with, as accepted by :meth:`_cache_key`.
        """
        self.__cache[self._cache_key(**options)] = result

    def _find(self, **options):
        """The cached result for one set of options, or None if it has not been computed.

        With no background, only the patterning half is wanted. That half is
        z-scored against scrambles of the sequence itself, so it is the same at
        every background, and any cached result with the same patterning options
        already holds it. Computing it again would repeat the scrambling, which
        is essentially the entire cost.

        Parameters
        ----------
        **options
            The option set, as accepted by :meth:`_cache_key`.

        Returns
        -------
        sparrow.nardini.vectors.NardiniResult or None
        """
        wanted = self._cache_key(**options)
        if options["background"] is not None:
            return self.__cache.get(wanted)

        # the background is the first part of a key, and the rest are the patterning options
        for key, cached in self.__cache.items():
            if key[1:] == wanted[1:]:
                return cached
        return None

    def _result(self, **options):
        """The underlying NardiniResult for one set of options, computed on first use.

        Parameters
        ----------
        **options
            The option set, as accepted by :meth:`_cache_key`.

        Returns
        -------
        sparrow.nardini.vectors.NardiniResult
            With no background, only its patterning half is sure to be the one
            asked for (see :meth:`_find`).
        """
        result = self._find(**options)
        if result is None:
            from sparrow.nardini.vectors import nardini_vectors

            resolved = {**options, "background": resolve_background(options["background"])}
            result = nardini_vectors({"sequence": self.__protein.sequence}, **resolved)
            self._store(result, **options)
        return result

    # .................................................................
    #
    def vector(
        self,
        background=DEFAULT_REFERENCE,
        num_scrambles=None,
        seed=None,
        raw=False,
        typeset="8",
        blob_size=DEFAULT_BLOB_SIZE,
        min_fraction=DEFAULT_MIN_FRACTION,
        backend=DEFAULT_BACKEND,
        null_method=None,
    ):
        """Return the full NARDINI+ feature vector for this protein.

        36 patterning z-scores (against scrambles of this sequence) followed by
        54 compositional z-scores (against ``background``).

        Parameters
        ----------
        background : str, NardiniBackground, or None, optional
            Reference set for the compositional half. A bundled species key
            (default ``'human'``), a path to a saved ``.npz``, a
            :class:`~sparrow.nardini.background.NardiniBackground`, or None to
            omit the compositional block and return only the 36 patterning
            features.
        null_method : {'analytical', 'scramble'}, optional
            How the mean and variance over shuffles of the sequence are found, for
            either backend. ``'analytical'`` (default) calculates them exactly and
            needs no seed. ``'scramble'`` estimates them from ``num_scrambles`` random
            shuffles, as the original NARDINI does. See :ref:`nardini-null-methods`.
        num_scrambles : int, optional
            Scrambles for the ``'scramble'`` null. Only allowed with that null.
            Default 10,000.
        seed : int or None, optional
            Seed for the ``'scramble'`` null; the analytical one does not use it.
        raw : bool, optional
            Return the raw values instead of z-scores. Default False.
        typeset : {'8', '9'}, optional
            Residue grouping for the patterning features. Default ``'8'``.
        blob_size : int, optional
            Patterning window size. Default 5.
        min_fraction : float, optional
            Abundance threshold for scoring a patterning feature. Default 0.10.
        backend : str, optional
            What the patterning features measure. ``'nardini'`` (default) is the
            published statistic: how unevenly each type, or pair of types, is spread
            over windows of ``blob_size`` residues. GIN assignment needs it. ``'iwd'`` is
            how close together the residues of a type are, with no window; for a pair,
            the two types are pooled. See :ref:`nardini-backends`.

        Returns
        -------
        sparrow.nardini.table.FeatureVector
            Labelled vector of 90 values, or 36 if ``background`` is None. With
            ``typeset='9'``, 99 or 45.

        Examples
        --------
        >>> v = p.nardini.vector()                     # doctest: +SKIP
        >>> v["Frac K+R"], v["pol-neg"]                # doctest: +SKIP
        >>> v.to_numpy().shape                         # doctest: +SKIP
        (90,)
        """
        patterning_options = {
            "num_scrambles": num_scrambles,
            "seed": seed,
            "typeset": typeset,
            "blob_size": blob_size,
            "min_fraction": min_fraction,
            "backend": backend,
            "null_method": null_method,
        }
        if background is None:
            vector = self.patterning(raw=raw, **patterning_options)
        else:
            vector = self._result(background=background, **patterning_options).vector(0, raw=raw)
        vector.label = "sequence"
        return vector

    def patterning(
        self,
        num_scrambles=None,
        seed=None,
        raw=False,
        typeset="8",
        blob_size=DEFAULT_BLOB_SIZE,
        min_fraction=DEFAULT_MIN_FRACTION,
        backend=DEFAULT_BACKEND,
        null_method=None,
    ):
        """Return only the patterning half of the NARDINI+ vector.

        36 z-scores (45 for the 9-type grouping) describing how segregated each
        residue type, and each pair of types, is along the sequence. Positive
        means blockier than this sequence's own composition predicts, negative
        means more evenly interspersed.

        No background is involved, so this needs no reference set and is
        comparable across sequences of any composition or origin.

        Parameters
        ----------
        num_scrambles, seed, raw, typeset, blob_size, min_fraction, backend, null_method
            As for :meth:`vector`.

        Returns
        -------
        sparrow.nardini.table.FeatureVector

        Examples
        --------
        >>> p.nardini.patterning().to_dict()           # doctest: +SKIP
        {'pol-pol': 0.41, 'pol-neg': -1.84, ...}
        """
        from sparrow.nardini.table import FeatureVector

        result = self._result(
            background=None,
            num_scrambles=num_scrambles,
            seed=seed,
            typeset=typeset,
            blob_size=blob_size,
            min_fraction=min_fraction,
            backend=backend,
            null_method=null_method,
        )
        values = result.raw_patterning[0] if raw else result.patterning_zscores[0]
        # values is a row of the cached result, so the vector gets a copy of it
        return FeatureVector(copy_of(values), result.patterning_feature_names, label="patterning")

    def composition(self, background=DEFAULT_REFERENCE, raw=False):
        """Return only the compositional half of the NARDINI+ vector.

        54 features describing what the sequence is made of. Cheap - no
        scrambling involved. Cached for each background and ``raw``.

        Parameters
        ----------
        background : str, NardiniBackground, or None, optional
            Reference set to z-score against, default ``'human'``. Pass None to
            get the raw values with no reference at all (equivalent to
            ``raw=True``).
        raw : bool, optional
            Return raw values rather than z-scores. Default False.

        Returns
        -------
        sparrow.nardini.table.FeatureVector

        Examples
        --------
        >>> p.nardini.composition()["Frac K+R"]        # doctest: +SKIP
        1.83
        >>> p.nardini.composition(raw=True)["Frac K+R"]  # doctest: +SKIP
        0.19
        """
        from sparrow.nardini.composition import (
            COMPOSITION_FEATURE_NAMES,
            composition_values,
        )
        from sparrow.nardini.table import FeatureVector

        key = (_background_key(background), bool(raw))
        if key in self.__composition_cache:
            return copy_of(self.__composition_cache[key])

        values = composition_values(self.__protein.sequence)
        raw_array = [values[name] for name in COMPOSITION_FEATURE_NAMES]

        if raw or background is None:
            vector = FeatureVector(raw_array, COMPOSITION_FEATURE_NAMES, label="composition (raw)")
        else:
            resolved = resolve_background(background)
            vector = FeatureVector(resolved.zscores(values), COMPOSITION_FEATURE_NAMES, label="composition")

        self.__composition_cache[key] = vector
        return copy_of(vector)

    # .................................................................
    #
    def _gin_assignment(self, background, num_scrambles, seed, reference, null_method):
        """Assign this protein to a GIN reference, shared by the two GIN methods.

        The centroids live in the space of the default NARDINI+ vector - the
        8-type grouping, 5-residue windows, the 0.10 abundance gate and the
        ``'nardini'`` statistic - so those settings are fixed here rather than
        offered as options.

        Parameters
        ----------
        background : str or NardiniBackground
            Reference set for the compositional half.
        num_scrambles : int or None
            Scrambles for the ``'scramble'`` null.
        seed : int or None
            Seed for the ``'scramble'`` null.
        reference : sparrow.nardini.gin.GINReference, str or None
            Centroids, the name of a bundled set, or None for the bundled set that
            matches the null method.
        null_method : str or None
            Null method, or None to take it from ``reference``.

        Returns
        -------
        sparrow.nardini.gin.GINAssignment

        Raises
        ------
        sparrow.sparrow_exceptions.SparrowException
            If ``background`` is None - GIN needs the full 90-feature vector.
        """
        from sparrow.nardini.gin import assign_gin_clusters

        result = self._result(**self._gin_options(background, num_scrambles, seed, reference, null_method))
        return assign_gin_clusters(result, reference=reference)

    @staticmethod
    def _gin_options(background, num_scrambles, seed, reference, null_method):
        """The options of the NARDINI+ vector a GIN assignment is made from.

        The GIN centroids were defined with the default vector, so only the
        background and the null can be chosen. The null method and the centroids
        have to agree, so naming either one settles the other.

        Parameters
        ----------
        background : str or NardiniBackground
            Reference set for the compositional half.
        num_scrambles : int or None
            Scrambles for the ``'scramble'`` null.
        seed : int or None
            Seed for the ``'scramble'`` null.
        reference : sparrow.nardini.gin.GINReference, str or None
            Centroids, the name of a bundled set, or None for the bundled set that
            matches the null method.
        null_method : str or None
            Null method, or None to take it from ``reference``.

        Returns
        -------
        dict
            The vector's options, as :meth:`_result` and :meth:`vector` take them.

        Raises
        ------
        sparrow.sparrow_exceptions.SparrowException
            If ``background`` is None - GIN needs the full 90-feature vector - or
            ``null_method`` is not the one ``reference`` was built with.
        """
        if background is None:
            raise SparrowException(
                "GIN cluster assignment needs the compositional half of the "
                "vector, so a background is required. Use the default "
                "background='human' unless you have a specific reason not to."
            )

        from sparrow.nardini.gin import _check_same_score_space, _resolve_reference

        if reference is None:
            null_method = resolve_null_method(null_method, num_scrambles)
            reference = _resolve_reference(None, null_method)
        else:
            reference = _resolve_reference(reference)
            if null_method is not None:
                # checked before the vector is computed, which can be slow
                _check_same_score_space(reference.backend, null_method, reference)

        return {
            "background": background,
            "num_scrambles": num_scrambles,
            "seed": seed,
            "typeset": "8",
            "blob_size": DEFAULT_BLOB_SIZE,
            "min_fraction": DEFAULT_MIN_FRACTION,
            "backend": reference.backend,
            "null_method": reference.null_method,
        }

    @classmethod
    def _result_options(cls, method, arguments):
        """The options of the scrambled result a method reads, for sparrow.batch.

        Scrambling is nearly the whole cost of NARDINI, and :meth:`vector`,
        :meth:`patterning`, :meth:`gin_cluster` and :meth:`gin_report` all read
        one cached result. sparrow.batch computes that result for a whole batch
        with :func:`~sparrow.nardini.batch.nardini_proteins`, in several
        processes, so that each method then only reads it.

        Parameters
        ----------
        method : str
            The method's name.
        arguments : dict
            Every argument the method is called with, defaults included.

        Returns
        -------
        dict or None
            The result's options, as :meth:`vector` takes them, or None for a
            method that does not scramble (:meth:`composition`). For
            :meth:`patterning` the background is None, since the patterning
            half does not depend on it and any cached result will do.

        Raises
        ------
        sparrow.sparrow_exceptions.SparrowException
            If ``method`` is not a NARDINI method, a GIN method is given no
            background, or ``gin_report`` an ``n_alternatives`` it cannot use.
        """
        from sparrow.nardini.gin import check_cluster_count

        patterning_options = (
            "num_scrambles",
            "seed",
            "typeset",
            "blob_size",
            "min_fraction",
            "backend",
            "null_method",
        )
        if method == "vector":
            return {"background": arguments["background"]} | {name: arguments[name] for name in patterning_options}
        if method == "patterning":
            return {"background": None} | {name: arguments[name] for name in patterning_options}
        if method == "gin_report":
            check_cluster_count(arguments["n_alternatives"], "n_alternatives")
        if method in ("gin_cluster", "gin_report"):
            return cls._gin_options(
                arguments["background"],
                arguments["num_scrambles"],
                arguments["seed"],
                arguments["reference"],
                arguments["null_method"],
            )
        if method == "composition":
            return None
        raise SparrowException(f"{method!r} is not a NARDINI method")

    def gin_cluster(
        self,
        background=DEFAULT_REFERENCE,
        num_scrambles=None,
        seed=None,
        reference=None,
        null_method=None,
    ):
        """Assign this protein to its nearest human GIN cluster.

        Returns the single-sequence view of
        :func:`sparrow.nardini.gin.assign_gin_clusters`.

        .. important::
           The GIN clusters describe the **human** IDRome. Every sequence gets a
           label, including ones that look nothing like a human IDR, so check the
           returned ``is_typical`` flag before believing it. See
           :meth:`gin_report` for a readable summary, and the notes in
           :mod:`sparrow.nardini.gin` for what the diagnostics mean.

        Parameters
        ----------
        background : str or NardiniBackground, optional
            Reference set for the compositional half. Default ``'human'``, which
            is the space the centroids were defined in - changing it makes the
            labels progressively less meaningful.
        num_scrambles : int, optional
            Scrambles for the ``'scramble'`` null. Only allowed with that null.
            Default 10,000.
        seed : int or None, optional
            Seed for the ``'scramble'`` null; the analytical one does not use it.
        reference : sparrow.nardini.gin.GINReference or str, optional
            Centroids to assign against, or the name of a bundled set. Defaults to
            the human reference that matches the null method: ``'analytical'``, or
            ``'scramble'`` for scrambles.
        null_method : {'analytical', 'scramble'}, optional
            How the null mean and variance are found, as for :meth:`vector`. By
            default the method ``reference`` was built with, if one is given;
            otherwise analytical.

        Returns
        -------
        dict
            ``name``, ``cluster``, ``description``, ``distance``,
            ``separation``, ``n_saturated``, ``composition_rms_z`` and
            ``is_typical``.

        Raises
        ------
        sparrow.sparrow_exceptions.SparrowException
            If ``background`` is None - GIN needs the full 90-feature vector.

        Examples
        --------
        >>> p.nardini.gin_cluster()["description"]           # doctest: +SKIP
        'Weak positive charge'
        """
        assignment = self._gin_assignment(background, num_scrambles, seed, reference, null_method)
        record = assignment.records()[0]
        record["name"] = getattr(self.__protein, "name", None) or "sequence"
        return record

    def gin_report(
        self,
        background=DEFAULT_REFERENCE,
        num_scrambles=None,
        seed=None,
        n_alternatives=3,
        reference=None,
        null_method=None,
    ):
        """Return a readable summary of the GIN assignment and how much to trust it.

        Parameters
        ----------
        background : str or NardiniBackground, optional
            As for :meth:`gin_cluster`.
        num_scrambles : int, optional
            As for :meth:`gin_cluster`.
        seed : int or None, optional
            As for :meth:`gin_cluster`.
        n_alternatives : int, optional
            How many runner-up clusters to list; 0 lists none. Default 3.
        reference : sparrow.nardini.gin.GINReference or str, optional
            As for :meth:`gin_cluster`.
        null_method : {'analytical', 'scramble'}, optional
            As for :meth:`gin_cluster`.

        Returns
        -------
        str
            A short multi-line summary.

        Raises
        ------
        sparrow.sparrow_exceptions.SparrowException
            If ``background`` is None - GIN needs the full 90-feature vector - or
            ``n_alternatives`` is not a whole number of at least 0.

        Examples
        --------
        >>> print(p.nardini.gin_report())              # doctest: +SKIP
        """
        from sparrow.nardini.gin import (
            TYPICAL_COMPOSITION_RMS_Z,
            TYPICAL_MAX_SATURATED,
            check_cluster_count,
        )

        check_cluster_count(n_alternatives, "n_alternatives")
        assignment = self._gin_assignment(background, num_scrambles, seed, reference, null_method)
        record = assignment.records()[0]

        lines = [
            f"GIN cluster {record['cluster']}: {record['description']}",
            f"  distance to centroid   {record['distance']:.2f}",
            f"  gap to runner-up       {record['separation']:.2f}",
            f"  saturated features     {record['n_saturated']} of 90",
            f"  composition RMS z      {record['composition_rms_z']:.2f}   (~1 = typical of the reference IDRome)",
        ]

        if record["is_typical"]:
            lines.append("  -> composition is consistent with the reference IDRome; the")
            lines.append("     label is usable.")
        else:
            reasons = []
            if record["composition_rms_z"] > TYPICAL_COMPOSITION_RMS_Z:
                reasons.append(
                    f"composition RMS z of {record['composition_rms_z']:.1f} is far from the reference IDRome"
                )
            if record["n_saturated"] > TYPICAL_MAX_SATURATED:
                reasons.append(f"{record['n_saturated']} features pinned at the +/-3 clip")
            lines.append("  -> CAUTION: " + "; ".join(reasons) + ".")
            lines.append("     This sequence sits outside the region the human GIN clusters")
            lines.append("     describe, so the label is an extrapolation. The patterning")
            lines.append("     half of the vector is unaffected and remains meaningful.")

        alternatives = assignment.ranked_clusters(0, n=n_alternatives + 1)[1:]
        if alternatives:
            lines.append("  nearest alternatives:")
            for cluster, description, distance in alternatives:
                lines.append(f"    {cluster:2d}  {description:<45s} d={distance:7.2f}")

        return "\n".join(lines)
