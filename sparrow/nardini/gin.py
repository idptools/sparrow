"""GIN (Grammars of IDRs using NARDINI+) cluster assignment.

The GIN resource partitions the human IDRome into 30 clusters of shared molecular
grammar, obtained by k-means on NARDINI+ z-score vectors. Each cluster has a
human-readable description - ``'D/E-tracts'``, ``'S patches'``,
``'Well-mixed P and G'``, and so on.

This module assigns *new* sequences to clusters: it takes each sequence's
NARDINI+ vector and finds the nearest centroid. It does not derive clusters -
:mod:`sparrow.nardini.clustering` does that, and produces a :class:`GINReference`
that :func:`assign_gin_clusters` accepts in place of the bundled ones.

So there are two ways to use this module: against the 30 human GIN grammars
(the default, and what you want for human IDRs), or against centroids you built
yourself with :func:`~sparrow.nardini.clustering.build_gin_reference` (which is
what you want for anything else). :meth:`GINReference.save` and
:meth:`GINReference.load` persist the latter.

Which human centroids?
----------------------
sparrow bundles two sets of the 30 human GIN centroids, one for each way of
computing the patterning z-scores. They are listed in :data:`GIN_REFERENCES`:

``'analytical'`` (the default)
    For vectors with the analytical null, sparrow's default.

``'scramble'``
    For vectors with the scramble null.

Each is named after the ``null_method`` of the vectors it goes with. Both describe the
clusters of Ruff et al. (2026), with the same numbers and descriptions, but neither
holds the coordinates from the paper. Those were fit to vectors that include one
incomplete patterning window per sequence, an error that sparrow does not reproduce
(see :mod:`sparrow.nardini.patterning`), so sparrow refits the centroids to vectors
computed the way it computes them. About 97% of human IDRs keep the cluster the paper
gives them. :ref:`gin-centroid-comparison` explains the refit and compares the centroids
before and after, and
``sparrow/data/nardini/SOURCES.md`` records how the bundled files were made.

The vectors and the centroids must live in the same space. A reference records the
patterning backend, null method, typeset, window size and abundance threshold it was
built with, and :func:`assign_gin_clusters` refuses a vector computed with different
ones. The bundled references were built with the defaults for all but the null method.
Left to choose, it uses the bundled
centroids that match the vectors' null method. For example::

    from sparrow.nardini import (
        load_reference_background,
        nardini_vectors,
        assign_gin_clusters,
    )

    background = load_reference_background("human")
    result = nardini_vectors("my_idrs.fasta", background=background)
    assign_gin_clusters(result)                           # analytical centroids

    scrambled = nardini_vectors("my_idrs.fasta", background=background,
                                null_method="scramble", seed=42)
    assign_gin_clusters(scrambled)                        # scramble centroids

The assignment procedure, following the reference implementation:

1. Take the full 90-feature NARDINI+ z-score vector (36 patterning followed by 54
   compositional).
2. Clip it to the range [-3, +3]. The centroids were built from clipped vectors,
   so this keeps a few extreme features from dominating the distance.
3. Compute the squared Euclidean distance to each of the 30 centroids.
4. Assign the sequence to the nearest one.

The reported ``separation`` is the gap between the nearest and the next-nearest
centroid distance, which is a useful confidence measure: a sequence sitting
between two grammars has a small separation and should not be treated as firmly
belonging to either.

.. note::
   The reference implementation computes this gap using ``100`` as a sentinel for
   "this entry is the minimum", so a true gap larger than 100 would be reported as
   exactly 100. sparrow reports the true gap. The distinction is unlikely to arise in
   practice: a clipped z-vector can be constructed with a separation of up to 167, but
   the largest among the 24,508 human IDRs is 86. Cluster assignments are identical
   either way.

.. important::
   The centroids are defined in **human** NARDINI+ z-score space. For the
   compositional half of the vector to be on the right scale, the background
   should be the human IDRome one (``load_reference_background('human')``). You
   *can* assign against a different background - the reference implementation
   allows it - but the further your background is from the human IDRome, the less
   the cluster labels mean.

How far is too far?
-------------------
Nearest-centroid assignment never abstains: every sequence gets a label,
including one that looks nothing like a human IDR. Three numbers on
:class:`GINAssignment` are there to tell you when not to believe it.

``separation``
    Gap to the runner-up cluster. Small means the sequence sits *between* two
    grammars, so the single label is arbitrary even if the sequence is otherwise
    perfectly typical. Half of the human IDRs are below 5.0 and a quarter below
    2.2. Check :meth:`~GINAssignment.ranked_clusters`.

``n_saturated``
    How many of the 90 features were pinned at the +/-3 clip. A clipped feature
    no longer says how extreme it is, only that it is beyond 3. Every bundled
    centroid lies within about -2.3 to 3.0, so a sequence with many saturated
    features is outside the range any centroid describes.

``composition_rms_z``
    The most direct answer to "is this sequence anything like a human IDR?". The
    54 compositional features are z-scored against the reference IDRome, so a
    sequence drawn from that population has z ~ N(0, 1) per feature and an RMS
    near 1. Half of the human IDRs lie between **0.65 and 1.0** and 95% are below
    **1.6**. A uniformly random sequence is typically about 1.4, and homopolymers
    run from about 3 to over 400. This is computed before clipping, so it is not
    capped.

    Note that distance to the nearest centroid is *not* a usable absolute
    measure of typicality. A typical human IDR sits about twice as far from its
    nearest centroid as the centroids sit from each other, because the centroids
    are cluster means rather than members. Distances are only meaningful compared
    between sequences.

:attr:`GINAssignment.is_typical` combines the last two into a coarse screen, and
says nothing about ``separation``. It is a
heuristic for triage, not a statistical test: the published analysis does not
define an outlier criterion, and sparrow does not invent one. Treat a sequence it
flags as unclustered rather than as a member of whatever cluster happened to be
nearest.

This matters most for non-human sequences. A yeast or plant IDR scored against
the human background can be extreme on many compositional features at once,
saturating them and pushing the vector outside the space the centroids cover. In
that regime the *patterning* half of the vector is still perfectly meaningful -
it compares the sequence with shuffles of itself and involves no reference set at
all - but the GIN label is not.
"""

import copy
import csv
import json
import numbers
import os
import warnings

import numpy as np

from sparrow.nardini.composition import COMPOSITION_FEATURE_NAMES
from sparrow.nardini.groups import DEFAULT_TYPESET, patterning_feature_names
from sparrow.nardini.patterning import (
    DEFAULT_BACKEND,
    DEFAULT_BLOB_SIZE,
    DEFAULT_MIN_FRACTION,
    recorded_settings,
    resolve_null_method,
)
from sparrow.sparrow_exceptions import SparrowException, SparrowWarning

__all__ = [
    "GIN_CLIP",
    "GIN_REFERENCES",
    "DEFAULT_GIN_REFERENCE",
    "GINReference",
    "GINAssignment",
    "load_gin_reference",
    "gin_cluster_definitions",
    "assign_gin_clusters",
]

#: NARDINI+ z-scores are clipped to +/- this value before distances are computed,
#: because the centroids were derived from clipped vectors.
GIN_CLIP = 3.0

#: A sequence drawn from the same population as the background has compositional
#: z-scores distributed roughly as N(0, 1), so their RMS is about 1. Of the human
#: IDRs, 95% are below 1.6; homopolymers run from about 3 to over 400. Above this,
#: treat a GIN label as an extrapolation - see :attr:`GINAssignment.is_typical`.
TYPICAL_COMPOSITION_RMS_Z = 2.0

#: A clipped feature only says that a value is beyond the clip, not how far. With
#: more than this many, a sequence is outside the range the centroids describe.
TYPICAL_MAX_SATURATED = 5

#: The bundled human GIN references, mapping the name you pass to
#: :func:`load_gin_reference` onto a one-line summary. Each is named after the null
#: method of the vectors its centroids were fit to, which is how the matching one is
#: found when vectors are assigned without naming a reference.
GIN_REFERENCES = {
    "analytical": "human GIN centroids for vectors with the analytical null (default)",
    "scramble": "human GIN centroids for vectors with the scramble null",
}

#: The human reference used unless another is requested.
DEFAULT_GIN_REFERENCE = "analytical"

#: On-disk format version for GINReference.save / .load
_REFERENCE_FORMAT_VERSION = 3

#: Bundled ``(centroid file, cluster definition file)`` for each reference.
_REFERENCE_FILES = {
    "analytical": (
        "nardini/gin_centroids_human_analytical_v1.npz",
        "nardini/gin_cluster_definitions_human_analytical_v1.csv",
    ),
    "scramble": (
        "nardini/gin_centroids_human_scramble_v1.npz",
        "nardini/gin_cluster_definitions_human_scramble_v1.csv",
    ),
}


def _archive_score_space(archive):
    """The backend and null method a saved reference's centroids were fit with.

    Archives record this in three ways. Format 1 has no null method, and its
    centroids always come from scrambles. Format 2 has the null method in the
    backend's name, as in ``'nardini_scramble'``. Format 3, which :meth:`GINReference.save`
    writes, has it separately.

    Parameters
    ----------
    archive : numpy.lib.npyio.NpzFile
        An open reference archive.

    Returns
    -------
    tuple of str
        ``(backend, null_method)``.
    """
    backend = str(archive["backend"]) if "backend" in archive.files else DEFAULT_BACKEND
    format_version = int(archive["format_version"]) if "format_version" in archive.files else 1

    if format_version < 2:
        return backend, "scramble"
    if backend.endswith("_scramble"):
        return backend.removesuffix("_scramble"), "scramble"

    null_method = str(archive["null_method"]) if "null_method" in archive.files else None
    return backend, resolve_null_method(null_method)


class GINReference:
    """A set of GIN cluster centroids and their descriptions.

    Load the bundled human ones with :func:`load_gin_reference`, or build your own
    with :func:`~sparrow.nardini.clustering.build_gin_reference`, rather than
    constructing one directly.

    Attributes
    ----------
    feature_names : tuple of str
        The 90 NARDINI+ feature names, in the order the centroid columns use.
    clusters : numpy.ndarray
        Cluster identifiers (0-29).
    centroids : numpy.ndarray
        Array of shape ``(30, 90)`` of centroid coordinates.
    descriptions : dict
        Mapping from cluster number to its description.
    num_idrs : dict
        Mapping from cluster number to the number of IDRs assigned to it - for the
        bundled references, out of the 24,508 human IDRs.
    metadata : dict
        Provenance and citation information.
    backend : str
        The patterning statistic the centroids live in. ``'nardini'`` for the
        bundled references. A reference built with
        :func:`~sparrow.nardini.clustering.build_gin_reference` records whichever
        backend produced its vectors, and
        :func:`assign_gin_clusters` refuses to mix the two.
    null_method : str
        The null method those vectors were z-scored with, ``'analytical'`` or
        ``'scramble'``. It is checked in the same way.
    settings : dict or None
        The ``typeset``, ``min_fraction`` and (for ``'nardini'``) ``blob_size`` those
        vectors were computed with, checked in the same way. None if they were not
        recorded, as for a reference built from a plain array. There is then
        nothing to check.
    """

    def __init__(
        self,
        feature_names,
        clusters,
        centroids,
        descriptions=None,
        num_idrs=None,
        metadata=None,
        backend=DEFAULT_BACKEND,
        null_method=None,
        settings=None,
    ):
        self.feature_names = tuple(str(name) for name in feature_names)
        self.clusters = np.asarray(clusters, dtype=int)
        self.centroids = np.asarray(centroids, dtype=np.float64)
        self.descriptions = dict(descriptions or {})
        self.num_idrs = dict(num_idrs or {})
        self.metadata = dict(metadata or {})
        self.backend = str(backend)
        self.null_method = resolve_null_method(null_method)
        self.settings = None if settings is None else dict(settings)

        if self.centroids.shape != (self.clusters.size, len(self.feature_names)):
            raise SparrowException(
                f"GIN centroid matrix shape {self.centroids.shape} does not match "
                f"{self.clusters.size} clusters x {len(self.feature_names)} features"
            )

    def __len__(self):
        return int(self.clusters.size)

    def __repr__(self):
        return f"GINReference|{len(self)} clusters|{len(self.feature_names)} features"

    # .................................................................
    #
    def save(self, filename, compressed=True):
        """Save this reference to a NumPy ``.npz`` archive.

        Worth doing: it keeps a set of results comparable, since re-clustering with
        a different seed gives different (equally valid) centroids. It also saves
        computing the NARDINI+ vectors again, which for a whole IDRome takes far
        longer than the clustering, and hours if they were made from scrambles.

        Parameters
        ----------
        filename : str or os.PathLike
            Destination path. A ``.npz`` extension is added if absent.
        compressed : bool, optional
            Use ``np.savez_compressed``. Default True.

        Returns
        -------
        str
            The path actually written.
        """
        filename = os.fspath(filename)
        if not filename.endswith(".npz"):
            filename = f"{filename}.npz"

        width = max(len(name) for name in self.feature_names)

        # Explicit keywords rather than **payload - see the note in
        # sparrow.nardini.background.NardiniBackground.save.
        saver = np.savez_compressed if compressed else np.savez
        saver(
            filename,
            feature_names=np.asarray(self.feature_names, dtype=f"<U{width}"),
            clusters=self.clusters,
            centroids=self.centroids,
            backend=np.asarray(self.backend),
            null_method=np.asarray(self.null_method),
            format_version=np.asarray(_REFERENCE_FORMAT_VERSION),
            # JSON rather than pickled dicts, so the archive loads with
            # allow_pickle=False. Integer keys become strings and are restored.
            descriptions_json=np.asarray(json.dumps({str(k): v for k, v in self.descriptions.items()})),
            num_idrs_json=np.asarray(json.dumps({str(k): int(v) for k, v in self.num_idrs.items()})),
            metadata_json=np.asarray(json.dumps(self.metadata)),
            settings_json=np.asarray(json.dumps(self.settings)),
        )

        return filename

    @classmethod
    def load(cls, filename):
        """Load a reference previously written by :meth:`save`.

        Parameters
        ----------
        filename : str or os.PathLike
            Path to a ``.npz`` archive.

        Returns
        -------
        GINReference

        Raises
        ------
        sparrow.sparrow_exceptions.SparrowException
            If the file is missing or was not written by :meth:`save`.
        """
        filename = os.fspath(filename)
        if not os.path.isfile(filename):
            raise SparrowException(f"No such GIN reference file: {filename}")

        with np.load(filename, allow_pickle=False) as data:
            missing = {"feature_names", "clusters", "centroids"} - set(data.files)
            if missing:
                raise SparrowException(
                    f"{filename} does not look like a saved GIN reference "
                    f"(missing {sorted(missing)}). Archives are written by "
                    "GINReference.save()."
                )

            def load_json(key):
                return json.loads(str(data[key])) if key in data.files else {}

            backend, null_method = _archive_score_space(data)
            return cls(
                feature_names=[str(name) for name in data["feature_names"]],
                clusters=data["clusters"],
                centroids=data["centroids"],
                descriptions={int(k): v for k, v in load_json("descriptions_json").items()},
                num_idrs={int(k): v for k, v in load_json("num_idrs_json").items()},
                metadata=load_json("metadata_json"),
                backend=backend,
                null_method=null_method,
                # absent from files saved before the settings were recorded
                settings=load_json("settings_json") or None,
            )

    # .................................................................
    #
    def describe(self, cluster):
        """Return the description of one cluster.

        Parameters
        ----------
        cluster : int
            Cluster number.

        Returns
        -------
        str
            The description, or ``'(no description available)'`` if unknown.
        """
        return self.descriptions.get(int(cluster), "(no description available)")

    def definitions(self):
        """Return the cluster definitions as a list of plain dictionaries.

        Returns
        -------
        list of dict
            One entry per cluster, with keys ``cluster``, ``description`` and
            ``num_idrs``, ordered by cluster number.

        Examples
        --------
        >>> load_gin_reference().definitions()[7]["description"]
        'D/E-tracts'
        """
        return [
            {
                "cluster": int(cluster),
                "description": self.describe(cluster),
                "num_idrs": self.num_idrs.get(int(cluster)),
            }
            for cluster in self.clusters
        ]

    @property
    def separation_scale(self):
        """Median *squared* distance from each centroid to its nearest neighbour.

        Squared Euclidean, so it is directly comparable to the distances reported
        by :func:`assign_gin_clusters` and
        :func:`~sparrow.nardini.clustering.compare_gin_references`, which use the
        same convention. About 17.8 for each bundled human reference.

        Describes how tightly packed the cluster structure is.

        .. warning::
           This is **not** a threshold for judging whether a sequence belongs to
           its assigned cluster. A typical human IDR sits about twice this far
           from its nearest centroid, because centroids are cluster means rather
           than members. Use
           :attr:`GINAssignment.composition_rms_z` for that question.

        Returns
        -------
        float
        """
        differences = self.centroids[:, None, :] - self.centroids[None, :, :]
        distances = np.nansum(differences**2, axis=2)
        np.fill_diagonal(distances, np.inf)
        return float(np.median(np.min(distances, axis=1)))

    def to_dataframe(self):
        """Return the cluster definitions as a pandas DataFrame.

        Convenience only - :meth:`definitions` gives the same information
        without needing pandas.

        Returns
        -------
        pandas.DataFrame
            Indexed by cluster number, with ``description`` and ``num_idrs``
            columns.
        """
        import pandas as pd

        frame = pd.DataFrame(self.definitions())
        return frame.set_index("cluster")


_REFERENCE_CACHE: dict[str, GINReference] = {}


def load_gin_reference(name=DEFAULT_GIN_REFERENCE):
    """Load one of the bundled human GIN references.

    Parameters
    ----------
    name : str, optional
        Which centroids, one of :data:`GIN_REFERENCES`: ``'analytical'`` (default)
        for vectors with the analytical null, or ``'scramble'`` for vectors with
        the scramble null. See the module docstring for where they come from.

    Returns
    -------
    GINReference
        The 30 centroids, with their descriptions and IDR counts, as a copy of your
        own, so changing it does not change the one sparrow uses.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If ``name`` is not a bundled reference, if the bundled data files are
        missing, or if their feature order does not match sparrow's NARDINI+
        feature definitions.

    Notes
    -----
    Both sets are derived from the GIN resource, under its MIT licence. Please cite
    Ruff et al. (2026) if you use either - see ``sparrow/data/nardini/SOURCES.md``.

    Examples
    --------
    >>> reference = load_gin_reference()
    >>> len(reference)
    30
    >>> reference.describe(7)
    'D/E-tracts'
    >>> load_gin_reference("scramble").null_method
    'scramble'
    """
    key = str(name).strip().lower()
    if key not in GIN_REFERENCES:
        raise SparrowException(f"No bundled GIN reference called '{name}'. Available: {sorted(GIN_REFERENCES)}.")

    if key not in _REFERENCE_CACHE:
        _REFERENCE_CACHE[key] = _read_bundled_reference(key)

    return copy.deepcopy(_REFERENCE_CACHE[key])


def _read_bundled_reference(key):
    """Read one of the bundled human GIN references from its data files.

    Parameters
    ----------
    key : str
        One of :data:`GIN_REFERENCES`.

    Returns
    -------
    GINReference

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If the data files are missing or their feature order is not sparrow's.
    """
    import sparrow

    centroid_file, definition_file = _REFERENCE_FILES[key]
    centroid_path = sparrow.data_path(centroid_file)
    if not os.path.isfile(centroid_path):
        raise SparrowException(
            f"Bundled GIN centroid file is missing: {centroid_path}. Reinstall sparrow, "
            "or regenerate it with the scripts in devtools/scripts/."
        )

    with np.load(centroid_path, allow_pickle=False) as data:
        backend, null_method = _archive_score_space(data)
        feature_names = [str(x) for x in data["feature_names"].tolist()]
        clusters = np.asarray(data["clusters"], dtype=int)
        centroids = np.asarray(data["centroids"], dtype=np.float64)
        metadata = json.loads(str(data["metadata_json"])) if "metadata_json" in data else {}

    # the centroids are only meaningful if our feature order still matches theirs
    expected = list(patterning_feature_names("8")) + list(COMPOSITION_FEATURE_NAMES)
    if feature_names != expected:
        raise SparrowException(
            "The bundled GIN centroids do not match sparrow's NARDINI+ feature "
            f"order ({len(feature_names)} vs {len(expected)} features). This "
            "should not happen; please report it."
        )

    descriptions, num_idrs = {}, {}
    with open(sparrow.data_path(definition_file), newline="") as handle:
        for row in csv.DictReader(handle):
            cluster = int(row["cluster"])
            descriptions[cluster] = row["description"]
            num_idrs[cluster] = int(row["num_idrs"])

    return GINReference(
        feature_names=feature_names,
        clusters=clusters,
        centroids=centroids,
        descriptions=descriptions,
        num_idrs=num_idrs,
        backend=backend,
        null_method=null_method,
        metadata=metadata,
        # build_corrected_gin_reference.py leaves all three at their defaults
        settings=recorded_settings(backend, DEFAULT_TYPESET, DEFAULT_BLOB_SIZE, DEFAULT_MIN_FRACTION),
    )


def _resolve_reference(reference, null_method="analytical"):
    """Turn a ``reference`` argument into a GINReference.

    Parameters
    ----------
    reference : GINReference, str or None
        A reference object, the name of a bundled one, or None for the bundled one
        that matches ``null_method``.
    null_method : {'analytical', 'scramble'}, optional
        The null method of the vectors the reference is for. Default
        ``'analytical'``, which is also sparrow's default for vectors.

    Returns
    -------
    GINReference
    """
    if reference is None:
        # each bundled reference is named after the null method it goes with
        return load_gin_reference(null_method)
    if isinstance(reference, str):
        return load_gin_reference(reference)
    return reference


def gin_cluster_definitions(as_dataframe=False, reference=None):
    """Return the 30 human GIN cluster definitions.

    Parameters
    ----------
    as_dataframe : bool, optional
        If True, return a pandas DataFrame indexed by cluster number. Default
        False, which returns plain dictionaries and needs no pandas.
    reference : GINReference or str, optional
        Whose definitions: a reference object, or the name of a bundled one.
        Default the analytical human reference. The bundled references share their
        descriptions; ``num_idrs`` counts the human IDRs assigned to each cluster by
        that reference's centroids.

    Returns
    -------
    list of dict or pandas.DataFrame
        One entry per cluster with ``cluster``, ``description`` and ``num_idrs``.

    Examples
    --------
    >>> definitions = gin_cluster_definitions()
    >>> definitions[7]["description"]
    'D/E-tracts'
    >>> definitions[7]["num_idrs"]
    752
    """
    resolved = _resolve_reference(reference)
    if as_dataframe:
        return resolved.to_dataframe()
    return resolved.definitions()


class GINAssignment:
    """GIN cluster assignments for a set of sequences.

    Returned by :func:`assign_gin_clusters`.

    The description of each assigned cluster is available as the
    :attr:`descriptions` property documented below.

    Attributes
    ----------
    names : tuple of str
        Sequence identifiers.
    clusters : numpy.ndarray
        Assigned cluster number per sequence.
    distances : numpy.ndarray
        Squared Euclidean distance to the assigned centroid.
    separations : numpy.ndarray
        Gap between the nearest and next-nearest centroid distance. Small values
        mean the sequence sits between two grammars.
    all_distances : numpy.ndarray
        Array of shape ``(n_sequences, 30)`` of distances to every centroid.
    reference : GINReference
        The reference used.
    n_saturated : numpy.ndarray
        How many of each sequence's 90 features were pinned at the +/-3 clip.
    composition_rms_z : numpy.ndarray
        Root-mean-square of each sequence's 54 compositional z-scores, before
        clipping: how far its composition sits from the reference IDRome (95% of
        human IDRs are below 1.6).
    """

    def __init__(
        self,
        names,
        clusters,
        distances,
        separations,
        all_distances,
        reference,
        n_saturated=None,
        composition_rms_z=None,
    ):
        self.names = tuple(names)
        self.clusters = np.asarray(clusters, dtype=int)
        self.distances = np.asarray(distances, dtype=np.float64)
        self.separations = np.asarray(separations, dtype=np.float64)
        self.all_distances = np.asarray(all_distances, dtype=np.float64)
        self.reference = reference
        self.n_saturated = (
            np.zeros(len(self.names), dtype=int) if n_saturated is None else np.asarray(n_saturated, dtype=int)
        )
        self.composition_rms_z = (
            np.full(len(self.names), np.nan)
            if composition_rms_z is None
            else np.asarray(composition_rms_z, dtype=np.float64)
        )

    @property
    def descriptions(self):
        """Description of each assigned cluster."""
        return tuple(self.reference.describe(c) for c in self.clusters)

    def __len__(self):
        return len(self.names)

    def __iter__(self):
        """Iterate over per-sequence result dictionaries."""
        return iter(self.records())

    def __repr__(self):
        return f"GINAssignment|{len(self)} sequences"

    # .................................................................
    #
    @property
    def is_typical(self):
        """Whether each sequence is IDR-like enough for its GIN label to mean much.

        A coarse screen, True when **both**:

        * :attr:`composition_rms_z` is at most
          :data:`TYPICAL_COMPOSITION_RMS_Z` (2.0), i.e. the sequence's
          composition is broadly consistent with the reference IDRome; and
        * no more than :data:`TYPICAL_MAX_SATURATED` (5) of the 90 features were
          clipped at the +/-3 bound (:attr:`n_saturated`).

        This is a heuristic for triage, not a statistical test - the published
        analysis defines no outlier criterion. Treat a flagged sequence as
        unclustered rather than as a member of whatever cluster was nearest, and
        look at :meth:`ranked_clusters` before deciding.

        Returns
        -------
        numpy.ndarray of bool
        """
        composition_ok = ~(self.composition_rms_z > TYPICAL_COMPOSITION_RMS_Z)
        return composition_ok & (self.n_saturated <= TYPICAL_MAX_SATURATED)

    # .................................................................
    #
    def records(self):
        """Return the assignments as a list of plain dictionaries.

        Returns
        -------
        list of dict
            One per sequence, with keys ``name``, ``cluster``, ``description``,
            ``distance``, ``separation``, ``n_saturated``,
            ``composition_rms_z`` and ``is_typical``.
        """
        typical = self.is_typical
        return [
            {
                "name": self.names[index],
                "cluster": int(self.clusters[index]),
                "description": self.descriptions[index],
                "distance": float(self.distances[index]),
                "separation": float(self.separations[index]),
                "n_saturated": int(self.n_saturated[index]),
                "composition_rms_z": float(self.composition_rms_z[index]),
                "is_typical": bool(typical[index]),
            }
            for index in range(len(self))
        ]

    def to_dataframe(self):
        """Return the assignments as a pandas DataFrame.

        Convenience only - :meth:`records` gives the same information without
        needing pandas.

        Returns
        -------
        pandas.DataFrame
            Indexed by sequence name.
        """
        import pandas as pd

        frame = pd.DataFrame(self.records())
        return frame.set_index("name")

    def ranked_clusters(self, name_or_index, n=5):
        """Return the nearest clusters for one sequence, closest first.

        Useful when ``separation`` is small and the single best cluster is not
        the whole story.

        Parameters
        ----------
        name_or_index : str or int
            Which sequence to report on.
        n : int, optional
            How many clusters to return. Default 5.

        Returns
        -------
        list of tuple
            ``(cluster, description, distance)``, nearest first.

        Raises
        ------
        sparrow.sparrow_exceptions.SparrowException
            If the requested sequence name is not present, or ``n`` is not a whole
            number of at least 0.
        """
        check_cluster_count(n, "n")

        if isinstance(name_or_index, str):
            if name_or_index not in self.names:
                raise SparrowException(f"No sequence named '{name_or_index}' in this assignment.")
            index = self.names.index(name_or_index)
        else:
            index = int(name_or_index)

        row = self.all_distances[index]
        order = np.argsort(row)[:n]
        return [
            (
                int(self.reference.clusters[i]),
                self.reference.describe(self.reference.clusters[i]),
                float(row[i]),
            )
            for i in order
        ]


def check_cluster_count(count, name):
    """Check how many clusters are to be listed, before any are.

    A negative number would otherwise slice the list from its other end, and give
    nearly every cluster.

    Parameters
    ----------
    count : int
        The number of clusters.
    name : str
        The argument it was given as, for the error message.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If ``count`` is not a whole number of at least 0.
    """
    if not isinstance(count, numbers.Integral) or isinstance(count, bool) or count < 0:
        raise SparrowException(f"{name} must be a whole number of clusters, at least 0, not {count!r}")


def _check_same_score_space(backend, null_method, reference):
    """Check that vectors were computed the way a reference's centroids were.

    Parameters
    ----------
    backend : str
        The vectors' patterning backend.
    null_method : str
        The vectors' null method.
    reference : GINReference
        The centroids they are to be assigned to.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If either differs, with what to do about it.
    """
    if backend == reference.backend and null_method == reference.null_method:
        return

    options = [
        f"recompute with nardini_vectors(..., backend='{reference.backend}', null_method='{reference.null_method}')",
        "build a reference from vectors like these with build_gin_reference()",
    ]
    if backend == DEFAULT_BACKEND:
        # only the null method differs, and a bundled reference exists for each
        options.insert(0, f"pass reference='{null_method}', which matches these vectors")

    raise SparrowException(
        f"Cannot assign a '{backend}' vector with the {null_method} null against centroids defined in "
        f"'{reference.backend}' space with the {reference.null_method} null - the scores are on different "
        f"scales, so the labels would be meaningless. Either {', or '.join(options)}."
    )


def _setting_differences(settings, other_settings):
    """Describe the recorded settings on which two sets of vectors differ.

    Parameters
    ----------
    settings, other_settings : dict or None
        As made by :func:`~sparrow.nardini.patterning.recorded_settings`, for two
        sets of vectors that share a backend. None if they were not recorded.

    Returns
    -------
    tuple of str
        The differing settings with the first set's values and with the second's, such
        as ``('blob_size=10', 'blob_size=5')``. Both are empty if nothing differs, or
        if either set's settings were not recorded.
    """
    if settings is None or other_settings is None:
        return "", ""

    different = [name for name in settings if settings[name] != other_settings.get(name)]
    return (
        ", ".join(f"{name}={settings[name]!r}" for name in different),
        ", ".join(f"{name}={other_settings.get(name)!r}" for name in different),
    )


def _check_same_settings(settings, reference):
    """Check that vectors were computed with the settings a reference was built with.

    Parameters
    ----------
    settings : dict or None
        The vectors' settings.
    reference : GINReference
        The centroids they are to be assigned to.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If any differs, naming it and both values.
    """
    used, needed = _setting_differences(settings, reference.settings)
    if used:
        raise SparrowException(
            f"Cannot assign vectors computed with {used} against centroids built with {needed} - their "
            f"patterning features measure different things, so the labels would be meaningless. Either "
            f"recompute with nardini_vectors(..., {needed}), or build a reference from vectors like these "
            "with build_gin_reference()."
        )


def assign_gin_clusters(result, reference=None, clip=GIN_CLIP):
    """Assign sequences to their nearest GIN cluster.

    Parameters
    ----------
    result : NardiniResult or numpy.ndarray
        Either a :class:`~sparrow.nardini.vectors.NardiniResult` computed *with* a
        compositional background, or a raw array of shape ``(n_sequences, 90)`` /
        ``(90,)`` of NARDINI+ z-scores in canonical feature order. A reference built
        from patterning features alone takes vectors without a background instead.
    reference : GINReference or str, optional
        Reference centroids: a :class:`GINReference`, or the name of a bundled
        one (see :data:`GIN_REFERENCES`). Defaults to the bundled centroids that
        match the vectors' null method: ``'analytical'``, or ``'scramble'`` for
        vectors made from scrambles. An array does not record its null method, so
        name the reference when passing one.
    clip : float, optional
        Clip z-scores to ``[-clip, +clip]`` before computing distances. Default
        3.0, matching how the centroids were built. Pass None to disable, though
        that is not recommended - a couple of extreme compositional features can
        otherwise dominate the distance entirely.

    Returns
    -------
    GINAssignment
        Cluster assignments, distances and separations.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If ``result`` has no compositional block and the reference needs one (the
        bundled ones do), if its backend, null method, typeset, window size or
        abundance threshold is not the reference's, if its width does not match the
        reference, or if it contains NaN.

    Warns
    -----
    sparrow.sparrow_exceptions.SparrowWarning
        If ``result`` is an array and no ``reference`` is given, since the
        analytical centroids then have to be assumed.

    See Also
    --------
    sparrow.nardini.background.load_reference_background : Get the human
        background the centroids were defined against.
    gin_cluster_definitions : What each cluster means.

    Examples
    --------
    >>> from sparrow.nardini import (                            # doctest: +SKIP
    ...     load_reference_background, nardini_vectors, assign_gin_clusters
    ... )
    >>> background = load_reference_background("human")          # doctest: +SKIP
    >>> result = nardini_vectors("my_idrs.fasta", background=background)  # doctest: +SKIP
    >>> assign_gin_clusters(result).to_dataframe()               # doctest: +SKIP
    """
    # accept either a NardiniResult or a bare array
    if hasattr(result, "zscores"):
        # Results saved before analytical scoring always used the sampled null.
        null_method = getattr(result, "null_method", "scramble")
        reference = _resolve_reference(reference, null_method)

        has_composition = getattr(result, "has_composition", False)
        if not has_composition and set(COMPOSITION_FEATURE_NAMES) <= set(reference.feature_names):
            raise SparrowException(
                "GIN cluster assignment needs the full 90-feature NARDINI+ vector, "
                "but this result has only the patterning block. Recompute with a "
                "compositional background, e.g. nardini_vectors(..., "
                "background=load_reference_background('human'))."
            )

        # Centroids live in the space of whatever statistic produced them.
        # Assigning a vector from a different backend would compare quantities on
        # entirely different scales and return meaningless-but-plausible labels,
        # so the two must agree. The bundled references are 'nardini', which is
        # why assigning an 'iwd' vector against them is refused - but a reference
        # you built yourself from 'iwd' vectors accepts them happily.
        backend = getattr(result, "backend", DEFAULT_BACKEND)
        _check_same_score_space(backend, null_method, reference)
        _check_same_settings(getattr(result, "settings", None), reference)

        vectors = np.atleast_2d(np.asarray(result.zscores, dtype=np.float64))
        names = list(result.names)
    else:
        vectors = np.atleast_2d(np.asarray(result, dtype=np.float64))
        names = [f"seq_{i}" for i in range(vectors.shape[0])]
        if reference is None:
            warnings.warn(
                "An array of z-scores does not record how they were computed, so they are assumed to use "
                "the analytical null. Pass reference='analytical' to confirm that, or reference='scramble' "
                "if they were computed from scrambles.",
                SparrowWarning,
                stacklevel=2,
            )
        reference = _resolve_reference(reference)
        has_composition = vectors.shape[1] >= len(COMPOSITION_FEATURE_NAMES)

    n_features = len(reference.feature_names)
    if vectors.shape[1] != n_features:
        raise SparrowException(
            f"Expected {n_features} NARDINI+ features for GIN assignment but got "
            f"{vectors.shape[1]}. The vector must hold the reference's features, in the same order. For "
            "the bundled references they are the 36 patterning features followed by the 54 compositional "
            "features."
        )

    # sparrow reports a feature it cannot score as 0.0, so a NaN is a value that went
    # missing elsewhere. Left out of the distance, it would make every centroid look
    # closer, and a vector of nothing but NaN would match them all perfectly.
    has_nan = np.isnan(vectors).any(axis=1)
    if has_nan.any():
        raise SparrowException(
            f"{np.count_nonzero(has_nan)} of {len(names)} vectors contain NaN, the first being "
            f"'{names[int(np.argmax(has_nan))]}'. Leave them out, or set a feature that could not be scored "
            "to 0.0, as sparrow does."
        )

    # How far is this sequence from the population the background describes?
    # The 54 compositional features are standardized against that population, so
    # a member of it has z ~ N(0, 1) per feature and an RMS near 1. Computed on
    # the UNCLIPPED vector, since clipping would cap exactly the signal we want.
    # Patterning-only vectors have no compositional block to measure.
    if has_composition:
        composition_block = vectors[:, -len(COMPOSITION_FEATURE_NAMES) :]
        composition_rms_z = np.sqrt(np.mean(composition_block**2, axis=1))
    else:
        composition_rms_z = np.full(vectors.shape[0], np.nan)

    # count how many features are extreme enough to be pinned at the clip bound.
    # Those features carry no positional information once clipped, so a sequence
    # with many of them sits outside the region the centroids describe and its
    # assignment is an extrapolation rather than a lookup.
    if clip is not None:
        bound = abs(clip)
        n_saturated = np.count_nonzero(np.abs(vectors) >= bound, axis=1)
        vectors = np.clip(vectors, -bound, bound)
    else:
        n_saturated = np.zeros(vectors.shape[0], dtype=int)

    # squared Euclidean distance to every centroid; nan-tolerant so that a reference
    # with no value for some feature still gives a distance over the others
    diff = reference.centroids[None, :, :] - vectors[:, None, :]
    all_distances = np.nansum(diff**2, axis=2)

    best = np.argmin(all_distances, axis=1)
    clusters = reference.clusters[best]
    distances = all_distances[np.arange(vectors.shape[0]), best]

    # separation = gap to the next-nearest *distinct* centroid distance
    separations = np.empty(vectors.shape[0], dtype=np.float64)
    for row in range(vectors.shape[0]):
        ordered = np.sort(all_distances[row])
        runner_up = ordered[ordered > ordered[0]]
        separations[row] = float(runner_up[0] - ordered[0]) if runner_up.size else 0.0

    return GINAssignment(
        names=names,
        clusters=clusters,
        distances=distances,
        separations=separations,
        all_distances=all_distances,
        reference=reference,
        n_saturated=n_saturated,
        composition_rms_z=composition_rms_z,
    )
