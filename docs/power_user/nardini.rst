NARDINI / NARDINI+ (``sparrow.nardini``)
========================================

`NARDINI <https://www.sciencedirect.com/science/article/pii/S0022283621006100>`_
asks a specific question about an intrinsically disordered region: **are its
residues arranged non-randomly?** It coarse-grains the amino acids into a handful
of biophysical types and, for each type and each pair of types, compares the
observed sequence against scrambled versions of itself. Because scrambling
preserves composition exactly, the result isolates *patterning* from
*composition*.

NARDINI+ adds a second block of features describing composition itself, scored
against a reference set of IDRs. On top of that, the **GIN** resource groups the
human IDRome into 30 clusters of shared molecular grammar, and this module can
assign new sequences to them.

Two options control how patterning is scored: ``backend``, which chooses what is
measured, and ``null_method``, which chooses whether z-scores are exact (the default) or
estimated from random scrambles, as the original NARDINI does.
:ref:`nardini-patterning-options` explains both.

It replaces sparrow's older ``sequence_analysis.grammar`` module, which has now
been removed -- see :ref:`nardini-migration`.

.. tip::
   Two worked example notebooks live in ``examples/`` in the repository, both
   executed against a real human IDR:

   * ``nardini_from_protein_objects.ipynb`` -- the single-sequence interface,
     via ``Protein.nardini``.
   * ``nardini_module.ipynb`` -- the batch interface: building your own
     compositional background, scoring a set of sequences, and GIN assignment
     across a dataset.

.. contents:: On this page
   :local:
   :depth: 2

.. note::
   Working on the module rather than with it? ``sparrow/nardini/architecture.md``
   describes how the files fit together, how they connect to ``Protein``, and the
   invariants that are not obvious from any single file.

From a ``Protein``
------------------

For a single sequence, everything is reachable from ``protein.nardini``, which
:doc:`../protein/nardini` covers:

.. code-block:: python

   from sparrow import Protein

   p = Protein("MENDPRVRKFASDGAQWAIKWQKKSSGSPRNTTASSGEKSSDRPRSTSSGRRSSASS")
   p.nardini.vector()        # 90-feature NARDINI+ vector
   p.nardini.gin_cluster()   # nearest human GIN grammar

This page is about NARDINI+ for sets of sequences, and about what the numbers
mean.

The batch workflow
------------------

.. code-block:: python

   from sparrow.nardini import load_reference_background, nardini_vectors

   # 1. get a compositional background -- published, or built from your own IDRs
   background = load_reference_background("human")

   # 2. compute NARDINI+ vectors for the IDRs you care about
   result = nardini_vectors(
       "my_idrs.fasta",
       background=background,
   )

   result.to_table()                    # 90 columns, one row per IDR
   result.top_features("IDR1", n=5)     # the most non-random features

   # 3. optionally, assign each IDR to a human GIN cluster
   result.gin_clusters().records()

.. important::
   Only the **compositional** half of a NARDINI+ vector uses the background. The
   **patterning** half is z-scored against scrambles of each individual sequence,
   so it needs no external reference at all. If you only want patterning
   features, omit ``background`` and you will get a 36-feature vector.

Step 1 -- getting a background
------------------------------

Published per-species backgrounds
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

sparrow bundles the per-species IDRome backgrounds from the GIN resource -- the
same tables the official NARDINI+ notebook downloads at runtime. Using one makes
your compositional z-scores directly comparable to published NARDINI+ values:

.. code-block:: python

   from sparrow.nardini import load_reference_background

   background = load_reference_background("human")

Available species keys: ``human``, ``mouse``, ``rat``, ``xenopus``, ``fly``,
``zebrafish``, ``yeast``, ``worm``, ``arabidopsis``. The Latin name works too
(``load_reference_background("Homo sapiens")``).

.. important::
   The GIN cluster centroids were defined in **human** NARDINI+ z-score space, so
   use the ``'human'`` background if you intend to assign GIN clusters (step 3).

These are redistributed under the MIT licence and **must be cited** -- see
:ref:`nardini-citations`.

Building your own
^^^^^^^^^^^^^^^^^

:func:`~sparrow.nardini.background.build_background` estimates the mean and
standard deviation of each of the 54 compositional features across a reference
set of IDRs of your choosing. The reference set defines what "typical" means, so
choose it to match the question you are asking -- a whole IDRome for "unusual for
this organism", a filtered sub-proteome for something narrower.

.. code-block:: python

   from sparrow.nardini import build_background

   # from a FASTA file
   background = build_background("idrome.fasta")

   # or from a dict of sequences / Protein objects
   background = build_background({"idr1": "MEEEKKK...", "idr2": "QQQQNNN..."})

   # or from any iterable of sequences
   background = build_background(list_of_sequences)

Useful options:

* ``min_length`` -- skip sequences shorter than this. The default of 1 keeps
  everything (matching the reference implementation); raising it is sensible if
  your IDR set contains very short fragments, whose compositional features are
  noisy.
* ``metadata`` -- free-form provenance stored with the background, e.g.
  ``{'species': 'Homo sapiens', 'idrome_version': '3'}``. Recording this matters,
  because a compositional z-score is only interpretable relative to its
  background.
* ``show_progress`` -- progress bar, worth it for a whole IDRome.

Sequences containing non-standard residues (``X``, ``U``, ``Z``, ``J``, ``B``,
``O``) are skipped, matching the reference implementation, whether they come from a
FASTA file or from Python. The counts of used and skipped sequences are recorded in
``background.metadata``.

Backgrounds are cheap to compute but worth saving so that results stay
comparable across analyses:

.. code-block:: python

   background.save("idrome_background.npz")

   from sparrow.nardini import NardiniBackground
   background = NardiniBackground.load("idrome_background.npz")

Means and standard deviations are accumulated online (Welford's algorithm), so
memory does not grow with the size of the IDRome.

How good is my background?
^^^^^^^^^^^^^^^^^^^^^^^^^^

A weak background does not fail loudly - it quietly produces z-scores you should
not believe. There are two ways to get one, and
:func:`~sparrow.nardini.background.build_background` warns about both with a
:class:`~sparrow.sparrow_exceptions.BackgroundQualityWarning`:

**Too few sequences.** The relative standard error on an estimated standard
deviation is about ``1 / sqrt(2 (n - 1))``, so at 50 sequences the per-feature
scale is only good to ~10% and at 13 sequences to ~20%. Below
:data:`~sparrow.nardini.background.MIN_RECOMMENDED_SEQUENCES` (50), sparrow warns.
The published IDRomes are built from thousands.

**Constant features.** If a feature never varies across your reference set, there
is no scale to divide by, so its z-score is reported as exactly ``0.0`` for every
sequence you ever score against it. That reads as "perfectly average" when it
actually means "unmeasurable". sparrow warns above
:data:`~sparrow.nardini.background.MAX_DEGENERATE_FRACTION` (10% of the 54
features), and records the count in ``background.metadata`` either way:

.. code-block:: python

   background.metadata["num_degenerate_features"]

For calibration: of the nine published IDRomes, seven have **zero** constant
features and two (yeast, worm) have one - so a good reference set sits at 0-2%.
Small or synthetic sets are much worse; 60 randomly-generated IDR-like sequences
give about 8 of 54, and a single sequence gives all 54.

The patch features are the usual culprits, since a patch needs an actual run of a
residue to register. If you are working from a small set and only care about
patterning, pass ``background=None`` - the patterning half never uses a background
at all, and is unaffected by any of this.

To silence the warning when you know your set is small:

.. code-block:: python

   import warnings
   from sparrow.sparrow_exceptions import SparrowWarning

   warnings.filterwarnings("ignore", category=SparrowWarning)

Step 2 -- computing NARDINI+ vectors
------------------------------------

:func:`~sparrow.nardini.vectors.nardini_vectors` accepts a FASTA path, a dict of
``{name: sequence_or_Protein}``, or an iterable of sequences:

.. code-block:: python

   result = nardini_vectors(
       {"IDR1": seq1, "IDR2": seq2},
       background=background,
   )

   result.zscores                  # (n_sequences, 90) plain ndarray
   result.feature_names            # 36 patterning names + 54 composition names
   result.patterning_zscores       # (n_sequences, 36)
   result.composition_zscores      # (n_sequences, 54)

   result.to_table()               # names attached to the array (default view)
   result.to_table(raw=True)       # the un-z-scored values
   result.vector("IDR1")           # one sequence, names attached

Results are plain NumPy, optionally with the feature names attached - see
:ref:`nardini-containers`. Nothing returns a DataFrame unless you ask for one
with ``.to_dataframe()``.

Key options:

* ``backend`` -- what the patterning features measure: ``'nardini'`` (default) or
  ``'iwd'``. See :ref:`nardini-backends`.
* ``null_method`` -- how they are z-scored: ``'analytical'`` (default, exact) or
  ``'scramble'`` (from random shuffles). See :ref:`nardini-null-methods`.
* ``num_scrambles`` -- scrambles per sequence for the ``'scramble'`` null, and only
  allowed with it. Default 10,000. The published protocol uses 100,000; 1,000 is
  usually adequate for low-complexity sequences. Cost is linear in this value.
* ``seed`` -- makes ``'scramble'`` z-scores reproducible. Each sequence is seeded
  deterministically from this value, so a given sequence's vector does not depend
  on how many other sequences were in the batch or in what order.
* ``typeset`` -- ``'8'`` (default) or ``'9'``; see below.
* ``n_processes`` -- compute across this many processes. Default 1. The result is
  bit-identical to the serial one however the work is divided, since each
  sequence's seed comes from its own text rather than its position. Measured on 64
  human IDRs (a random sample, median length 59) at 10,000 scrambles: 14.2 s
  serial, 3.9 s on four processes, 2.3 s on eight (6.1x). Use :func:`~sparrow.nardini.batch.nardini_proteins` instead if you want
  ``Protein`` objects back, or need to skip unscoreable sequences.
* ``min_fraction`` -- abundance threshold, default 0.10; see below.
* ``show_progress`` -- progress bar across sequences.

.. _nardini-patterning-options:

Choosing how patterning is scored
---------------------------------

All 36 patterning features are scored in the same way. sparrow measures how a
sequence's residues are arranged, and asks how far that is from what you would get by
shuffling the same residues at random:

.. code-block:: text

   z = (value for the sequence - mean over shuffles) / standard deviation over shuffles

Two options control this, and they are independent of each other:

* ``backend`` chooses **what is measured**: ``'nardini'`` (default) or ``'iwd'``.
* ``null_method`` chooses **how the mean and standard deviation over shuffles are
  found**: ``'analytical'`` (default), which calculates them exactly, or
  ``'scramble'``, which estimates them from random shuffles.

.. list-table::
   :header-rows: 1
   :widths: 14 17 41 28

   * - ``backend``
     - ``null_method``
     - What you get
     - GIN clusters
   * - ``'nardini'``
     - ``'analytical'``
     - **The default.** NARDINI's own statistic, with exact z-scores.
     - Yes, with the ``'analytical'`` centroids
   * - ``'nardini'``
     - ``'scramble'``
     - The same statistic, z-scored as the original NARDINI does it.
     - Yes, with the ``'scramble'`` centroids
   * - ``'iwd'``
     - ``'analytical'``
     - How clustered the residues are, with exact z-scores.
     - Only with centroids you build yourself
   * - ``'iwd'``
     - ``'scramble'``
     - How clustered the residues are, z-scored from random shuffles.
     - Only with centroids you build yourself

If you are not sure, leave both alone: the defaults are what you want for NARDINI,
NARDINI+ and GIN.

.. code-block:: python

   nardini_vectors(seqs, background=bg)                                    # the defaults
   nardini_vectors(seqs, background=bg, null_method="scramble", seed=42)   # as the original NARDINI
   nardini_vectors(seqs, background=bg, backend="iwd")                     # clustering instead

Neither option affects the 54 compositional features. Some of the other options only
matter for one choice:

* ``blob_size`` is the window size for ``'nardini'``, and the shortest sequence it can
  score. ``'iwd'`` has no window and ignores it.
* ``num_scrambles`` and ``seed`` are for ``'scramble'``. Giving ``num_scrambles`` with
  ``'analytical'`` is an error; a ``seed`` is accepted, but does nothing.
* ``typeset`` and ``min_fraction`` apply to every combination.

Both choices are recorded on the result, as ``result.backend`` and
``result.null_method``, and are worth reporting whenever you report the numbers.
``typeset``, ``blob_size`` and ``min_fraction`` are recorded as ``result.settings``. With
scrambles, report ``num_scrambles`` and ``seed`` as well.

.. _nardini-backends:

What is measured: ``backend``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``backend="nardini"`` is the published NARDINI statistic. It slides a window of ``blob_size``
residues (5 by default) along the sequence, works out how one-sided the balance between
two groups of residues is in each window, and averages the squared difference from the
balance in the whole sequence.

* For one type, such as ``pos-pos``, the two groups are that type and everything else.
  A positive z-score means the positive residues sit in blocks, and a negative one that
  they are spread out more evenly than chance.
* For a pair, such as ``pos-neg``, the two groups are the two types. A positive z-score
  means they are **segregated from each other**, and a negative one that they are well
  mixed.

``backend="iwd"`` is sparrow's inverse-weighted distance. For each residue of a type it adds up
``1 / distance`` to every other residue of that type, and it averages this over those
residues. There is no window, so it picks up clustering at any length scale.

* For one type, a positive z-score means its residues are close together, and a negative
  one that they are spread out.
* For a pair, **the two types are pooled into one group**. A positive ``pos-neg`` means
  the charged residues are clustered together, whatever their sign. It does not tell you
  whether the positive and negative ones are segregated from each other.

.. important::
   So the pair features have the same names with both backends, but they answer
   different questions. Three 40-residue sequences show it (``pos-neg`` z-scores):

   .. list-table::
      :header-rows: 1
      :widths: 40 14 12 34

      * - Sequence
        - ``'nardini'``
        - ``'iwd'``
        - Arrangement
      * - ``"E"*10 + "GS"*10 + "K"*10``
        - +9.69
        - +5.08
        - An acidic block and a basic one, far apart
      * - ``"GS"*5 + "EK"*10 + "GS"*5``
        - -1.95
        - +10.14
        - One charged patch, with E and K alternating
      * - ``"EGKS"*10``
        - -1.98
        - -3.02
        - Charges spread evenly along the sequence

   In the second one the charges are well mixed, which ``'nardini'`` reports, but they
   are all in one place, which ``'iwd'`` reports.

Use ``'nardini'`` for anything to do with NARDINI, NARDINI+ or GIN, and to ask whether
two types are segregated from each other. Use ``'iwd'`` to ask whether residues are
clustered without choosing a window size. Never mix the two in one analysis, or feed
one's vectors into a model trained on the other's.

The raw values differ as well. ``'nardini'``'s lie between 0 and 1, but how high they can
go depends on the composition, and ``'iwd'``'s grow with the number of residues. Compare
z-scores between sequences, not raw values.

With ``'iwd'``, a pair scores exactly 0 when the two types cover the whole sequence, as
``pos-neg`` does in one made only of E and K. The pooled residues then fill every
position, however they are arranged, so there is nothing to measure.

For the IWD z-score of any other set of residues, use
:func:`sparrow.properties.patterning.iwd_zscore`. It gives the same values as ``'iwd'``
with the exact null, for every feature that passes ``min_fraction``.

.. _nardini-null-methods:

How the null is found: ``null_method``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Both methods use the same null: the sequence's own residues, in a random order, with
every order equally likely. They only differ in how they get its mean and standard
deviation, and the raw values are the same with either.

``null_method="analytical"`` calculates them exactly, over every possible arrangement at once.
Nothing is sampled, so it needs no ``seed`` and gives the same answer every time.

``null_method="scramble"`` makes ``num_scrambles`` random shuffles (10,000 by default), measures each
one, fits a gamma distribution to the values, and uses the mean and standard deviation of
that fit, as the original NARDINI does. The answer changes slightly from run to run
unless you pass a ``seed``, and it takes longer the more shuffles you ask for.

.. code-block:: python

   exact = nardini_vectors(seqs, background=bg)
   scrambled = nardini_vectors(
       seqs, background=bg, null_method="scramble", num_scrambles=100000, seed=42
   )

   exact.gin_clusters()        # uses the 'analytical' centroids
   scrambled.gin_clusters()    # uses the 'scramble' centroids

Use ``'analytical'`` unless you need ``'scramble'``: to reproduce numbers made with
scrambles, or to compare with the original ``nardini`` package on its own terms. Pick one
for a whole analysis.

The two agree closely for most IDRs. For 240 human IDRs of 100-300 residues, z-scores
from 10,000 scrambles differed from the exact ones by 0.016 (RMS; the largest difference
was 0.11), and one of the 240 GIN assignments changed. The differences were the same size
for 60 simulated IDRs of 30-60 residues.

They agree less well for sequences of about 15 residues or fewer, and for sequences made
almost entirely of one or two residues. The statistic then takes only a few distinct
values, which a gamma distribution describes poorly, and more scrambles do not help. For
``"W"*27 + "AWW"`` with ``'iwd'``, for example, the exact ``aro-aro`` z-score is 0.84, and
10,000 scrambles gave 0.95, 0.64 and 2.35 with three different seeds. The exact z-score is
the right one.

Scrambles have to be asked for by name: ``num_scrambles`` without
``null_method="scramble"`` is an error, so the method never changes without you saying
so. Code written before the exact method needs ``null_method="scramble"`` added to give
the numbers it always did - including code that passes only a ``seed``, which the exact
method ignores.

.. note::
   ``null_method`` is not related to the null *models* in :mod:`sparrow.null`
   (:doc:`../null/index`). Those make random sequences for you to compare anything with,
   and some keep more than the composition, such as every pair of neighbouring residues.
   NARDINI's null always keeps the composition and nothing else.

.. _nardini-backend-performance:

How long each takes
^^^^^^^^^^^^^^^^^^^

With ``'analytical'``, ``'nardini'`` takes a few milliseconds per IDR and ``'iwd'`` less
than one. The length of the sequence hardly matters, but ``'nardini'`` gets slower with a
larger ``blob_size``.

With ``'scramble'``, the time is proportional to ``num_scrambles`` and grows with length.
For 10,000 scrambles of one sequence:

.. code-block:: text

   length     nardini       iwd
     200        0.31 s    0.36 s
     500        0.48 s    0.69 s
    1000        0.78 s    1.36 s

At the published 100,000 scrambles, a 1000-residue IDR takes about 7 s and 13 s
respectively. For a whole proteome, divide by however many cores you give
:func:`~sparrow.nardini.batch.nardini_proteins`.

.. _nardini-delta-vs-kappa:

Why there is no kappa backend
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``'nardini'`` z-scores **delta**: the mean squared deviation of the per-window
asymmetry from the whole-sequence asymmetry. Das & Pappu's **kappa** is that same
delta divided by ``delta_max``, the delta of the most segregated arrangement of the
same composition.

**That division makes no difference to a z-score.** ``delta_max`` depends only on
composition, and every arrangement of a sequence has the same composition, so it is
the same constant for the sequence and for its whole null distribution, and it
cancels. That is true however accurately ``delta_max`` is estimated.

sparrow's own :func:`~sparrow.properties.patterning.kappa_x` is slightly different
again, because it pads the ends of the sequence so that residues near a terminus
count in as many windows as the rest, where ``'nardini'`` uses only the complete
windows. For 200 human IDRs of 40-300 residues, z-scores of ``kappa_x`` correlate
with the ``'nardini'`` ones at 0.98-0.99. They typically differ by 0.1, and by 1.7 at
most. The ends matter less in a longer sequence: for pairs such as ``pos-neg``, the
typical difference falls from 0.13 below 80 residues to 0.08 from 150 up.

kappa is still there as a property, where being bounded 0-1 makes it useful for
comparing sequences directly: see :attr:`Protein.kappa <sparrow.protein.Protein.kappa>`
for charge patterning, and
:meth:`Protein.compute_kappa_x <sparrow.protein.Protein.compute_kappa_x>` for any
other residue groups.

Step 3 -- GIN cluster assignment
--------------------------------

The GIN resource partitions the human IDRome into **30 clusters of shared
molecular grammar** -- ``'D/E-tracts'``, ``'S patches'``, ``'Well-mixed P and G'``
and so on -- obtained by k-means on NARDINI+ z-score vectors of human IDRs of
length 100-300. sparrow bundles the centroids and can assign new sequences to
them:

.. code-block:: python

   from sparrow.nardini import load_reference_background, nardini_vectors

   result = nardini_vectors(
       "my_idrs.fasta",
       background=load_reference_background("human"),
   )

   for record in result.gin_clusters().records():
       print(record["name"], record["cluster"], record["description"],
             round(record["distance"], 2), round(record["separation"], 2))

.. code-block:: text

   de_tract 7 D/E-tracts 70.68 24.36
   s_patch 6 S patches 76.8 17.71
   q_tract 11 Q-tracts 71.38 36.35
   notebook_idr 17 Weak positive charge 32.89 6.38

This is *assignment*, not clustering: your sequences are matched to the existing
grammars, nothing is re-clustered. The procedure is the published one --

1. take the full 90-feature NARDINI+ z-score vector;
2. clip it to ±3 (the centroids were built from clipped vectors);
3. compute the squared Euclidean distance to each of the 30 centroids;
4. assign to the nearest.

.. _nardini-gin-references:

Which centroids?
^^^^^^^^^^^^^^^^

sparrow bundles two sets of the 30 human centroids. Unless told otherwise, it uses
the set that matches how the vectors were computed (:ref:`nardini-null-methods`):

* ``'analytical'`` -- for vectors with the exact null, sparrow's default.
* ``'scramble'`` -- for vectors made from scrambles.

Both describe the clusters of Ruff et al. (2025), with the same numbers and
descriptions, but **neither holds the coordinates from the paper**. Those were fit to
vectors from the original ``nardini`` package, which scores one incomplete window per
sequence. sparrow does not, so it refits the centroids to match its own vectors. About
97% of human IDRs keep the cluster the paper gives them, and nearly all the others were
on the boundary between two clusters. :doc:`../gin_centroids/index` explains this in
full and compares the centroids before and after.

.. code-block:: python

   result.gin_clusters()                            # analytical centroids

   scrambled = nardini_vectors(seqs, background=bg, null_method="scramble", seed=42)
   scrambled.gin_clusters()                         # scramble centroids

   from sparrow.nardini import load_gin_reference
   load_gin_reference("scramble")                   # either set, as a GINReference

Every function that takes a ``reference`` accepts the name of a bundled set in
place of a :class:`~sparrow.nardini.gin.GINReference`, and the provenance of each set is
recorded in its ``metadata``.

Interpreting ``separation``
^^^^^^^^^^^^^^^^^^^^^^^^^^^

``separation`` is the gap between the best and second-best centroid distance, and
it is the number to watch. Every sequence gets *some* cluster -- nearest-centroid
assignment never abstains -- so ``separation`` is what tells you whether the label
is worth believing.

**A small separation means the sequence sits between two grammars** and should not
be treated as firmly belonging to either. There is no universal cutoff; compare
within your own dataset. In the output above, ``q_tract`` (36.4) is unambiguous
while ``notebook_idr`` (6.4) is genuinely borderline. (Separation is not the only
check: the three designed sequences are flagged by ``is_typical``, below, because
no real IDR is that extreme in composition.) When a separation is small, look at
the runners-up rather than trusting the single label:

.. code-block:: python

   assignment = result.gin_clusters()
   assignment.ranked_clusters("notebook_idr", n=5)
   # [(17, 'Weak positive charge', 32.89),
   #  (29, 'High R fraction', 39.27),
   #  (25, 'Blocks of positive residues', 44.18), ...]

Here the top three are all positive-charge-flavoured grammars, so the *family* is
solid even though the exact cluster is not -- a much more honest summary than
"cluster 17".

What the clusters mean
^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from sparrow.nardini import gin_cluster_definitions

   gin_cluster_definitions()

Returns all 30 clusters with their description and the number of human IDRs (of
24,508) assigned to each by the analytical centroids. A few examples:

.. code-block:: text

   cluster  description                                    num_idrs
         6  S patches                                          1813
         7  D/E-tracts                                          752
        11  Q-tracts                                            332
        20  A blocks                                            794
        23  K blocks                                           1030
        27  P patches                                          1385
        29  High R fraction                                    1464

The counts are useful context: an assignment to cluster 2 (165 IDRs) is a much
more specific statement than one to cluster 6 (1,813).

Everything else on the result
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   assignment.clusters           # (n,) assigned cluster number
   assignment.descriptions       # (n,) description of each
   assignment.distances          # (n,) distance to the assigned centroid
   assignment.separations        # (n,) gap to the runner-up
   assignment.n_saturated        # (n,) features pinned at the +/-3 clip
   assignment.composition_rms_z  # (n,) how far from the reference IDRome
   assignment.is_typical         # (n,) bool - is the label trustworthy?
   assignment.all_distances      # (n, 30) distance to every centroid

   assignment.records()          # list of dicts (the default view)
   assignment.to_dataframe()     # pandas, if you prefer

``all_distances`` is the raw material for anything more sophisticated -- soft
assignments, distance-to-cluster heatmaps, or nearest-neighbour analyses across
your dataset.

Requirements and failure modes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

GIN assignment is strict about its three preconditions, because getting any of them
wrong would otherwise produce plausible-looking but meaningless labels rather than an
error:

1. **It needs the full 90-feature vector.** A result computed without a
   ``background`` has only the 36 patterning features and raises. (It can be assigned to
   clusters you built from patterning features alone - see :ref:`nardini-own-clusters`.)
2. **The vector and reference must use the same backend and null method.** The
   centroids were fit to vectors built with the NARDINI statistic, so an ``'iwd'``
   vector is on an entirely different scale. sparrow refuses rather than assigning:

   .. code-block:: python

      result = nardini_vectors(seqs, background=bg, backend="iwd")
      result.gin_clusters()
      # SparrowException: Cannot assign a 'iwd' vector with the analytical null
      # against centroids defined in 'nardini' space with the analytical null - the
      # scores are on different scales, so the labels would be meaningless. ...

3. **The vector and reference must use the same** ``typeset``, ``blob_size`` **and**
   ``min_fraction``. The bundled centroids use the defaults, so leave these alone if you
   want human GIN clusters. (``blob_size`` makes no difference to ``'iwd'`` vectors, so
   it is not checked for them.)

A plain array of z-scores does not record how it was computed, so sparrow cannot make
the second and third checks. Name the ``reference`` when you pass one to
:func:`~sparrow.nardini.gin.assign_gin_clusters`; without it, sparrow assumes the exact
null and warns. An array that contains NaN is refused: sparrow gives a feature it cannot
score as 0.0, so a NaN means a value was lost, or came from other software.

.. important::
   The centroids live in **human** NARDINI+ z-score space. Pass
   ``load_reference_background('human')`` for results comparable to the published
   ones. Assignment against another background is allowed (the reference
   implementation permits it) but the further that background is from the human
   IDRome, the less the cluster labels mean. sparrow does not block this, because
   it is sometimes what you want -- just be aware of what you are asking.

A complete GIN workflow
^^^^^^^^^^^^^^^^^^^^^^^

Putting it together, from a FASTA of IDRs to an annotated table:

.. code-block:: python

   import numpy as np

   from sparrow.nardini import (
       load_reference_background,
       nardini_vectors,
       gin_cluster_definitions,
   )

   # 1. published human background -- the space the GIN centroids live in
   background = load_reference_background("human")

   # 2. full NARDINI+ vectors, with exact patterning z-scores
   result = nardini_vectors(
       "my_idrs.fasta",
       background=background,
       backend="nardini",        # the default; stated here for clarity
       show_progress=True,
   )

   # 3. assign, and keep only the calls worth believing
   assignment = result.gin_clusters()
   sizes = {d["cluster"]: d["num_idrs"] for d in gin_cluster_definitions()}

   for record in assignment.records():
       if not record["is_typical"]:
           print(f"{record['name']}: outside the human IDRome "
                 f"(composition RMS z = {record['composition_rms_z']:.1f}) - skipping")
           continue
       if record["separation"] < 10:
           print(f"{record['name']}: sits between grammars, "
                 f"see {assignment.ranked_clusters(record['name'], n=3)}")
       print(f"{record['name']}: cluster {record['cluster']} "
             f"({record['description']}, {sizes[record['cluster']]} human IDRs)")

   # and keep the vectors themselves for downstream modelling
   np.savetxt(
       "my_idrs_nardini_zscores.csv", result.zscores, delimiter=",",
       header=",".join(result.feature_names), comments="",
   )
   # or, via pandas:
   # result.to_dataframe().to_csv("my_idrs_nardini_zscores.csv")

.. _nardini-proteome:

A whole proteome, in parallel
-----------------------------

:func:`~sparrow.nardini.batch.nardini_proteins` computes vectors for many
sequences across multiple processes and hands back
:class:`~sparrow.protein.Protein` objects with the results already attached, so the
expensive work happens once and everything afterwards is free:

.. code-block:: python

   from sparrow.nardini import nardini_proteins

   proteins = nardini_proteins(idr_sequences, show_progress=True)

   proteins["IDR1"].nardini.vector()   # cached
   proteins["IDR1"].nardini.gin_cluster()

Input and output shapes match: a dict returns a dict with the same keys, anything
else returns a list in input order. Sequences become new ``Protein`` objects;
``Protein`` objects you pass in are populated **in place** and handed back, so you
can keep whatever references you already had.

.. code-block:: python

   nardini_proteins({"IDR1": "MEEEKKK...", "IDR2": "QQQQNNN..."})   # dict of sequences
   nardini_proteins(["MEEEKKK...", "QQQQNNN..."])                   # list of sequences
   nardini_proteins(my_proteins)                                    # Protein objects
   nardini_proteins({"a": "MEEE...", "b": Protein("QQQQ...")})      # or a mix

Measured scaling on 160 human IDRs (a random sample, median length 57) at 1,000
scrambles: 10.0 s serially, 5.2 s on two processes, 2.8 s on four, 1.5 s on eight
(6.7x). ``n_processes`` defaults to
``os.cpu_count()``.

.. important::
   **Parallelism does not change the numbers.** Per-sequence seeds derive from the
   sequence itself rather than its position in a batch, so a vector is unaffected
   by how the input was chunked, how many processes ran, or what order they
   finished in. The parallel result is identical to the serial one and identical to
   what each Protein would compute alone -- asserted directly in
   ``test_nardini_batch.py``.

Malformed sequences
^^^^^^^^^^^^^^^^^^^

Real proteomes contain entries NARDINI cannot score -- a non-standard residue, or
something shorter than the window. By default the run raises, naming the offender.
For a job measured in hours that is rarely what you want, so ``on_error='skip'``
drops them, keeps everything else, and warns with a summary:

.. code-block:: python

   proteins = nardini_proteins(idrs, on_error="skip", seed=42)

The returned collection is then smaller than the input. One bad sequence never
costs more than its own chunk: a chunk that fails is retried one sequence at a
time to isolate the offender. Only sequences are skipped: a mistaken option, such as an
unknown ``backend``, always raises, before anything is scored.

.. note::
   **On ``spawn`` platforms, call this from inside a**
   ``if __name__ == "__main__":`` **block.**

   sparrow defaults to the ``fork`` start method where it exists (Linux, macOS),
   which sidesteps the issue entirely. Under ``spawn`` -- Windows, or if you pass
   ``start_method='spawn'`` -- every worker re-imports the calling ``__main__``
   module, so a script that calls ``nardini_proteins`` at module level calls it
   again in each worker, recursively. sparrow detects that it is running inside a
   worker and falls back to computing serially rather than spawning further, so
   the worst case is wasted work rather than a runaway process, but the guard is
   still the right thing to write.

   ``fork`` is the default because a Jupyter notebook or interactive session has no
   ``__main__`` guard available at all. The tradeoff is that forking a process
   holding threaded state can deadlock; the NARDINI path is NumPy and SciPy only
   and never touches the predictor networks, so this is safe in practice. Pass
   ``start_method='spawn'`` if you would rather not rely on that.

Worker start-up costs about a second each, since sparrow has to be imported in
every process -- so this is worth it for hundreds of sequences, not for five. Below
16 sequences, or with ``n_processes=1``, it runs in-process without a pool.


.. _nardini-own-clusters:

Building your own clusters
--------------------------

Everything above *assigns* sequences to the 30 human grammars.
:func:`~sparrow.nardini.clustering.build_gin_reference` does the other half: it
runs the same procedure over your own vectors and hands back a
:class:`~sparrow.nardini.gin.GINReference` that ``assign_gin_clusters`` accepts in
place of the bundled one.

.. code-block:: python

   from sparrow.nardini import (
       build_background, nardini_vectors, build_gin_reference,
       assign_gin_clusters, compare_gin_references,
   )

   background = build_background("my_idrome.fasta")
   vectors = nardini_vectors("my_idrome.fasta", background=background)

   reference = build_gin_reference(vectors, k=30, seed=0)
   reference.save("my_idrome_grammars.npz")        # the vectors cost hours; save them

   assign_gin_clusters(vectors, reference=reference)

This is what you want for a non-human proteome, a filtered sub-proteome, or a
designed library - anywhere forcing your sequences onto human grammars would be
the wrong move. ``k`` defaults to 30 to match the published analysis, but there is
nothing special about 30 for your data.

Clusters are numbered largest-first, and each gets a description derived from its
centroid's most extreme features. For the worked example in
``examples/nardini_module.ipynb`` -- four planted grammars of ten sequences each,
clustered with ``k=4`` -- that gives:

.. code-block:: text

   cluster 0 (n=10): well-mixed neg-neg, high Frac D, high Frac E
   cluster 1 (n=10): blocky pol-pol, high Frac Q, high Frac Polar
   cluster 2 (n=10): blocky pol-pos, blocky pos-pos, blocky pos-gly
   cluster 3 (n=10): high Frac S, high Frac Polar, low Frac Aliphatic

Those are generated, not published prose - pass ``descriptions={0: '...'}`` to
override any of them. In sequences as extreme as these, many features tie at the ±3
clip, and the first three in feature order are named. Note that cluster *numbers* mean nothing across runs: k-means
numbering is arbitrary, and sparrow's largest-first ordering only makes it stable
within a run.

.. _nardini-cluster-contents:

How big is each cluster, and what is in it?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Cluster sizes** are recorded on the reference as
:attr:`~sparrow.nardini.gin.GINReference.num_idrs`, a ``{cluster: count}`` dict.
Clusters are numbered largest-first, so cluster 0 is always the most populated.
With ``k=30`` on the 4,529 human IDRs of 100-300 residues that GIN was clustered
from (100,000 scrambles), the first three are:

.. code-block:: python

   for cluster in reference.clusters:
       print(cluster, reference.num_idrs[cluster], reference.describe(cluster))

.. code-block:: text

   0 304 high Iso point, well-mixed pol-pol
   1 264 low Iso point, low NCPR, low Disorder Promoting
   2 259 blocky pos-pos, blocky pol-pos, blocky hyd-pos

:meth:`~sparrow.nardini.gin.GINReference.definitions` gives the same information as
a list of dicts, which is handier for sorting or writing out::

   reference.definitions()
   # [{'cluster': 0, 'description': 'high Iso point, ...', 'num_idrs': 304}, ...]

**Which IDRs are in each cluster** is a property of an *assignment*, not of the
reference -- the reference stores only the centroids and how many sequences formed
each one. Assign your sequences, then group the records by cluster:

.. code-block:: python

   import collections

   assignment = assign_gin_clusters(vectors, reference=reference)

   members = collections.defaultdict(list)
   for record in assignment.records():
       members[record["cluster"]].append(record["name"])

Now iterate the clusters, and the IDRs within each (here, and below, for the
planted grammars):

.. code-block:: python

   for cluster in reference.clusters:
       names = members[cluster]
       print(f"cluster {cluster}: {reference.describe(cluster)}  ({len(names)} IDRs)")
       for name in names:
           print("   ", name)

.. code-block:: text

   cluster 0: well-mixed neg-neg, high Frac D, high Frac E  (10 IDRs)
       DE_0
       DE_1
       DE_2

Each record carries the diagnostics alongside the label, so you can filter while
iterating -- for instance to list only the IDRs whose assignment is trustworthy:

.. code-block:: python

   for record in assignment.records():
       if record["is_typical"] and record["separation"] > 5:
           print(record["cluster"], record["name"], round(record["distance"], 1))

Printing the sequences in one cluster
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The records carry names, not sequences -- but the result you scored already holds
both, in the same order, so one ``zip`` gives you a lookup:

.. code-block:: python

   sequence_of = dict(zip(vectors.names, vectors.sequences))

   cluster = 3
   print(f"cluster {cluster}: {reference.describe(cluster)}")

   for record in assignment.records():
       if record["cluster"] == cluster:
           print(f">{record['name']}")
           print(sequence_of[record["name"]])

.. code-block:: text

   cluster 3: high Frac S, high Frac Polar, low Frac Aliphatic
   >Srich_0
   SGPSSPTSSPPSSSSSSSSSTSTPSSSPSGSSSPSTSTSSGSSGSTSGSSTTSSPPSGSS...
   >Srich_1
   STGSGSSTTPGSTSSSSSSSPSSSPTGSSTSSSSSSSSPSSTSSSSSGSTPSGSSSSSST...

That output is already FASTA, so writing a cluster out for use elsewhere -- an
alignment, a motif search, a figure -- is the same loop pointed at a file:

.. code-block:: python

   with open(f"cluster_{cluster}.fasta", "w") as handle:
       for record in assignment.records():
           if record["cluster"] == cluster:
               handle.write(f">{record['name']}\n{sequence_of[record['name']]}\n")

To do this for every cluster at once, reuse the ``members`` grouping from above:

.. code-block:: python

   for cluster in reference.clusters:
       with open(f"cluster_{cluster}.fasta", "w") as handle:
           for name in members[cluster]:
               handle.write(f">{name}\n{sequence_of[name]}\n")

If you started from a plain ``{name: sequence}`` dict you can of course index that
directly instead of building ``sequence_of`` -- the names are unchanged all the way
through.

If you used :func:`~sparrow.nardini.batch.nardini_proteins` you have ``Protein``
objects under the same names, which is more useful again, since you can go
straight from a cluster to any other sparrow property:

.. code-block:: python

   proteins = nardini_proteins(idr_sequences, background=background, seed=42)

   for name in members[cluster]:
       protein = proteins[name]
       print(name, len(protein), round(protein.FCR, 3), round(protein.kappa, 3))

.. important::
   ``reference.num_idrs`` and the sizes you get from an assignment answer different
   questions, and coincide only when you assign back exactly the set you clustered.
   ``num_idrs`` is a fixed property of the reference: how many sequences formed each
   centroid. Assigning a *different* set gives that set's distribution across the
   same centroids -- which is the point of saving a reference and reusing it.

Any backend works
^^^^^^^^^^^^^^^^^

Centroids live in the space of whatever statistic produced them, so a reference
records its backend and ``assign_gin_clusters`` refuses to mix spaces:

.. code-block:: python

   iwd = nardini_vectors(seqs, background=bg, backend="iwd")

   assign_gin_clusters(iwd)                        # refused: the bundled centroids are 'nardini'
   iwd_reference = build_gin_reference(iwd, k=10, seed=0)
   assign_gin_clusters(iwd, reference=iwd_reference)  # fine: both in 'iwd' space

The same goes for the null method, and for ``typeset``, ``blob_size`` and
``min_fraction``: a reference records the ones its vectors were computed with, and
:func:`~sparrow.nardini.clustering.compare_gin_references` checks them too. A reference
built from a plain array, or saved by an earlier version of sparrow, does not record
these last three, so they are not checked for it.

You can also leave the composition out. Vectors computed without a ``background`` give
clusters of patterning alone, and only take vectors without one:

.. code-block:: python

   patterning = nardini_vectors(seqs)
   patterning_reference = build_gin_reference(patterning, k=10, seed=0)
   assign_gin_clusters(patterning, reference=patterning_reference)

Did I recover GIN?
^^^^^^^^^^^^^^^^^^

Cluster numbering is arbitrary, so comparing labels is meaningless.
:func:`~sparrow.nardini.clustering.compare_gin_references` pairs your centroids
one-to-one against another reference's by solving the optimal assignment (the
Hungarian algorithm) and reports the distances:

.. code-block:: python

   report = compare_gin_references(reference)      # against the human GIN centroids

   report["mean_distance"]                # typical squared distance to its match
   report["separation_scale"]             # spacing of the human centroids
   report["reference_separation_scale"]   # spacing of yours
   report["pairs"][0]["matched_description"]

Read those three together. A mean distance well below ``separation_scale`` means
the two clusterings largely agree; comparable or above means they do not. But check
your own separation scale as well: **a clustering that found no structure puts all
its centroids near the origin, which makes them close to everything and produces a
flatteringly small match distance.** If your spacing is far below the human one,
your clusters are not comparable structure however well they appear to match.

Note that a poor distance does not mean a meaningless pairing. Clustering four
designed grammars (D/E tracts, poly-Q, S-rich, K blocks) and matching them against
the human reference pairs the D/E, poly-Q and K-block clusters with
``'D/E-tracts'``, ``'Q-tracts'`` and ``'K blocks'`` (and the S-rich one with
``'T patches'``) -- purely from centroid geometry, with nothing told to it --
while the distances stay well above the human centroid spacing, because designed
sequences are compositionally extreme and sit far from anything in the human
IDRome. The grammars are recognisably analogous; the coordinates are not the same.
That worked example is in ``examples/nardini_module.ipynb``.

All distances here are squared Euclidean, matching ``assign_gin_clusters`` and
:attr:`~sparrow.nardini.gin.GINReference.separation_scale`.

.. warning::
   You can reproduce the *procedure*; reproducing the published 30 centroids
   exactly is a different proposition.

   * sparrow ships the centroids and the compositional priors, **not the IDRome
     sequences**. You supply those, and "the human IDRome" is itself a definition -
     which disorder predictor, which thresholds, which boundary rules. Different
     IDR boundaries give different vectors and so different clusters.
   * The published procedure is known -- the 4,529 human IDRs of 100-300
     residues, z clipped to +/-3, 100,000 scrambles, and
     ``sklearn.cluster.KMeans(init="random", n_clusters=30, n_init=10, random_state=1)``
     -- but it does not pin down the answer. Rerunning that call on the
     published vectors, with the published ``random_state`` or another, finds
     partitions whose inertia is within 0.2% of the published one but which agree
     with it at an adjusted Rand index of only 0.37-0.51. The published clusters
     are one of many equally good optima, so no fresh clustering gives them back.
   * The published descriptions are human-authored and cannot be regenerated.

   The realistic goal is "build my own clusters and measure how far they are from
   the human GIN ones", which is what ``compare_gin_references`` reports.

.. note::
   With the default, exact null the vectors take a few milliseconds per IDR, so a
   25,000-IDR proteome is a few minutes single-core. With scrambles, cost is dominated
   by the vectors, not the clustering. Roughly 90 ms per IDR at
   1,000 scrambles and 240 ms at 10,000 (200-residue IDR), so a 25,000-IDR
   proteome is about 40 minutes or 1.7 hours single-core. The k-means itself takes
   seconds. ``build_gin_reference`` warns if you ask for fewer than
   :data:`~sparrow.nardini.clustering.MIN_SEQUENCES_PER_CLUSTER` sequences per
   cluster on average, since k-means returns ``k`` centroids whether or not the
   data supports that many.


.. _nardini-containers:

Working with the results
------------------------

Everything NARDINI returns is a plain NumPy array, or a thin container that keeps
the feature names attached to one. Nothing hands you a DataFrame unless you ask
for one.

The containers - :class:`~sparrow.nardini.table.FeatureVector` for one sequence,
:class:`~sparrow.nardini.table.FeatureTable` for several - do exactly one useful
thing: let you address a feature by name instead of by index.

.. code-block:: python

   v = p.nardini.vector(seed=42)

   v["Frac K+R"]        # one value, by name
   v.values             # the underlying (90,) ndarray
   v.names              # the matching labels
   v.to_dict()          # {feature: value}
   dict(v)              # same - iterating yields (name, value) pairs

   table = result.to_table()

   table["pol-neg"]                 # one feature across all sequences -> ndarray
   table.row("IDR1")                # one sequence -> FeatureVector
   table.row("IDR1")["Frac K+R"]    # one value
   table["IDR1", "Frac K+R"]        # the same thing
   table.values                     # the underlying (n, 90) ndarray
   table.column_names               # the matching labels
   table.to_dict()                  # {row: {feature: value}}

That is deliberately all of it. Filtering, sorting, reshaping, plotting and
export are things NumPy and pandas already do well, so sparrow does not
reimplement them - reach for ``.values`` and carry on.

If you would rather have a DataFrame, ``.to_dataframe()`` is on both containers
and on :class:`~sparrow.nardini.gin.GINAssignment`:

.. code-block:: python

   result.to_table().to_dataframe()      # or result.to_dataframe()
   result.gin_clusters().to_dataframe()

GIN assignments are plain dictionaries by default:

.. code-block:: python

   result.gin_clusters().records()       # [{'name': ..., 'cluster': 7, ...}, ...]
   p.nardini.gin_cluster()               # a single dict

Reading the numbers
-------------------

Both halves are z-scores, but they are answering different questions, and it is
easy to over-read them if you forget which is which.

**Patterning z-scores** compare a sequence to scrambles of *itself*:

* **positive** -- that residue type is more segregated (blockier) than its own
  composition would predict;
* **negative** -- more evenly interspersed than expected;
* **zero** -- the feature was not evaluated (see ``min_fraction``), or it cannot vary,
  or the arrangement is exactly as expected.

That is for the default ``'nardini'`` backend. With ``'iwd'``, a pair feature is about the
two types pooled together -- see :ref:`nardini-backends`.

Because the null is built from the sequence itself, these are directly comparable
between sequences of different length and composition.

**Compositional z-scores** compare a sequence to your background set. Positive
means enriched relative to that reference. These are only as meaningful as the
background -- a z-score of +40 usually means the feature barely varies in the
background, not that the sequence is remarkable.

.. note::
   If a compositional feature has zero variance across the background (every
   reference sequence had the same value, to within rounding, which happens for rare
   patch features on small reference sets), its z-score is reported as ``0.0`` rather
   than infinity.

The features
------------

Patterning features (36)
^^^^^^^^^^^^^^^^^^^^^^^^

The upper triangle, including the diagonal, of the type-by-type matrix, named
``'<type1>-<type2>'``. For the default 8-type grouping:

.. code-block:: text

   pol   S T N Q C H        polar
   hyd   I L M V            aliphatic / hydrophobic
   pos   R K                positively charged
   neg   E D                negatively charged
   aro   F W Y              aromatic
   ala   A
   pro   P
   gly   G

giving ``pol-pol``, ``pol-hyd``, ... ``gly-gly``. With the default ``'nardini'``
backend, diagonal entries measure one type against everything else, and off-diagonal
entries measure two types against each other. The names are the same with ``'iwd'``, but
the off-diagonal entries then measure how clustered the two types are when pooled
(:ref:`nardini-backends`), so always record ``result.backend`` alongside the numbers.

Pass ``typeset='9'`` to break histidine out as its own type, which gives 45
features. This matches ``TYPEALL_9x9`` in the reference ``nardini`` package.

A feature is only evaluated when the type is abundant enough for the statistic to
mean anything: its whole-sequence fraction must *exceed* ``min_fraction``
(default 0.10), and for a pair both fractions must. Features that fail this test
are reported as exactly ``0.0``. This is why a typical vector has many zeros --
that is expected, not an error.

Compositional features (54)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

* the 20 amino acid fractions (``'Frac A'`` ... ``'Frac Y'``);
* five grouped fractions: ``'Frac K+R'``, ``'Frac D+E'``, ``'Frac Polar'``,
  ``'Frac Aliphatic'``, ``'Frac Aromatic'``;
* two log-ratios: ``'R/K Ratio'``, ``'E/D Ratio'`` (log10, with a +1
  pseudo-count so they stay finite when a residue is absent);
* seven whole-sequence properties: ``'Frac Chain Expanding'``, ``'FCR'``,
  ``'NCPR'``, ``'Hydrophobicity'``, ``'Disorder Promoting'``, ``'Iso point'``,
  ``'PPII'``;
* 19 single-residue patch fractions (``'A Patch'`` ... ``'Y Patch'``); and
* ``'RG Frac'``, the fraction of the sequence in RG-motif patches.

Almost all of these are available directly on a ``Protein``, without computing a
NARDINI+ vector, and are the *same* numbers -- one implementation, read by both:

.. code-block:: text

   'Frac A' ... 'Frac Y'     p.amino_acid_fractions['A'] ...
   'Frac K+R' / 'Frac D+E'   p.fraction_positive / p.fraction_negative
   'Frac Aliphatic'          p.fraction_aliphatic
   'Frac Aromatic'           p.fraction_aromatic
   'FCR' / 'NCPR'            p.FCR / p.NCPR
   'Hydrophobicity'          p.hydrophobicity
   'R/K Ratio' / 'E/D Ratio' p.RK_ratio / p.ED_ratio
   'Frac Chain Expanding'    p.fraction_chain_expanding
   'Disorder Promoting'      p.fraction_disorder_promoting
   'Iso point'               p.isoelectric_point
   'PPII'                    p.PPII_propensity
   'A Patch' ... 'Y Patch'   p.compute_patch_fraction(residue_selector=...)
   'RG Frac'                 p.compute_patch_fraction("RG", ...)  -- see below

   'Frac Polar'              p.fraction_polar  -- DIFFERS, see below

The exception is ``'Frac Polar'``: NARDINI+ counts cysteine as polar and
``Protein.fraction_polar`` does not, so the two differ by the cysteine content.
See :ref:`protein-shared-with-nardini`.

What NARDINI+ adds over reading those properties one by one is the *z-scoring* --
each value expressed relative to a reference set of IDRs, which is what makes them
comparable across sequences.

.. note::
   There is deliberately no ``'W Patch'`` feature. NARDINI+ omits tryptophan
   because W patches essentially do not occur in the proteome, so the feature
   carries no signal. The ``'Frac W'`` composition feature *is* present.

Patches are contiguous runs of the target residue tolerating up to 2
interrupting residues, requiring at least 4 target residues. An ``'RG Frac'``
patch is a run of R and G residues with the same tolerance, which counts when it
holds at least 2 adjacent ``RG`` pairs, with no minimum residue count of its own
(:data:`~sparrow.nardini.composition.RG_PATCH_RESIDUES`,
:data:`~sparrow.nardini.composition.RG_MOTIF` and
:data:`~sparrow.nardini.composition.RG_MIN_ADJACENT_PAIRS`):

.. code-block:: python

   p.compute_patch_fraction("RG", min_target_count=None,
                            adjacent_pair_pattern="RG", min_adjacent_pair_count=2)

These are computed with sparrow's
:func:`~sparrow.properties.patches.patch_fraction`, the same function behind
``Protein.compute_patch_fraction``.

Relationship to the reference implementations
---------------------------------------------

This module reimplements the analysis performed by the NARDINI+ notebook natively
in sparrow. Differences worth knowing about:

* **No localCIDER dependency.** The four features that the notebook obtains from
  localCIDER (``'Frac Chain Expanding'``, ``'Disorder Promoting'``,
  ``'Iso point'``, ``'PPII'``) are implemented natively and agree with localCIDER
  to within floating-point noise. They are general sequence properties rather than
  NARDINI-specific ones, so they live in :mod:`sparrow.properties` and are
  also available directly on a ``Protein``:

  .. code-block:: python

     p.fraction_chain_expanding      # 'Frac Chain Expanding'
     p.fraction_disorder_promoting   # 'Disorder Promoting'
     p.isoelectric_point             # 'Iso point'
     p.PPII_propensity               # 'PPII'

  NARDINI reads those same functions, so a ``Protein`` property and its
  corresponding compositional feature are bit-identical by construction -- pinned
  by a test, because the bundled backgrounds and GIN centroids are defined against
  these values.
* **Nothing compositional is computed twice.** The same applies to every other
  feature that has a ``Protein`` counterpart: the amino acid fractions, the grouped
  fractions, FCR, NCPR, hydrophobicity, the R/K and E/D ratios and all 20 patch
  features come from :mod:`sparrow.properties` -- the same code paths
  ``Protein`` uses. A whole batch is encoded once, every compositional feature
  read off its residue counts, and every patch found in one pass along it. The
  patterning half likewise: omega and the pair features are Das & Pappu's delta,
  computed by the same :mod:`sparrow.properties.patterning` function behind
  ``kappa_x`` and ``patterning_percentile``, and the ``'iwd'`` backend calls that
  module's IWD.

  .. warning::
     One feature deliberately differs from its ``Protein`` counterpart.
     ``'Frac Polar'`` counts cysteine (QNSTGCH); ``Protein.fraction_polar`` does
     not (GHNQST). The published reference data is defined against the former, so
     the two definitions are kept side by side rather than reconciled -- see
     :ref:`protein-shared-with-nardini`. They share an implementation and differ
     only in the residue set.
* **Complete windows only.** The omega/kappa statistics average over the
  ``n - b + 1`` complete windows of ``b`` residues, as the NARDINI+ notebooks do.
  The ``nardini`` package (v1.1.1) loops one window further, adding a window of
  the last ``b - 1`` residues that it still divides by ``b``. That is an
  off-by-one, so sparrow does not copy it -- but the published GIN vectors were
  computed with it, which is why sparrow's default GIN centroids are refit to the
  complete windows. See :ref:`nardini-gin-references`.
* **Exact by default.** sparrow computes the null mean and variance in closed form
  rather than from scrambles. Pass ``null_method="scramble"`` for the reference's
  method, which the next two points describe. See :ref:`nardini-null-methods`.
* **Much faster.** The patterning calculation is vectorized over scrambles, and
  skips the features and residue types the abundance gate has already excluded.
  Measured against a direct transcription of the reference loop, it is about
  **100x** faster at L=1000 and the margin grows with length. A 1000-residue IDR
  at the published 100,000 scrambles takes ~7 s rather than ~13 min, so the
  notebook's limits of 20 sequences and 1000 residues do not apply.
* **Robust gamma fitting.** The scramble distribution for each feature is
  summarized by a maximum-likelihood 3-parameter gamma fit, as in the reference.
  ``scipy.stats.gamma.fit`` is not fully reliable on these distributions: it
  sometimes raises ``FitError`` (which aborts the reference implementation) and
  sometimes converges to a local optimum whose moments do not describe the data,
  silently producing a z-score wrong by more than an order of magnitude. sparrow
  sanity-checks each fit against the sample moments and falls back to them when
  the fit is bad. Where the reference fit is sound, sparrow's fitted moments are
  the reference's exactly, so given the same scrambles the z-scores agree; with
  independent scrambles, as between any two runs, they agree to Monte Carlo
  precision.
* **Cluster assignments match.** Given the same vector and centroids, the GIN
  assignment path reproduces the notebook's cluster calls and centroid distances
  exactly; on the published vectors and centroids it reproduces all 24,508
  published calls. The one deliberate difference is cosmetic: the notebook
  computes ``separation`` using ``100`` as a sentinel, so a true gap above 100
  would be reported as exactly 100. sparrow reports the true gap. A clipped z-vector can
  be constructed with a separation of up to 167, but homopolymers and other extreme
  sequences stay below 60, so in practice the numbers agree.
* **GIN reference data is bundled**, rather than downloaded from Google Sheets at
  runtime as the notebook does, so analyses are reproducible offline and pinned to
  a known version. See ``sparrow/data/nardini/SOURCES.md`` for provenance.
  ``devtools/scripts/build_nardini_reference_data.py`` rebuilds the published
  data, verifying the upstream feature ordering before writing anything, and
  ``devtools/scripts/build_corrected_gin_reference.py`` rebuilds the bundled
  centroids from them.

.. _nardini-migration:

Migrating from ``sparrow.sequence_analysis.grammar``
-----------------------------------------------------

sparrow's older grammar module -- ``sequence_analysis.grammar.compute_feature_vector``,
``Protein.extract_feature_vector`` and ``sparrow.build_grammar_background_from_fasta``
-- has been **removed**, after a release cycle of deprecation warnings.
``sparrow.nardini`` computes a superset of what it offered:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - ``sparrow.sequence_analysis.grammar``
     - ``sparrow.nardini``
   * - ``compute_feature_vector(seq, ...)``
     - ``nardini_vectors({"name": seq}, ...)``
   * - ``Protein.extract_feature_vector()``
     - ``Protein.nardini.vector()``
   * - ``backend='kappa_cython'``
     - ``backend='nardini'`` -- the published statistic, and the only one that
       supports GIN *(close, but not identical; see below)*
   * - ``backend='iwd_combined'``
     - ``backend='iwd'`` *(identical to rounding, ~1e-15)*
   * - 50 composition features
     - the same 50, plus ``Frac Chain Expanding``, ``Disorder Promoting``,
       ``Iso point``, ``PPII``
   * - ``compute_composition_background_stats(...)``
     - ``build_background(...)``
   * - ``build_grammar_background_from_fasta(...)``
     - ``build_background(fasta)`` then ``.save(path)``
   * - one bundled sparrow human background
     - ``load_reference_background(species)`` for nine published IDRomes
   * - *no equivalent*
     - GIN cluster assignment

Two things to know when you migrate:

* **The patterning numbers change if you used** ``'kappa_cython'``. Its closest
  replacement, ``backend='nardini'``, gives very similar z-scores but not the same
  ones (see :ref:`nardini-delta-vs-kappa`), so do not mix the two in one analysis.
  Its raw values are still what
  :meth:`Protein.compute_kappa_x <sparrow.protein.Protein.compute_kappa_x>` gives
  with ``window_size=5``. ``'iwd_combined'`` users can switch to ``backend='iwd'``,
  which reproduces the old raw values; add ``null_method="scramble"`` for z-scores
  from scrambles, as the old module's were. The old backend names are not accepted
  as aliases.
* **The compositional z-scores will shift.** The old module bundled its own human
  IDR background, which was a *different* dataset from the published one (for
  example mean ``Hydrophobicity`` 3.81 vs. the published 3.41, ``FCR`` 0.24 vs.
  0.27). It is gone with the module; if you need continuity with previous
  results, rebuild a background from the same IDRs with
  :func:`~sparrow.nardini.background.build_background` rather than switching to
  ``load_reference_background('human')``.

The old module's feature vector also merged raw and z-score blocks with
``raw::``/``z::`` name prefixes. ``sparrow.nardini`` keeps them separate --
``result.zscores`` and ``result.raw_patterning`` / ``result.raw_composition``, or
``result.to_table(raw=True)``.

.. _nardini-citations:

Citations
---------

If you use this module, please cite the original work -- not sparrow alone. This
applies with particular force to the bundled reference data (the per-species
compositional backgrounds and the GIN centroids), which are redistributed from
the GIN resource under the MIT licence. sparrow refits the centroids
(:ref:`nardini-gin-references`), but the clusters are still that work:

* **NARDINI** -- M.C. Cohan, M.K. Shinn, J.M. Lalmansingh, R.V. Pappu (2022).
  Uncovering non-random binary patterns within sequences of intrinsically
  disordered proteins. *Journal of Molecular Biology* 434(2), 167373.
* **NARDINI+** -- M.R. King, K.M. Ruff, A.Z. Lin, *et al.*, R.V. Pappu (2024).
  Macromolecular condensation organizes nucleolar sub-phases and sets up a pH
  gradient. *Cell* 187, 1889-1906.e24.
* **GIN resource** -- K.M. Ruff, M.R. King, A.W. Ying, *et al.*, R.V. Pappu
  (2025). Molecular grammars of predicted intrinsically disordered regions that
  span the human proteome. *Cell*.

Reference
---------

Every function, class and constant of :mod:`sparrow.nardini` is documented in
full in :doc:`../api/nardini`, and the ``Protein.nardini`` accessor in
:doc:`../protein/nardini`. The advisory warnings NARDINI+ gives are documented
with sparrow's exceptions, in :doc:`../api/exceptions`.
