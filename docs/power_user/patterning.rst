Patterning Metrics
==================

These functions measure how a sequence's residues are *arranged*, as opposed to what
they are. They all live in :mod:`sparrow.properties.patterning`, and are the same
functions behind the corresponding ``Protein`` properties and NARDINI's patterning
features.

Every function takes a batch of sequences and returns one value per sequence;
a single string is a batch of one.

The functions
-------------

.. autosummary::
   :nosignatures:

   sparrow.properties.patterning.kappa
   sparrow.properties.patterning.kappa_x
   sparrow.properties.patterning.sigma
   sparrow.properties.patterning.delta
   sparrow.properties.patterning.patterning_percentile
   sparrow.properties.patterning.iwd
   sparrow.properties.patterning.iwd_zscore
   sparrow.properties.patterning.iwd_charged_weighted
   sparrow.properties.patterning.bivariate_iwd_charged_weighted
   sparrow.properties.patterning.scd
   sparrow.properties.patterning.shd

Examples
--------

Charge patterning and generalized kappa:

.. code-block:: python

   from sparrow.properties.patterning import kappa, kappa_x

   sequences = ["MEEEKKKKSSSTTTDDD", "EKEKEKEKEKEKEKEKEK"]

   charge_kappa = kappa(sequences)                                  # as Protein.kappa
   custom = kappa_x(sequences, ["E", "D"], ["K", "R"], window_size=6, flatten=True)
   serine = kappa_x(sequences[:1], ["S"], [], window_size=6, flatten=True)   # one group against the rest

Inverse-weighted distance - plain, and weighted by the local net charge:

.. code-block:: python

   from sparrow.properties.patterning import (
       bivariate_iwd_charged_weighted,
       iwd,
       iwd_zscore,
       iwd_charged_weighted,
   )

   sequences = ["MEEEKKKKSSSTTTDDD", "MEKEKEKEKSSSTTTDDD"]

   acidic = iwd(sequences, ["D", "E"])
   acidic_z = iwd_zscore(sequences, ["D", "E"])  # exact permutation moments
   negative = iwd_charged_weighted(sequences, "-")
   opposite_blocks = bivariate_iwd_charged_weighted(sequences)  # high: opposite blocks close together

Charge and hydropathy decoration:

.. code-block:: python

   from sparrow.properties.patterning import scd, shd

   charge_decoration = scd(sequences)                 # E/D against R/K
   hydropathy_decoration = shd(sequences)             # HPS hydropathy scale

Patterning percentile against random shuffles:

.. code-block:: python

   from sparrow.properties.patterning import patterning_percentile

   percentiles = patterning_percentile(["QQQQAAAQQQQAAAQQQQ"], ["Q"], window_size=6, count=200, seed=1)

One statistic underneath
------------------------

kappa, delta, the patterning percentile and NARDINI's omega and pair features
are all built on the windowed compositional asymmetry of Das & Pappu (2013),
computed by one function, :func:`~sparrow.properties.patterning.window_delta`:

* :func:`~sparrow.properties.patterning.delta` is the asymmetry between two
  residue groups over the windows of the sequence - exactly what NARDINI
  z-scores for a pair of residue types;
* the patterning percentile's statistic is one group against everything else -
  exactly NARDINI's omega;
* :func:`~sparrow.properties.patterning.kappa_x` is delta over the sequence padded
  with neutral wings, divided by the delta of the most segregated arrangement of
  the same composition.

``sparrow/tests/test_properties_patterning.py`` asserts the NARDINI equalities to
the last bit.

Batches
-------

Sequences of the same length are scored together as one array, so a whole
proteome costs a few array passes per distinct length rather than one call per
sequence. (The patterning percentile and the two charge-weighted IWDs are the
exceptions, and score one sequence at a time.) They are grouped by exact length rather than padded to a common one: a
padded row is summed in a different order, and would differ in the last bit. As
a result a sequence gets the same value - to the last bit - alone or in any
batch, and each patterning percentile reseeds its shuffles from ``seed``, so it
does not depend on the batch either.

For scrambles of one sequence, which all share a length and a composition, two
lower-level functions take arrays directly:
:func:`~sparrow.properties.patterning.kappa_from_ternary` (computing
``delta_max`` once for the whole stack) and
:func:`~sparrow.properties.patterning.iwd_from_masks`, which NARDINI's ``'iwd'``
backend uses.

Interpretation and Edge Cases
-----------------------------

* ``kappa_x`` returns ``-1`` for non-computable inputs (for example, sequence too
  short for window size, or missing required residues); ``kappa`` likewise for
  a sequence shorter than 6 residues or lacking either charge.
* ``delta`` returns NaN for a sequence shorter than the window, which has no
  windows to average.
* ``window_size`` must be at least 2 for ``kappa_x`` and ``patterning_percentile``,
  and ``patterning_percentile`` rejects any sequence shorter than the window.
* ``kappa_x`` caps values at 1, as ``compute_kappa_x`` does; use ``flatten=False``
  if you want the uncapped values.
* The charge-weighted IWDs need sequences at least as long as their NCPR window
  (8 by default).
* ``bivariate_iwd_charged_weighted`` is high when blocks of opposite charge lie
  close together and near 0 when the charges are well mixed, because it weights
  each pair by its difference in local NCPR, which cancels in a mixed sequence.
  The sum over pairs is divided by the number of negative residues, so swapping
  the two charges changes it unless there are as many of each.
* ``patterning_percentile`` counts a shuffle whose delta equals the sequence's own
  as no larger. A group with only a few residues has few possible values of
  delta, so many shuffles tie.
* ``shd`` reads its scale character by character, so it works for any alphabet
  the scale covers; the SHD paper's own checks use binary ``'0'``/``'1'``
  sequences.

Why it is fast
--------------

Partly vectorization, but mostly better algorithms. Three of these statistics
have structure that a loop over every pair of residues does not exploit:

* **IWD** sums ``1 / |i - j|`` over occupied pairs. Grouping by separation makes
  the inner sum the *autocorrelation* of the occupancy mask, computable with one
  FFT instead of an explicit pairwise loop.
* **SCD** likewise reduces to an autocorrelation of the charge sequence weighted
  by ``sqrt(d)`` - ``O(n log n)`` rather than ``O(n^2)``.
* **SHD** has a *sum* rather than a product in its numerator, so grouping by
  separation leaves only prefix sums: ``O(n)`` rather than ``O(n^2)``.

Reference
---------

:mod:`sparrow.properties.patterning` and :mod:`sparrow.properties.windows` are
documented in full in :doc:`../api/properties`.
