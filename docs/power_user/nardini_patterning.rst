.. _nardini-patterning-options:

NARDINI: How Patterning Is Scored
=================================

All 36 patterning features of a NARDINI vector (:doc:`nardini`) are scored in the same
way. sparrow measures how a sequence's residues are arranged, and asks how far that is
from what you would get by shuffling the same residues at random:

.. code-block:: text

   z = (value for the sequence - mean over shuffles) / standard deviation over shuffles

Two options control this, and they are independent of each other:

* ``backend`` chooses **what is measured**: ``"nardini"`` (default) or ``"iwd"``.
* ``null_method`` chooses **how the mean and standard deviation over shuffles are
  found**: ``"analytical"`` (default), which calculates them exactly, or
  ``"scramble"``, which estimates them from random shuffles.

.. list-table::
   :header-rows: 1
   :widths: 14 17 41 28

   * - ``backend``
     - ``null_method``
     - What you get
     - GIN clusters
   * - ``"nardini"``
     - ``"analytical"``
     - **The default.** NARDINI's own statistic, with exact z-scores.
     - Yes, with the ``"analytical"`` centroids
   * - ``"nardini"``
     - ``"scramble"``
     - The same statistic, z-scored as the original NARDINI does it.
     - Yes, with the ``"scramble"`` centroids
   * - ``"iwd"``
     - ``"analytical"``
     - How clustered the residues are, with exact z-scores.
     - Only with centroids you build yourself
   * - ``"iwd"``
     - ``"scramble"``
     - How clustered the residues are, z-scored from random shuffles.
     - Only with centroids you build yourself

If you are not sure, leave both alone: the defaults are what you want for NARDINI,
NARDINI+ and GIN.

.. code-block:: python

   from sparrow.nardini import load_reference_background, nardini_vectors

   background = load_reference_background("human")

   sequences = {
       "IDR1": "MENDPRVRKFASDGAQWAIKWQKKGWSTLTSRQKQTARAAMGIKLSPVAQPVQKVTRLSAPVALAYREVSTQPRVSTARD",
       "IDR2": "EEEEEEDDDDEEEEEEDDDDEEEEEEDDDDEEEEEEDDDD",
   }

   # the defaults: NARDINI's statistic, with exact z-scores
   nardini_vectors(sequences, background=background)

   # as the original NARDINI does it, from random shuffles
   nardini_vectors(sequences, background=background, null_method="scramble", seed=42)

   # clustering, instead of segregation
   nardini_vectors(sequences, background=background, backend="iwd")

``Protein.nardini.vector()``, ``Protein.nardini.patterning()`` and
:func:`~sparrow.nardini.batch.nardini_proteins` take the same two options. Neither affects
the 54 compositional features. Some of the other options only matter for one choice:

* ``blob_size`` is the window size for ``"nardini"``, and the length of the shortest
  sequence it can score. ``"iwd"`` has no window and ignores it.
* ``num_scrambles`` and ``seed`` are for ``"scramble"``. Giving ``num_scrambles`` with
  ``"analytical"`` is an error; a ``seed`` is accepted, but does nothing.
* ``typeset`` and ``min_fraction`` apply to every combination.

Both choices are recorded on the result, as ``result.backend`` and
``result.null_method``, and are worth reporting whenever you report the numbers.
``typeset``, ``blob_size`` and ``min_fraction`` are recorded as ``result.settings``. With
scrambles, report ``num_scrambles`` and ``seed`` as well.

.. contents:: On this page
   :local:
   :depth: 1

.. _nardini-backends:

What is measured: ``backend``
-----------------------------

``backend="nardini"`` is the published NARDINI statistic. It slides a window of
``blob_size`` residues (5 by default) along the sequence, works out how one-sided the
balance between two groups of residues is in each window, and averages the squared
difference from the balance in the whole sequence.

* For one type, such as ``pos-pos``, the two groups are that type and everything else.
  A positive z-score means the positive residues sit in blocks, and a negative one that
  they are spread out more evenly than chance.
* For a pair, such as ``pos-neg``, the two groups are the two types. A positive z-score
  means they are **segregated from each other**, and a negative one that they are well
  mixed.

``backend="iwd"`` is sparrow's inverse-weighted distance. For each residue of a type it
adds up ``1 / distance`` to every other residue of that type, and it averages this over
those residues. There is no window, so it picks up clustering at any length scale.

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
        - ``"nardini"``
        - ``"iwd"``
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

   In the second one the charges are well mixed, which ``"nardini"`` reports, but they
   are all in one place, which ``"iwd"`` reports.

Use ``"nardini"`` for anything to do with NARDINI, NARDINI+ or GIN, and to ask whether
two types are segregated from each other. Use ``"iwd"`` to ask whether residues are
clustered without choosing a window size. Never mix the two in one analysis, or feed
one's vectors into a model trained on the other's.

The raw values differ as well. Those of ``"nardini"`` lie between 0 and 1, but how high
they can go depends on the composition, and those of ``"iwd"`` grow with the number of
residues. So compare z-scores between sequences, not raw values.

With ``"iwd"``, a pair scores exactly 0 when the two types cover the whole sequence, as
``pos-neg`` does in one made only of E and K. The pooled residues then fill every
position, however they are arranged, so there is nothing to measure.

For the IWD z-score of any other set of residues, use
:func:`sparrow.properties.patterning.iwd_zscore`. It gives the same values as ``"iwd"``
with the exact null, for every feature that passes ``min_fraction``.

.. _nardini-null-methods:

How the null is found: ``null_method``
--------------------------------------

Both methods use the same null: the sequence's own residues, in a random order, with
every order equally likely. They only differ in how they get its mean and standard
deviation, and the raw values are the same with either.

``null_method="analytical"`` calculates them exactly, over every possible arrangement at
once. Nothing is sampled, so it needs no ``seed`` and gives the same answer every time.

``null_method="scramble"`` makes ``num_scrambles`` random shuffles (10,000 by default),
measures each one, fits a gamma distribution to the values, and uses the mean and standard
deviation of that fit, as the original NARDINI does. The answer changes slightly from run
to run unless you pass a ``seed``, and it takes longer the more shuffles you ask for.

.. code-block:: python

   exact = nardini_vectors(sequences, background=background)
   scrambled = nardini_vectors(
       sequences, background=background, null_method="scramble", num_scrambles=1000, seed=42
   )

   exact.gin_clusters()        # uses the "analytical" centroids
   scrambled.gin_clusters()    # uses the "scramble" centroids

**Use** ``"analytical"`` **unless you have a reason to use** ``"scramble"``: to reproduce
numbers made with scrambles, or to compare with the original ``nardini`` package on its own
terms. Pick one for a whole analysis.

The two agree closely for most IDRs. For 240 human IDRs of 100-300 residues, z-scores
from 10,000 scrambles differed from the exact ones by 0.016 (RMS; the largest difference
was 0.11), and one of the 240 GIN assignments changed.

They agree less well for sequences of about 15 residues or fewer, and for sequences made
almost entirely of one or two residues. The statistic then takes only a few distinct
values, which a gamma distribution describes poorly, and more scrambles do not help. For
``"W"*27 + "AWW"`` with ``"iwd"``, for example, the exact ``aro-aro`` z-score is 0.84, and
10,000 scrambles gave 0.95, 0.64 and 2.35 with three different seeds. The exact z-score is
the right one.

Scrambles have to be asked for by name: ``num_scrambles`` without
``null_method="scramble"`` is an error, so the method never changes without you saying
so.

.. note::
   ``null_method`` is not related to the null *models* in :mod:`sparrow.null`
   (:doc:`../null/index`). Those make random sequences for you to compare anything with,
   and some keep more than the composition, such as every pair of neighbouring residues.
   NARDINI's null always keeps the composition and nothing else.

.. _nardini-backend-performance:

How long each takes
-------------------

These are for one core of a desktop computer, so expect yours to differ.

* ``"analytical"``: about 6 ms per human IDR with ``"nardini"``, and under 1 ms with
  ``"iwd"``. The length of the sequence hardly matters, but ``"nardini"`` gets slower with
  a larger ``blob_size``.
* ``"scramble"``: roughly half a second for 10,000 scrambles of a 200-residue IDR and 1 to
  5 s for a 1,000-residue one. The time grows with ``num_scrambles`` and with length.

So with the exact null a 25,000-IDR proteome takes about three minutes on one core, while
with scrambles it takes an hour or more at 1,000 scrambles and several at 10,000. Either
way, :func:`~sparrow.nardini.batch.nardini_proteins` shares the work between cores.

.. _nardini-delta-vs-kappa:

Why there is no kappa backend
-----------------------------

``"nardini"`` z-scores **delta**: the mean squared deviation of each window's asymmetry
from the whole sequence's asymmetry. Das & Pappu's **kappa** is that same delta divided by
``delta_max``, the delta of the most segregated arrangement of the same composition.

**That division makes no difference to a z-score.** ``delta_max`` depends only on
composition, and every arrangement of a sequence has the same composition. So it is the
same constant for the sequence and for all of its shuffles, and it cancels, however
accurately ``delta_max`` is estimated.

sparrow's own :func:`~sparrow.properties.patterning.kappa_x` is slightly different again,
because it pads the ends of the sequence so that residues near a terminus count in as many
windows as the rest, where ``"nardini"`` uses only the complete windows. For 200 human IDRs
of 40-300 residues, z-scores of ``kappa_x`` correlate with the ``"nardini"`` ones at
0.98-0.99, and typically differ by 0.1.

kappa is still there as a property. It lies between 0 and 1, which makes it useful for
comparing sequences directly: see :attr:`Protein.kappa <sparrow.protein.Protein.kappa>` for
charge patterning, and
:meth:`Protein.compute_kappa_x <sparrow.protein.Protein.compute_kappa_x>` for any other
residue groups.
