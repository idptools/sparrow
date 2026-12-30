NARDINI: The 90 Features
========================

What each feature of a NARDINI+ vector (:doc:`nardini`) is, and how sparrow's calculation
differs from the original ones.

.. contents:: On this page
   :local:
   :depth: 2

.. _nardini-patterning-features:

Patterning features (36)
------------------------

There is one for each residue type and each pair of types, named ``'<type1>-<type2>'``.
The types are:

.. code-block:: text

   pol   S T N Q C H        polar
   hyd   I L M V            aliphatic / hydrophobic
   pos   R K                positively charged
   neg   E D                negatively charged
   aro   F W Y              aromatic
   ala   A
   pro   P
   gly   G

which gives ``pol-pol``, ``pol-hyd``, ... ``gly-gly``. With the default ``"nardini"``
backend, a feature such as ``pol-pol`` measures one type against everything else, and one
such as ``pol-hyd`` measures two types against each other. With ``"iwd"`` the names are the
same, but a pair measures how clustered the two types are when pooled
(:ref:`nardini-backends`), so always record ``result.backend`` alongside the numbers.

``typeset="9"`` makes histidine a type of its own, which gives 45 features. It matches
``TYPEALL_9x9`` in the original ``nardini`` package.

**A typical vector has many zeros, and that is not an error.** A feature is only scored when
its type is abundant enough for the statistic to mean anything: more than ``min_fraction``
of the sequence (0.10 by default), and for a pair both types must be. The others are
reported as exactly ``0.0``.

Compositional features (54)
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 38 28

   * - Feature
     - What it is
     - The same value from a ``Protein``
   * - ``'Frac A'`` ... ``'Frac Y'`` (20)
     - The fraction of each amino acid
     - ``amino_acid_fractions``
   * - ``'Frac K+R'``, ``'Frac D+E'``
     - The fractions of positive and negative residues
     - ``fraction_positive``, ``fraction_negative``
   * - ``'Frac Polar'``
     - The fraction of Q, N, S, T, G, C and H
     - None: ``fraction_polar`` leaves out cysteine
   * - ``'Frac Aliphatic'``, ``'Frac Aromatic'``
     - The fractions of aliphatic and aromatic residues
     - ``fraction_aliphatic``, ``fraction_aromatic``
   * - ``'R/K Ratio'``, ``'E/D Ratio'``
     - log10 of the ratio, with 1 added to each count so that it stays finite when a
       residue is absent
     - ``RK_ratio``, ``ED_ratio``
   * - ``'Frac Chain Expanding'``
     - The fraction of residues that expand the chain (charged residues and proline)
     - ``fraction_chain_expanding``
   * - ``'FCR'``, ``'NCPR'``
     - The fraction of charged residues, and the net charge per residue
     - ``FCR``, ``NCPR``
   * - ``'Hydrophobicity'``
     - Mean Kyte-Doolittle hydrophobicity
     - ``hydrophobicity``
   * - ``'Disorder Promoting'``
     - The fraction of disorder-promoting residues
     - ``fraction_disorder_promoting``
   * - ``'Iso point'``
     - The isoelectric point
     - ``isoelectric_point``
   * - ``'PPII'``
     - Mean polyproline II propensity
     - ``PPII_propensity``
   * - ``'A Patch'`` ... ``'Y Patch'`` (19)
     - The fraction of the sequence in patches of that residue
     - ``compute_patch_fraction("A")`` ...
   * - ``'RG Frac'``
     - The fraction of the sequence in RG patches
     - See below

Apart from ``'Frac Polar'``, these are the same numbers as the ``Protein`` gives, since
both read them from :mod:`sparrow.properties`. ``'Frac Polar'`` counts cysteine because the
published reference data does; see :ref:`protein-shared-with-nardini`. What NARDINI+ adds
is the z-scoring: each value is expressed relative to a reference set of IDRs, which is
what lets you compare one feature with another.

**Patches** are runs of a residue that may be interrupted by up to 2 others, and have to
hold at least 4 of that residue. An RG patch is a run of R and G with the same tolerance,
which counts when it holds at least 2 adjacent ``RG`` pairs. To get ``'RG Frac'`` from a
``Protein``:

.. code-block:: python

   from sparrow import Protein

   p = Protein("GSRGGFRGNRGAPSSRGYQ")

   p.compute_patch_fraction("RG", min_target_count=None,
                            adjacent_pair_pattern="RG", min_adjacent_pair_count=2)

There is deliberately no ``'W Patch'``. NARDINI+ leaves it out because patches of
tryptophan essentially do not occur in the proteome.

How sparrow differs from the original
-------------------------------------

sparrow's NARDINI is a new implementation of the ``nardini`` Python package and the
NARDINI+ notebooks. It is tested against transcriptions of both, and differs from them in
these ways:

* **Exact z-scores by default.** sparrow calculates the mean and standard deviation over
  shuffles exactly, rather than estimating them from scrambles. Pass
  ``null_method="scramble"`` for the original method. See :ref:`nardini-null-methods`.
* **Complete windows only.** The patterning statistic averages over the ``n - b + 1``
  complete windows of ``b`` residues, as the NARDINI+ notebooks do. The ``nardini``
  package (v1.1.1) adds one more window, of the last ``b - 1`` residues, that it still
  divides by ``b``. That is an off-by-one error, so sparrow does not copy it. The published
  GIN vectors were computed with it, though, which is why sparrow refits the GIN centroids.
  See :ref:`nardini-gin-references`.
* **Reliable gamma fits.** With scrambles, both fit a gamma distribution to the scores of
  the scrambles. The fit (``scipy.stats.gamma.fit``) sometimes fails, which stops the
  original, and sometimes settles on a poor answer that gives a z-score wrong by more than
  ten times. sparrow checks each fit against the mean and variance of the data, and uses
  those if the fit is bad. Where the fit is sound the two agree.
* **Speed.** With scrambles, sparrow scores them all at once, which is tens of times
  faster than the original. The exact method is faster again. So the notebook's limits of
  20 sequences and 1,000 residues do not apply.
* **No localCIDER.** The notebook takes four features from localCIDER (``'Frac Chain
  Expanding'``, ``'Disorder Promoting'``, ``'Iso point'`` and ``'PPII'``). sparrow
  calculates them itself, and agrees with localCIDER to within rounding.
* **Reference data included.** The backgrounds and centroids come with sparrow, where the
  notebook downloads them each time it runs, so an analysis works offline and does not
  change if they do. ``sparrow/data/nardini/SOURCES.md`` says where each file came from
  and how to rebuild it.

Given the same vectors and centroids, sparrow assigns the same GIN clusters: it reproduces
all 24,508 published assignments. The one difference is that the notebook reports any
``separation`` above 100 as exactly 100, where sparrow reports the true value. The largest
among the human IDRs is 86, so in practice the numbers agree.
