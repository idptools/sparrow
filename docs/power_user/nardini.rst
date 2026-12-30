NARDINI / NARDINI+ (``sparrow.nardini``)
========================================

`NARDINI <https://www.sciencedirect.com/science/article/pii/S0022283621006100>`_
asks a specific question about an intrinsically disordered region: **are its
residues arranged non-randomly?** It coarse-grains the amino acids into a handful
of biophysical types and, for each type and each pair of types, compares the
sequence with shuffled versions of itself. Because shuffling keeps the composition,
the result isolates *patterning* from *composition*.

NARDINI+ adds a second block of features that describe composition itself, scored
against a reference set of IDRs. On top of that, the **GIN** resource groups the
human IDRome into 30 clusters of shared molecular grammar, and this module can
assign new sequences to them.

This page covers scoring a set of sequences, from choosing a background to reading
the numbers. Three more go with it:

* :doc:`nardini_patterning` - the two options that control how patterning is scored:
  ``backend``, which chooses what is measured, and ``null_method``, which chooses
  whether the z-scores are exact (the default) or estimated from random scrambles, as
  the original NARDINI does.
* :doc:`nardini_gin` - assigning sequences to the human GIN clusters, judging those
  assignments, and building clusters of your own.
* :doc:`nardini_features` - what each of the 90 features is, and how this module differs
  from the original implementations.

.. contents:: On this page
   :local:
   :depth: 2

.. tip::
   Three example notebooks are in ``examples/`` in the repository:

   * ``nardini_from_protein_objects.ipynb`` - one sequence at a time, with
     ``Protein.nardini``.
   * ``nardini_module.ipynb`` - many sequences: building a background, scoring a set,
     GIN assignment, and building your own clusters.
   * ``yeast_proteome_gin/yeast_idrome_gin_construction.ipynb`` - a whole proteome, from
     predicting the IDRs of yeast to clustering them.

   If you are working on the module rather than with it,
   ``sparrow/nardini/architecture.md`` describes how its files fit together.

From a ``Protein``
------------------

For a single sequence, everything is reachable from ``protein.nardini``, which
:doc:`../protein/nardini` covers:

.. code-block:: python

   from sparrow import Protein

   p = Protein("MENDPRVRKFASDGAQWAIKWQKKSSGSPRNTTASSGEKSSDRPRSTSSGRRSSASS")
   p.nardini.vector()        # 90-feature NARDINI+ vector
   p.nardini.gin_cluster()   # nearest human GIN cluster

For a set of sequences
----------------------

.. code-block:: python

   from sparrow.nardini import load_reference_background, nardini_vectors

   # 1. get a compositional background - published, or built from your own IDRs
   background = load_reference_background("human")

   # 2. compute NARDINI+ vectors for the IDRs you care about
   result = nardini_vectors("my_idrs.fasta", background=background)

   result.to_table()                    # 90 columns, one row per IDR
   result.top_features("IDR1", n=5)     # the most non-random features

   # 3. optionally, assign each IDR to a human GIN cluster
   result.gin_clusters().records()

.. important::
   Only the **compositional** half of a NARDINI+ vector uses the background. The
   **patterning** half compares each sequence with shuffles of itself, so it needs no
   reference set at all. If you only want the patterning features, leave out
   ``background`` and you will get a 36-feature vector.

Step 1 - getting a background
-----------------------------

Published backgrounds
^^^^^^^^^^^^^^^^^^^^^

sparrow bundles the per-species IDRome backgrounds from the GIN resource - the
same tables the official NARDINI+ notebook downloads when it runs. Using one makes
your compositional z-scores directly comparable to published NARDINI+ values:

.. code-block:: python

   from sparrow.nardini import load_reference_background

   background = load_reference_background("human")

The species are ``human``, ``mouse``, ``rat``, ``xenopus``, ``fly``, ``zebrafish``,
``yeast``, ``worm`` and ``arabidopsis``. The Latin name works too
(``load_reference_background("Homo sapiens")``).

.. important::
   The GIN clusters are defined by **human** NARDINI+ z-scores, so use the ``"human"``
   background if you intend to assign them.

The backgrounds are redistributed under the MIT licence and **must be cited** - see
:ref:`nardini-citations`.

Building your own
^^^^^^^^^^^^^^^^^

:func:`~sparrow.nardini.background.build_background` finds the mean and standard
deviation of each of the 54 compositional features across a set of IDRs of your
choosing. That set defines what "typical" means, so choose it to match the question you
are asking - a whole IDRome for "unusual for this organism", a filtered sub-proteome for
something narrower.

.. code-block:: python

   from sparrow.nardini import build_background

   background = build_background("idrome.fasta")       # from a FASTA file

   # a dict or a list works too, of sequences or Protein objects
   background = build_background(
       {"idr1": "MEEEKKKSSPTGDDSSQ", "idr2": "QQQQNNNSSGPAAKRTE"}
   )

The second call warns, since two sequences are far too few (see below). The other
options are:

* ``min_length`` - skip sequences shorter than this. The default of 1 keeps
  everything, as the original implementation does. Raising it is sensible if your IDRs
  include very short fragments, whose compositional features are noisy.
* ``metadata`` - anything you want stored with the background, such as
  ``{"species": "Homo sapiens", "idrome_version": "3"}``. This is worth doing,
  because a compositional z-score only means something relative to its background.
* ``show_progress`` - a progress bar, for a whole IDRome.

Sequences containing ``X``, ``U``, ``Z``, ``J``, ``B`` or ``O`` are skipped, as in the
original implementation, and ``background.metadata`` records how many were used and
skipped. Any other character that is not an amino acid, such as a gap or a ``*``, is an
error.

A background is quick to compute, but worth saving so that results stay comparable from
one analysis to the next:

.. code-block:: python

   from sparrow.nardini import NardiniBackground

   background.save("idrome_background.npz")
   background = NardiniBackground.load("idrome_background.npz")

How good is my background?
^^^^^^^^^^^^^^^^^^^^^^^^^^

A weak background does not fail loudly - it quietly gives z-scores you should not
believe. There are two ways to get one, and
:func:`~sparrow.nardini.background.build_background` warns about both with a
:class:`~sparrow.sparrow_exceptions.BackgroundQualityWarning`:

**Too few sequences.** The relative standard error of an estimated standard
deviation is about ``1 / sqrt(2 (n - 1))``, so with 50 sequences each feature's scale is
only good to about 10%, and with 13 to about 20%. sparrow warns below 50
(:data:`~sparrow.nardini.background.MIN_RECOMMENDED_SEQUENCES`). The published
backgrounds are built from thousands.

**Constant features.** If a feature never varies across your reference set, there
is no scale to divide by, so its z-score is reported as exactly ``0.0`` for every
sequence you ever score against it. That reads as "perfectly average" when it
actually means "unmeasurable". sparrow warns when more than 10% of the 54 features are
constant (:data:`~sparrow.nardini.background.MAX_DEGENERATE_FRACTION`), and records how
many are either way:

.. code-block:: python

   background.metadata["num_degenerate_features"]

Of the nine published backgrounds, seven have no constant features and two (yeast and
worm) have one, so a good reference set has almost none. Small or synthetic sets are
much worse: 60 randomly generated IDR-like sequences leave about 8 of the 54 constant,
and a single sequence leaves all of them. The patch features are the usual culprits,
since a patch needs an actual run of a residue to register.

If you have a small set and only care about patterning, leave out ``background`` - the
patterning half never uses one. And if you know your set is small and want the warning
gone:

.. code-block:: python

   import warnings
   from sparrow.sparrow_exceptions import BackgroundQualityWarning

   warnings.filterwarnings("ignore", category=BackgroundQualityWarning)

Step 2 - computing NARDINI+ vectors
-----------------------------------

:func:`~sparrow.nardini.vectors.nardini_vectors` takes the path to a FASTA file, a dict
of names and sequences (or ``Protein`` objects), or a list of them:

.. code-block:: python

   background = load_reference_background("human")

   sequences = {
       "IDR1": "MENDPRVRKFASDGAQWAIKWQKKGWSTLTSRQKQTARAAMGIKLSPVAQPVQKVTRLSAPVALAYREVSTQPRVSTARD",
       "IDR2": "EEEEEEDDDDEEEEEEDDDDEEEEEEDDDDEEEEEEDDDD",
   }

   result = nardini_vectors(sequences, background=background)

   result.zscores                  # (n_sequences, 90) array
   result.feature_names            # 36 patterning names, then 54 composition names
   result.patterning_zscores       # (n_sequences, 36)
   result.composition_zscores      # (n_sequences, 54)

   result.to_table()               # the z-scores, with their names attached
   result.to_table(raw=True)       # the values before z-scoring
   result.vector("IDR1")           # one sequence, with names attached

The main options are:

* ``backend`` - what the patterning features measure: ``"nardini"`` (default) or
  ``"iwd"``. See :ref:`nardini-backends`.
* ``null_method`` - how they are z-scored: ``"analytical"`` (default, exact) or
  ``"scramble"`` (from random shuffles). See :ref:`nardini-null-methods`.
* ``num_scrambles`` - how many shuffles ``"scramble"`` makes of each sequence, and only
  allowed with it. The default is 10,000 and the published protocol uses 100,000. The
  time taken is roughly proportional to it.
* ``seed`` - makes ``"scramble"`` z-scores reproducible. Each sequence's own seed comes
  from this one and the sequence itself, so its vector does not depend on what else was
  in the batch, or in what order.
* ``typeset`` - ``"8"`` (default) or ``"9"``, the residue types to use. See
  :ref:`nardini-patterning-features`.
* ``min_fraction`` - how abundant a type has to be before its patterning is scored
  (default 0.10). See :ref:`nardini-patterning-features`.
* ``n_processes`` - how many processes to use (default 1). The numbers are the same
  however many there are.
* ``show_progress`` - a progress bar.

.. _nardini-gin-pointer:

Step 3 - GIN clusters
---------------------

``result.gin_clusters()`` matches each sequence to the nearest of the 30 human GIN
clusters:

.. code-block:: python

   for record in result.gin_clusters().records():
       print(record["name"], record["cluster"], record["description"], record["is_typical"])

.. code-block:: text

   IDR1 17 Weak positive charge True
   IDR2 7 D/E-tracts False

Every sequence gets *some* cluster, however little it resembles one, so read
:doc:`nardini_gin` before relying on them. It explains how to tell which to trust, and
how to cluster your own IDRs instead.

.. _nardini-proteome:

A whole proteome, in parallel
-----------------------------

:func:`~sparrow.nardini.batch.nardini_proteins` computes the vectors of many
sequences across several processes, and gives back
:class:`~sparrow.protein.Protein` objects with the results already attached, so the
work happens once and everything afterwards is free:

.. code-block:: python

   from sparrow.nardini import nardini_proteins

   proteins = nardini_proteins(sequences, show_progress=True)

   proteins["IDR1"].nardini.vector()        # already computed
   proteins["IDR1"].nardini.gin_cluster()

It takes sequences, ``Protein`` objects or a mix of the two. A dict returns a dict with
the same keys, and anything else returns a list in the same order. ``Protein`` objects you
pass in are filled in **in place** and handed back, so any references you already had
stay good. Unlike ``nardini_vectors`` it uses the human background unless you give it
another, as ``protein.nardini`` does.

``n_processes`` defaults to the number of cores. With the exact null, 4,000 human IDRs
take about 26 s on one core of a desktop computer and 5 s on all eight, so a 25,000-IDR
proteome takes three minutes or thirty seconds.

.. important::
   **Running in parallel does not change the numbers.** With scrambles, each sequence's
   seed comes from the sequence itself rather than its place in the batch, so a vector is
   the same however the work was divided, and the same as the ``Protein`` would compute
   alone.

Sequences that cannot be scored
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Real proteomes contain entries NARDINI cannot score - ones with a non-standard residue,
or shorter than the window. By default the run stops with an error that names the first
one. ``on_error="skip"`` drops them instead, keeps everything else, and warns with a
summary:

.. code-block:: python

   sequences["broken"] = "MEEEKKKXXX"

   proteins = nardini_proteins(sequences, on_error="skip")
   len(proteins)      # 2: "broken" is not there

Only sequences are skipped. A mistaken option, such as an unknown ``backend``, is always
an error, before anything is scored.

On Windows
^^^^^^^^^^

**In a script on Windows, call this inside an** ``if __name__ == "__main__":`` **block.**
There, each new process starts by importing your script again, so if the script calls
``nardini_proteins`` at the top level, every process would call it too. sparrow notices
that it is inside a worker and does not start more, so the worst case is wasted work, but
the guard avoids it altogether.

Linux and macOS do not have this problem, because there sparrow starts processes by
forking, which imports nothing again and so works in a notebook as well. Forking a program
that is running several threads can, rarely, make it hang. If you would rather avoid that,
pass ``start_method="spawn"`` and use the guard.

Fewer than 16 sequences are always scored in the process you called from, since starting
others would take longer than the work.

.. _nardini-containers:

Working with the results
------------------------

Results come back as NumPy arrays, or as a thin container that keeps the feature names
attached to one: a :class:`~sparrow.nardini.table.FeatureVector` for one sequence, or a
:class:`~sparrow.nardini.table.FeatureTable` for several. They let you pick out a feature
by name instead of by position:

.. code-block:: python

   v = result.vector("IDR1")        # the same as Protein(...).nardini.vector()

   v["Frac K+R"]                    # one value, by name
   v.values                         # the array underneath, of 90 numbers
   v.names                          # the matching names
   v.to_dict()                      # {feature: value}

   table = result.to_table()

   table["pol-neg"]                 # one feature across all sequences, as an array
   table.row("IDR1")                # one sequence, as a FeatureVector
   table["IDR1", "Frac K+R"]        # one value
   table.values                     # the array underneath, (n_sequences, 90)
   table.column_names               # the matching names
   table.to_dict()                  # {sequence name: {feature: value}}

That is deliberately all of it. For filtering, sorting or plotting, take ``.values`` and
carry on in NumPy, or ask for a pandas DataFrame:

.. code-block:: python

   result.to_dataframe()                     # or result.to_table().to_dataframe()
   result.gin_clusters().to_dataframe()

Reading the numbers
-------------------

Both halves are z-scores, but they answer different questions, and it is easy to
over-read them if you forget which is which.

**Patterning z-scores** compare a sequence with shuffles of *itself*:

* **positive** - the residue type is more segregated (blockier) than its own
  composition would predict;
* **negative** - it is more evenly mixed in than expected;
* **exactly zero** - the feature was not scored, because a type is too rare (see
  :ref:`nardini-patterning-features`), or there was nothing to measure, because every
  arrangement scores the same or the residues are spread perfectly evenly.

That is for the default ``"nardini"`` backend. With ``"iwd"``, a pair feature is about the
two types pooled together - see :ref:`nardini-backends`.

Because the comparison is with the sequence itself, these can be compared between
sequences of different length and composition.

**Compositional z-scores** compare a sequence with your background set. Positive
means enriched relative to that reference. They are only as meaningful as the
background: a z-score of +40 usually means that the feature barely varies in the
background, not that the sequence is remarkable. And if a feature did not vary there at
all, its z-score is reported as ``0.0`` rather than infinity.

.. _nardini-citations:

Citations
---------

If you use this module, please cite the original work, not sparrow alone. This matters
most for the bundled reference data. The per-species backgrounds are redistributed from
the GIN resource under the MIT licence, and although sparrow refits the cluster centroids
(:ref:`nardini-gin-references`), the clusters are still that work.

* **NARDINI** - M.C. Cohan, M.K. Shinn, J.M. Lalmansingh, R.V. Pappu (2022).
  Uncovering non-random binary patterns within sequences of intrinsically
  disordered proteins. *Journal of Molecular Biology* 434(2), 167373.
* **NARDINI+** - M.R. King, K.M. Ruff, A.Z. Lin, *et al.*, R.V. Pappu (2024).
  Macromolecular condensation organizes nucleolar sub-phases to set up a pH
  gradient. *Cell* 187(8), 1889-1906.e24.
* **GIN resource** - K.M. Ruff, M.R. King, A.W. Ying, *et al.*, R.V. Pappu
  (2026). Molecular grammars of predicted intrinsically disordered regions that
  span the human proteome. *Cell* 189(1), 323-342.e17.

Reference
---------

The functions and classes of :mod:`sparrow.nardini` are documented in full in
:doc:`../api/nardini`, and the ``Protein.nardini`` accessor in
:doc:`../protein/nardini`. The warnings NARDINI+ gives are documented with sparrow's
exceptions, in :doc:`../api/exceptions`.
