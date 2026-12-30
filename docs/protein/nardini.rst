.. _nardini-protein:

Molecular Grammar (``protein.nardini``)
=======================================

`NARDINI <https://www.sciencedirect.com/science/article/pii/S0022283621006100>`_
asks whether the residues of an intrinsically disordered region are arranged
non-randomly. It coarse-grains the amino acids into a handful of biophysical
types and, for each type and each pair of types, compares the sequence with
shuffles of itself; since a shuffle keeps the composition, the result
isolates *patterning* from *composition*. NARDINI+ adds a block of
compositional features, scored against a reference set of IDRs, and the GIN
resource groups the human IDRome into 30 clusters of shared molecular grammar.

``protein.nardini`` gives all of this for one sequence:

.. code-block:: python

   from sparrow import Protein

   p = Protein("MENDPRVRKFASDGAQWAIKWQKKSSGSPRNTTASSGEKSSDRPRSTSSGRRSSASS")

   v = p.nardini.vector()               # the 90-feature NARDINI+ vector
   p.nardini.patterning()               # just the 36 patterning z-scores
   p.nardini.composition()              # just the 54 compositional z-scores
   p.nardini.gin_cluster()              # the nearest human GIN grammar
   print(p.nardini.gin_report())        # the assignment, and how much to trust it

   v["Frac K+R"]                        # one feature, by name
   v.values                             # the underlying array
   v.to_dict()

Results are labelled NumPy containers
(:class:`~sparrow.nardini.table.FeatureVector`), not DataFrames. Each is cached
under its options, so asking again with the same ones is free.

How patterning is scored
------------------------

Two options control the patterning z-scores. The defaults are what you want for
NARDINI and GIN, and :ref:`nardini-patterning-options` explains both in full.

.. list-table::
   :header-rows: 1
   :widths: 18 20 62

   * - Option
     - Value
     - Meaning
   * - ``backend``: what is measured
     - ``'nardini'`` *(default)*
     - The published NARDINI statistic: whether a type sits in blocks or, for a pair,
       whether the two types are segregated from each other. It uses windows of
       ``blob_size`` residues.
   * -
     - ``'iwd'``
     - sparrow's inverse-weighted distance: whether the residues of a type are close
       together, with no window. For a pair, the two types are pooled into one group.
   * - ``null_method``: how the null is found
     - ``'analytical'`` *(default)*
     - The mean and standard deviation over shuffles of the sequence are calculated
       exactly. There is no seed, and the answer is the same every time.
   * -
     - ``'scramble'``
     - They are estimated from ``num_scrambles`` random shuffles (10,000 by default; the
       published protocol uses 100,000), as the original NARDINI does. Pass a ``seed``
       to make the result reproducible.

.. code-block:: python

   p.nardini.patterning(backend="iwd")                      # clustering, not segregation
   p.nardini.vector(null_method="scramble", seed=42)        # z-scores from shuffles
   p.nardini.gin_cluster(null_method="scramble", seed=42)

``num_scrambles`` has to be given together with ``null_method="scramble"``; on its own it
is an error, so the method never changes without you asking.

``vector`` and ``patterning`` take both options. ``gin_cluster`` and ``gin_report`` take
``null_method`` but not ``backend``, because the bundled GIN centroids only work with
``'nardini'``. They use the centroids that match the null method - see
:ref:`nardini-gin-references`.

Background
----------

Compositional z-scores need a reference set of IDRs, and for one protein there
is nothing to build one from, so they default to the **published human IDRome
background** bundled with sparrow - which is also the space the GIN centroids
live in. Pass ``background="yeast"`` (or another of the bundled species), a
saved ``.npz`` path, or a
:class:`~sparrow.nardini.background.NardiniBackground` you have built. The
patterning half never uses it, so it is meaningful for any sequence.

Trusting a GIN label
--------------------

Every sequence gets a label, however little it resembles a human IDR. Before trusting
one, check ``is_typical`` (does the sequence look like a human IDR at all?) and
``separation`` (is one cluster clearly nearest?) in the record ``gin_cluster`` returns, or
read ``gin_report()``. :ref:`nardini-gin-trust` explains both.

For many proteins at once, :func:`sparrow.batch` and
:func:`~sparrow.nardini.batch.nardini_proteins` compute the vectors in parallel
and attach them to the ``Protein`` objects, after which the calls above cost
nothing. :doc:`../power_user/nardini` covers NARDINI+ in full: building
backgrounds, reading the numbers and running over a proteome. It leads on to
:doc:`how patterning is scored <../power_user/nardini_patterning>`, :doc:`GIN clusters
<../power_user/nardini_gin>` and :doc:`what each feature is
<../power_user/nardini_features>`.

Reference
---------

.. autoproperty:: sparrow.protein.Protein.nardini

.. autoclass:: sparrow.nardini.protein_interface.ProteinNardini
   :no-members:
   :no-inherited-members:
   :no-undoc-members:

.. autosummary::
   :nosignatures:

   sparrow.nardini.protein_interface.ProteinNardini.vector
   sparrow.nardini.protein_interface.ProteinNardini.patterning
   sparrow.nardini.protein_interface.ProteinNardini.composition
   sparrow.nardini.protein_interface.ProteinNardini.gin_cluster
   sparrow.nardini.protein_interface.ProteinNardini.gin_report

.. automethod:: sparrow.nardini.protein_interface.ProteinNardini.vector

.. automethod:: sparrow.nardini.protein_interface.ProteinNardini.patterning

.. automethod:: sparrow.nardini.protein_interface.ProteinNardini.composition

.. automethod:: sparrow.nardini.protein_interface.ProteinNardini.gin_cluster

.. automethod:: sparrow.nardini.protein_interface.ProteinNardini.gin_report
