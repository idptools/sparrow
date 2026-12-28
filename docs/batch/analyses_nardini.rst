Molecular Grammar (``nardini.``)
================================

The methods of ``protein.nardini`` (:doc:`../protein/nardini`). The four that
need patterning z-scores - ``vector``, ``patterning``, ``gin_cluster`` and
``gin_report`` - are computed for the whole batch at once, in ``n_processes``
processes, once for each set of options; the GIN methods share the vector with the
same options. The z-scores are exact by default; with ``null_method="scramble"``,
pass a ``seed`` to make them reproducible.

.. include:: _analyses_nardini.rst
