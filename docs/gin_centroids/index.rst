.. _gin-centroid-comparison:

Published and corrected GIN centroids
=====================================

The GIN resource (Ruff *et al.*, *Cell* 2025) sorts human IDRs into 30 clusters, each
defined by a centroid. sparrow uses the same 30 clusters, with the same numbers and
descriptions, but **its centroids are not the published ones**. The published centroids
were fit to vectors that contain a small error, which sparrow does not make, so sparrow
ships centroids refit to correct vectors instead.

The published centroids cannot be loaded from sparrow. This page says why, and how much
difference it makes. In short: about 97% of human IDRs keep their published cluster, and
those that do not were nearly all on the boundary between two clusters.

The error
---------

NARDINI measures patterning in windows of ``b`` residues slid along a sequence of ``n``
residues. There are ``n - b + 1`` complete windows. The original ``nardini`` package
(version 1.1.1) scores ``n - b + 2``: the extra one holds only the last ``b - 1``
residues, but its counts are still divided by ``b``.

The published GIN vectors include that extra window. Recomputing them with ``n - b + 2``
windows reproduces them to within the noise of random scrambles (RMS difference 0.013,
where the noise alone gives 0.012). With ``n - b + 1`` windows the difference is 0.085.

sparrow scores the complete windows only, as the NARDINI+ Colab notebook from the same
authors also does. Vectors and centroids have to be computed in the same way to be
compared, so sparrow needs centroids that match.

The correction
--------------

The centroids are refit, not clustered again from scratch. Clustering again would give
different clusters even with the published vectors, because many different sets of 30
clusters fit the human IDRome almost equally well (see
:mod:`sparrow.nardini.clustering`). Instead:

1. Compute corrected vectors for the 4,529 human IDRs of 100-300 residues that defined
   the published clusters.
2. Start k-means from the published centroids and run it until no IDR changes cluster.
3. Count how many of the 24,508 human IDRs fall in each cluster.

Each cluster therefore keeps its identity, and moves only as far as the correction moves
its members. sparrow ships two sets, one for each way of computing the z-scores
(:ref:`nardini-null-methods`), and uses the one that matches your vectors:

* ``'scramble'``, for vectors made from random scrambles, as in the original method.
* ``'analytical'``, for vectors made from the exact null mean and variance, which is
  sparrow's default. This refit starts from the ``'scramble'`` centroids.

The comparison
--------------

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Compared with the published clusters
     - ``'scramble'``
     - ``'analytical'``
   * - Largest shift of any centroid (squared distance)
     - 0.021
     - 0.041
   * - Median shift
     - 0.0044
     - 0.0046
   * - IDRs of 100-300 residues that change cluster
     - 47 of 4,529 (1.0%)
     - 60 of 4,529 (1.3%)
   * - All human IDRs that change cluster
     - 679 of 24,508 (2.8%)
     - 720 of 24,508 (2.9%)

For scale, the median squared distance from a published centroid to its nearest
neighbour is 17.8.

.. figure:: gin_centroid_comparison.svg
   :alt: Left, refit against published centroid coordinates, which fall on the diagonal.
         Right, the shift of each centroid, at least two hundred times smaller than the
         distance to the nearest other cluster.

   Left: all 90 coordinates of the 30 centroids, refit against published. Right: how far
   each centroid moved, and how far it is from the nearest other published centroid.

The IDRs that change cluster are those that were already between two clusters. For the
``'scramble'`` set, their median separation (the gap between the nearest and
second-nearest centroid) in the published data is 0.31, against 5.0 for all IDRs, and 92%
of them move to the cluster that was their published runner-up.

The refit is there so that vectors and centroids are computed in the same way, not to
match the paper more closely. Assigning sparrow's scramble-based vectors to the published
centroids, as the Colab notebook does, reproduces 97.5% of the paper's calls, much the
same as the 97.2% with the ``'scramble'`` centroids.

How far each centroid moved, and its spacing: the distance to the nearest other published
centroid. All are squared Euclidean distances, as in
:func:`~sparrow.nardini.gin.assign_gin_clusters`.

.. csv-table::
   :file: gin_centroid_shifts.csv
   :header-rows: 1

The number of human IDRs in each cluster, out of 24,508:

.. csv-table::
   :file: gin_cluster_sizes.csv
   :header-rows: 1

If you need the paper's own assignments
---------------------------------------

Take them from Table S1 of the paper, which gives the cluster of all 24,508 human IDRs,
rather than recomputing them. It is also in the `GIN repository
<https://github.com/kierstenruff/RUFF_KING_Grammars_of_IDRs_using_NARDINI->`_. Cluster
numbers mean the same thing there and in sparrow, so the two can be compared directly.

Files and scripts
-----------------

The published centroids are kept, unchanged, in
``docs/gin_centroids/published_gin_centroids_human_v1.csv`` in the sparrow repository, as
a record and as the starting point of the refit. They are not part of the installed
package. Three scripts in ``devtools/scripts`` make everything here:

* ``build_nardini_reference_data.py`` downloads the published centroids.
* ``build_corrected_gin_reference.py`` refits them.
* ``compare_gin_centroids.py`` makes the per-cluster tables and the figure on this page.

The clusters are the work of Ruff *et al.*, whichever centroids you use, so please cite
the GIN resource (:ref:`nardini-citations`).
