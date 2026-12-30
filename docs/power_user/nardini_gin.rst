NARDINI: GIN Clusters
=====================

The GIN resource sorts the human IDRome into **30 clusters of shared molecular
grammar** - ``'D/E-tracts'``, ``'S patches'``, ``'Well-mixed P and G'`` and so on. They
come from k-means clustering of the NARDINI+ vectors of the human IDRs of 100-300
residues. The first half of this page assigns your sequences to those clusters. The second
builds clusters of your own.

.. contents:: On this page
   :local:
   :depth: 2

Assigning sequences to the human clusters
-----------------------------------------

.. code-block:: python

   from sparrow.nardini import load_reference_background, nardini_vectors

   background = load_reference_background("human")

   # a real human IDR, and three designed sequences
   sequences = {
       "real_idr": "MENDPRVRKFASDGAQWAIKWQKKGWSTLTSRQKQTARAAMGIKLSPVAQPVQKVTRLSAPVALAYREVSTQPRVSTARD",
       "de_tract": "EEEEEEDDDD" * 4,
       "s_patch": "SSSSSSSSSSGG" * 3 + "SSSS",
       "q_tract": "Q" * 40,
   }

   result = nardini_vectors(sequences, background=background)
   assignment = result.gin_clusters()

   for record in assignment.records():
       print(record["name"], record["cluster"], record["description"],
             round(record["distance"], 2), round(record["separation"], 2),
             record["is_typical"])

.. code-block:: text

   real_idr 17 Weak positive charge 32.89 6.38 True
   de_tract 7 D/E-tracts 70.68 24.36 False
   s_patch 6 S patches 76.8 17.71 False
   q_tract 11 Q-tracts 71.38 36.35 False

Your sequences are matched to the existing clusters; nothing is clustered again. The
procedure is the published one:

1. take the full 90-feature NARDINI+ vector;
2. clip each z-score to ±3, since the clusters were built from clipped vectors;
3. compute the squared Euclidean distance to each of the 30 cluster centroids;
4. assign the sequence to the nearest.

.. _nardini-gin-trust:

How far to trust a label
^^^^^^^^^^^^^^^^^^^^^^^^

Every sequence gets *some* cluster, however little it resembles one. Two things tell you
whether the label is worth believing, and they are independent of each other.

``is_typical`` **asks whether the sequence resembles a human IDR at all.** The clusters
only describe human IDRs, so a label for anything else is an extrapolation. It is
``False`` if the composition is far from the human IDRome's (``composition_rms_z``, the
root mean square of the 54 compositional z-scores, is above 2) or if many features were
clipped (``n_saturated`` is above 5). About 95% of human IDRs pass. All three designed
sequences above fail, because no real IDR is that extreme.

``separation`` **asks whether one cluster is clearly nearest.** It is the gap between the
distances to the nearest and second-nearest centroids. When it is small, the sequence sits
between two clusters and does not firmly belong to either. There is no universal cutoff,
but for scale, half of the human IDRs are below 5.0 and a quarter are below 2.2, so
``real_idr`` (6.4) is an ordinary case.

When the separation is small, look at the runners-up rather than the single label:

.. code-block:: python

   assignment.ranked_clusters("real_idr", n=3)
   # [(17, 'Weak positive charge', 32.89),
   #  (29, 'High R fraction', 39.27),
   #  (25, 'Blocks of positive residues', 44.18)]

Here the top three are all about positive charge. So even if you doubt the exact cluster,
the *family* is solid, which is a more honest summary than "cluster 17".

Everything else on the result:

.. code-block:: python

   assignment.clusters           # the cluster number of each sequence
   assignment.descriptions       # and its description
   assignment.distances          # distance to that cluster's centroid
   assignment.separations        # gap to the runner-up
   assignment.composition_rms_z  # how far the composition is from the human IDRome
   assignment.n_saturated        # how many features were clipped at +/-3
   assignment.is_typical         # is the sequence like a human IDR?
   assignment.all_distances      # (n_sequences, 30): distance to every centroid

   assignment.records()          # a list of dicts, one per sequence
   assignment.to_dataframe()     # a pandas DataFrame, if you prefer

What the clusters are
^^^^^^^^^^^^^^^^^^^^^

:func:`~sparrow.nardini.gin.gin_cluster_definitions` lists all 30, with the description of
each and how many of the 24,508 human IDRs belong to it:

.. code-block:: python

   from sparrow.nardini import gin_cluster_definitions

   for cluster in gin_cluster_definitions():
       print(cluster["cluster"], cluster["description"], cluster["num_idrs"])

A few of them:

.. code-block:: text

   cluster  description                                    num_idrs
         6  S patches                                          1813
         7  D/E-tracts                                          752
        11  Q-tracts                                            332
        20  A blocks                                            794
        23  K blocks                                           1030
        27  P patches                                          1385
        29  High R fraction                                    1464

The counts are useful context: cluster 2 (165 IDRs) is a much more specific statement than
cluster 6 (1,813).

.. _nardini-gin-references:

Which centroids?
^^^^^^^^^^^^^^^^

sparrow bundles two sets of the 30 human centroids. Unless told otherwise, it uses
the set that matches how the vectors were computed (:ref:`nardini-null-methods`):

* ``"analytical"`` - for vectors with the exact null, sparrow's default.
* ``"scramble"`` - for vectors made from scrambles.

Both describe the clusters of Ruff *et al.* (2026), with the same numbers and
descriptions, but **neither holds the coordinates from the paper**. Those were fit to
vectors from the original ``nardini`` package, which scores one incomplete window per
sequence. sparrow does not, so it refits the centroids to match its own vectors. About
97% of human IDRs keep the cluster the paper gives them, and nearly all the others were
on the boundary between two clusters. :doc:`../gin_centroids/index` explains this in
full and compares the centroids before and after.

.. code-block:: python

   result.gin_clusters()                       # the analytical centroids

   scrambled = nardini_vectors(
       sequences, background=background, null_method="scramble", num_scrambles=1000, seed=42
   )
   scrambled.gin_clusters()                    # the scramble centroids

   from sparrow.nardini import load_gin_reference
   load_gin_reference("scramble")              # either set, as a GINReference

Every function that takes a ``reference`` accepts the name of a bundled set or a
:class:`~sparrow.nardini.gin.GINReference`, whose ``metadata`` records where it came from.

What it refuses to do
^^^^^^^^^^^^^^^^^^^^^

Vectors and centroids have to be computed in the same way, or the labels look plausible
and mean nothing. So these are errors:

* **A vector without its compositional half.** The bundled centroids need all 90 features,
  so give ``nardini_vectors`` a ``background``.
* **A different backend or null method.** An ``"iwd"`` vector is on a different scale from
  the bundled centroids, which are for ``"nardini"``.
* **A different** ``typeset``, ``blob_size`` **or** ``min_fraction``. The bundled centroids
  use the defaults, so leave these alone if you want human GIN clusters.
* **An array containing NaN.** sparrow gives a feature it cannot score as 0.0, so a NaN
  means that a value was lost, or that the array came from other software.

A plain array of z-scores does not record how it was computed, so sparrow cannot check
the backend, null method or settings. If you pass one to
:func:`~sparrow.nardini.gin.assign_gin_clusters`, name the ``reference`` too; without it,
sparrow assumes the exact null and warns.

.. important::
   One mistake sparrow does *not* stop is scoring against another species' background.
   The centroids are defined by **human** NARDINI+ z-scores, so use
   ``load_reference_background("human")`` for results comparable to the published ones.
   The further your background is from the human IDRome, the less the labels mean.

A complete workflow
^^^^^^^^^^^^^^^^^^^

From a FASTA file of IDRs to the labels worth keeping:

.. code-block:: python

   import numpy as np

   from sparrow.nardini import load_reference_background, nardini_vectors

   MIN_SEPARATION = 5     # half of the human IDRs are above this

   # 1. the published human background, which the GIN clusters need
   background = load_reference_background("human")

   # 2. the NARDINI+ vectors
   result = nardini_vectors("my_idrs.fasta", background=background)

   # 3. assign, and say which labels to doubt
   assignment = result.gin_clusters()

   for record in assignment.records():
       name = record["name"]

       if not record["is_typical"]:
           print(f"{name}: not like a human IDR, so no label")
       elif record["separation"] < MIN_SEPARATION:
           print(f"{name}: between clusters {assignment.ranked_clusters(name, n=3)}")
       else:
           print(f"{name}: cluster {record['cluster']} ({record['description']})")

   # 4. keep the vectors
   np.savetxt(
       "my_idrs_nardini_zscores.csv", result.zscores, delimiter=",",
       header=",".join(result.feature_names), comments="",
   )

.. _nardini-own-clusters:

Building your own clusters
--------------------------

:func:`~sparrow.nardini.clustering.build_gin_reference` runs the same clustering on your
own vectors, and gives back a :class:`~sparrow.nardini.gin.GINReference` that
``assign_gin_clusters`` accepts in place of the bundled ones. This is what you want for a
non-human proteome, a filtered sub-proteome or a designed library - anywhere that forcing
your sequences onto human clusters would be the wrong move.

.. code-block:: python

   from sparrow.nardini import (
       assign_gin_clusters, build_background, build_gin_reference, nardini_vectors,
   )

   background = build_background("my_idrome.fasta")
   vectors = nardini_vectors("my_idrome.fasta", background=background)

   reference = build_gin_reference(vectors, k=4, seed=0)
   reference.save("my_idrome_clusters.npz")

   assignment = assign_gin_clusters(vectors, reference=reference)

``k`` is the number of clusters. It defaults to 30 to match the published analysis, but
there is nothing special about 30 for your data, and sparrow warns if it leaves you with
fewer than 10 sequences per cluster on average
(:data:`~sparrow.nardini.clustering.MIN_SEQUENCES_PER_CLUSTER`), since k-means returns
``k`` clusters whether or not the data supports that many.

Clusters are numbered from the largest down, and each gets a description made from its
centroid's most extreme features. ``examples/nardini_module.ipynb`` designs four sets of
ten sequences and clusters them with ``k=4``, which gives:

.. code-block:: text

   cluster 0 (n=10): well-mixed neg-neg, high Frac D, high Frac E
   cluster 1 (n=10): blocky pol-pol, high Frac Q, high Frac Polar
   cluster 2 (n=10): blocky pol-pos, blocky pos-pos, blocky pos-gly
   cluster 3 (n=10): high Frac S, high Frac Polar, low Frac Aliphatic

Pass ``descriptions={0: "..."}`` to write your own. The *numbers* mean nothing from one
clustering to another, so never compare those.

.. _nardini-cluster-contents:

What is in each cluster?
^^^^^^^^^^^^^^^^^^^^^^^^

The reference holds the centroids, and how many sequences formed each one:

.. code-block:: python

   for cluster in reference.clusters:
       print(cluster, reference.num_idrs[cluster], reference.describe(cluster))

   reference.definitions()     # the same, as a list of dicts

*Which* sequences are in a cluster comes from the assignment. Group its records by
cluster, and look the sequences up by name, since ``vectors`` holds both:

.. code-block:: python

   import collections

   members = collections.defaultdict(list)
   for record in assignment.records():
       members[record["cluster"]].append(record["name"])

   sequence_of = dict(zip(vectors.names, vectors.sequences))

   for name in members[0]:
       print(name, sequence_of[name])

To write a FASTA file for each cluster, for an alignment or a motif search:

.. code-block:: python

   for cluster in reference.clusters:
       with open(f"cluster_{cluster}.fasta", "w") as handle:
           for name in members[cluster]:
               handle.write(f">{name}\n{sequence_of[name]}\n")

From there any other sparrow property is a ``Protein`` away:

.. code-block:: python

   from sparrow import Protein

   for name in members[0]:
       protein = Protein(sequence_of[name])
       print(name, len(protein), round(protein.FCR, 3), round(protein.kappa, 3))

.. important::
   ``reference.num_idrs`` is how many sequences *formed* each centroid, and never
   changes. Assigning a different set of sequences to the same reference gives that set's
   own distribution across the clusters, which is the point of saving a reference and
   using it again.

Clusters from other vectors
^^^^^^^^^^^^^^^^^^^^^^^^^^^

A reference records how its vectors were computed, and only takes vectors computed the same
way. So you can cluster ``"iwd"`` vectors, as long as you assign ``"iwd"`` vectors to the
result:

.. code-block:: python

   iwd_vectors = nardini_vectors("my_idrome.fasta", background=background, backend="iwd")

   iwd_reference = build_gin_reference(iwd_vectors, k=4, seed=0)
   assign_gin_clusters(iwd_vectors, reference=iwd_reference)

   # assign_gin_clusters(iwd_vectors) is an error: the bundled centroids are for "nardini"

You can also leave composition out. Vectors computed without a ``background`` give clusters
of patterning alone:

.. code-block:: python

   patterning_vectors = nardini_vectors("my_idrome.fasta")

   patterning_reference = build_gin_reference(patterning_vectors, k=4, seed=0)
   assign_gin_clusters(patterning_vectors, reference=patterning_reference)

A reference built from a plain array does not record ``typeset``, ``blob_size`` and
``min_fraction``, so those are not checked for it.

How do they compare with the human ones?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Since the numbers are arbitrary,
:func:`~sparrow.nardini.clustering.compare_gin_references` pairs each of your clusters with
the one it is most like in another reference. It finds the pairing with the smallest total
distance (the Hungarian algorithm), and each cluster is used at most once:

.. code-block:: python

   from sparrow.nardini import compare_gin_references

   report = compare_gin_references(reference)      # against the human GIN clusters

   report["mean_distance"]                # average distance between a pair
   report["separation_scale"]             # how far apart the human centroids are
   report["reference_separation_scale"]   # how far apart yours are
   report["pairs"][0]["matched_description"]

Read the three distances together:

* A mean distance well below ``separation_scale`` means the two sets of clusters largely
  agree. One about the same or larger means they do not.
* **Check that yours are as far apart as the human ones.** Clustering that found no
  structure puts every centroid near the origin, which is close to everything, so the
  match distance looks good. If ``reference_separation_scale`` is far below
  ``separation_scale``, your clusters do not mean much, however well they appear to match.

A large distance does not make a pairing meaningless, though. The four designed sets above
include D/E tracts, poly-Q and blocks of K, and these pair with ``'D/E-tracts'``,
``'Q-tracts'`` and ``'K blocks'``, although designed sequences are so extreme that the
distances are well above the spacing of the human centroids.

.. _nardini-reproducing-gin:

Can I reproduce the published clusters?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

You can reproduce the *procedure*, but not the published 30 clusters:

* **The answer is not unique.** The published procedure is known: the 4,529 human IDRs of
  100-300 residues, z-scores clipped to ±3, 100,000 scrambles, and
  ``sklearn.cluster.KMeans(init="random", n_clusters=30, n_init=10, random_state=1)``. But
  running that call again on the published vectors, with that ``random_state`` or another,
  finds clusters that fit the data just as well (within 0.2%) and agree with the published
  ones only in part (an adjusted Rand index of 0.37-0.51, where 1 is identical).
* **sparrow does not ship the IDR sequences**, only the centroids and backgrounds. "The
  human IDRome" also depends on the disorder predictor, thresholds and boundary rules, and
  different IDRs give different clusters.
* **The published descriptions were written by people**, so they cannot be regenerated.

What you can do is build your own clusters and measure how far they are from the human
ones, as above. The human centroids sparrow bundles avoid the problem, because they were
refit from the published ones rather than clustered afresh
(:ref:`gin-centroid-comparison`).
