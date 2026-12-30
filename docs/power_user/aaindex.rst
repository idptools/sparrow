Amino-Acid Scales (AAindex)
===========================

sparrow ships the `AAindex1 <https://www.genome.jp/aaindex/>`_ database, with a few
newer scales added: 569 published indices that each assign a numerical value to every
amino acid (hydropathy, volume, secondary-structure propensity, flexibility, and many
more). :meth:`sparrow.protein.Protein.linear_property_profile` maps a sequence onto any of
them and returns the mean in a window slid along the sequence, as
:meth:`~sparrow.protein.Protein.linear_sequence_profile` does for sparrow's own
properties.

Quick start
-----------

.. code-block:: python

   from sparrow import Protein

   p = Protein("MEEEKKKKSSSTTTDDDQQQQNNNNGGGGSSSS")

   # window-averaged Kyte-Doolittle hydropathy along the sequence
   hydropathy = p.linear_property_profile("hydropathy-kyte-1982", window_size=9)

   # any index works, and so does its AAindex accession: here, residue volume
   volume = p.linear_property_profile("BIGC670101", window_size=9)

``linear_property_profile`` takes the **same arguments** as
``linear_sequence_profile`` (``window_size``, ``end_mode``, ``smooth``); only
``mode`` differs - here it selects an AAindex property.

For many sequences at once, :func:`sparrow.properties.profiles.scale_profile`
takes the index's values directly:

.. code-block:: python

   from sparrow.data import aaindex
   from sparrow.properties import profiles

   sequences = ["MEEEKKKKSSSTTTDDDQQQQNNNN", "GRGRGGYGGRGGYGGSRGGYGG"]
   scale = aaindex.property_values("hydropathy-kyte-1982")
   hydropathy = profiles.scale_profile(sequences, scale, window_size=9)  # one per sequence

Choosing an index (identifiers)
-------------------------------

Each index is addressable two ways:

* a readable **slug** of the form ``<meaning>-<first-author>-<year>``, where
  ``<meaning>`` is the first informative word of the index description
  (for example ``hydropathy-kyte-1982``); and
* the canonical **AAindex accession** (for example ``KYTJ820101``).

When several indices share the same meaning, author, and year, a ``-N``
increment is appended to every member of that group (ordered by accession), so
identifiers are always unique - for example ``positional-aurora-1998-1``
through ``positional-aurora-1998-20``.

To find an index, search the table at the end of this page, or search from Python:

.. code-block:: python

   from sparrow.data import aaindex

   # every (identifier, accession, description)
   everything = aaindex.list_property_indices()

   # for example, all the hydrophobicity scales
   hydrophobicity = [row for row in everything if "hydroph" in row[2].lower()]

   # its description, authors, title, journal and PMID
   aaindex.property_metadata("hydropathy-kyte-1982")

   # the value it gives each amino acid
   aaindex.property_values("hydropathy-kyte-1982")

Notes
-----

* A few indices have no value for one or more residues in the source database.
  Requesting such an index for a sequence that contains an affected residue
  raises a ``ProteinException`` rather than returning a misleading number.
* The profile is the mean index value within each ``window_size`` window;
  ``end_mode`` and ``smooth`` behave exactly as in ``linear_sequence_profile``.
* :mod:`sparrow.data.aaindex` is documented in full in :doc:`../api/data`. The
  same indices, and the pairwise matrices of AAindex2 and AAindex3, can also be read
  through :mod:`sparrow.data.properties`; see :doc:`data`.

Property Index Reference
------------------------

Every index sparrow ships is listed below - all **569** of them. The table is
regenerated from the bundled database on every documentation build, so it cannot
fall out of step with what is actually installed.

* **Identifier** - the readable slug. Pass this (or the accession) as the ``mode``
  argument to :meth:`~sparrow.protein.Protein.linear_property_profile`.
* **Accession** - the AAindex1 accession, if you want to look it up in the `AAindex
  database <https://www.genome.jp/aaindex/>`_ itself. (VILL220101, CAOF260101 and
  CAOF260102 are sparrow's additions, and are not in AAindex.)
* **Description** - the original AAindex summary of what the score measures.
* **Source** - the publication the scale comes from, linked to PubMed where the
  database records a PMID (452 of the 569 do). Worth checking: many descriptions
  are terse, and several scales with near-identical descriptions differ in how they
  were derived.

The table is long, so use your browser's find (:kbd:`Ctrl+F` / :kbd:`Cmd+F`) to
search it.

.. include:: _property_index_table.rst
