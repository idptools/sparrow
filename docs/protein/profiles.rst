Linear Profiles
===============

A linear profile is a sequence parameter computed in a window that slides along
the sequence one residue at a time, giving one value per residue - the way to
*see* where along a sequence its charge, hydrophobicity or composition lies.
:doc:`../examples` plots one.

.. code-block:: python

   from sparrow import Protein

   p = Protein("MEEEKKKKSSSTTTDDDQQQQNNNNGGGGSSSSLLLVVVAAA")

   p.linear_sequence_profile(mode="NCPR", window_size=7)
   p.linear_composition_profile(["Q", "N"], window_size=8)
   p.linear_property_profile("hydropathy-kyte-1982", window_size=9)   # an AAindex scale

The three methods take the same ``window_size``, ``end_mode`` and ``smooth``
arguments, and differ in what each window is scored by:

* ``linear_sequence_profile`` - one of the built-in parameters, chosen by
  ``mode``: ``"FCR"``, ``"NCPR"``, ``"aromatic"``, ``"aliphatic"``,
  ``"polar"``, ``"proline"``, ``"positive"``, ``"negative"``,
  ``"hydrophobicity"`` (Kyte-Doolittle, shifted by +4.5 to run from 0 to 9),
  ``"seg-complexity"`` or ``"kappa"``.
* ``linear_composition_profile`` - the fraction of the window made up of any
  residues you choose.
* ``linear_property_profile`` - the mean of any of the 569 published
  amino-acid scales sparrow ships from the AAindex database, named by a
  readable identifier such as ``"hydropathy-kyte-1982"`` or by its AAindex
  accession. Every scale is listed, with its source, on
  :doc:`../power_user/aaindex`. These are the published values, so
  ``"hydropathy-kyte-1982"`` is 4.5 lower everywhere than the
  ``"hydrophobicity"`` mode above. A few scales have no value for some residue,
  and raise an error for a sequence that contains it.

The ends
--------

A window of ``w`` residues has ``len(sequence) - w + 1`` positions, so a profile
is shorter than its sequence unless its ends are filled in. ``end_mode`` says
how:

* ``"extend-ends"`` (the default) copies the first and last values outwards,
  so the profile has one value per residue;
* ``"zero-ends"`` fills them with zero;
* ``""`` leaves them off, giving the windows alone.

``smooth``, if given, smooths the profile with a Savitzky-Golay filter (a
third-order polynomial) over that many residues. Use an odd number of at least 5,
and no larger than the number of values in the profile.

For a whole list of sequences at once, :mod:`sparrow.properties.profiles` gives
the same profiles, and can profile *any* of sparrow's batch properties; see
:doc:`../power_user/properties`.

Windows with no kappa
---------------------

kappa needs a positive and a negative residue, and a window of at least 6
residues. In a ``"kappa"`` profile, a window without both charges is given as
``-1``, and with a ``window_size`` below 6 every window is. The ``-1`` marks the
window rather than measuring it, so leave it out of any average, and expect a lot
of them in a weakly charged sequence unless the window is wide. A kappa profile
with any ``-1`` cannot be smoothed: ``smooth`` raises a
:class:`~sparrow.sparrow_exceptions.SparrowException` saying how many windows
are undefined.

Reference
---------

.. autosummary::
   :nosignatures:

   sparrow.protein.Protein.linear_sequence_profile
   sparrow.protein.Protein.linear_composition_profile
   sparrow.protein.Protein.linear_property_profile

.. automethod:: sparrow.protein.Protein.linear_sequence_profile

.. automethod:: sparrow.protein.Protein.linear_composition_profile

.. automethod:: sparrow.protein.Protein.linear_property_profile
