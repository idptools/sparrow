Annotation Functions
====================

The annotations a ``Protein`` gives - low-complexity domains, prion-like domains,
eukaryotic linear motifs and phosphoisoforms (:doc:`../protein/annotations`) -
each come from a module in :mod:`sparrow.sequence_analysis`. Its functions take
a sequence, and some of them do more than the ``Protein`` methods do.

.. list-table::
   :header-rows: 1

   * - What
     - Module
     - Functions
   * - Eukaryotic linear motifs
     - :mod:`sparrow.sequence_analysis.elm`
     - ``find_all_elms``, ``compute_lost_elms``, ``compute_gained_elms``,
       ``compute_retained_elms``, ``parse_hgvs``
   * - Prion-like domains (PLAAC)
     - :mod:`sparrow.sequence_analysis.plaac.plaac`
     - ``score_sequence``, ``score_sequences``
   * - Low-complexity domains
     - :mod:`sparrow.sequence_analysis.sequence_complexity`
     - ``low_complexity_domains_holt``, ``low_complexity_domains_holt_permissive``
   * - Phosphoisoforms
     - :mod:`sparrow.sequence_analysis.phospho_isoforms`
     - ``phosphoisoforms``

What a substitution does to the motifs
--------------------------------------

:func:`~sparrow.sequence_analysis.elm.find_all_elms` is what ``Protein.elms``
calls. To see what a point substitution does to the motifs, give it in HGVS
notation (1-indexed, one- or three-letter codes) or as a ``(position, residue)``
tuple (0-indexed):

.. code-block:: python

   from sparrow import Protein
   from sparrow.sequence_analysis.elm import compute_gained_elms, compute_lost_elms, compute_retained_elms

   p = Protein("MKKRPKSPSGSPTSRRPLL")

   lost = compute_lost_elms(p, "p.S7A")       # or "p.Ser7Ala", or (6, "A")
   sorted(motif.identifier for motif in lost)
   # ['DOC_WW_Pin1_4', 'MOD_DYRK1A_RPxSP_1', 'MOD_GSK3_1', 'MOD_ProDKin_1']

   gained = compute_gained_elms(p, "p.S7A")
   kept = compute_retained_elms(p, "p.S7A")

An HGVS substitution's wild-type residue is checked against the sequence, so
``"p.K7A"`` raises here, where position 7 is S. Two matches are the same motif
when they have the same regular expression, functional site and start position,
so a motif is lost when no match of its class starts in the same place in the
mutant, and every motif lost or gained covers the substituted residue.
:func:`~sparrow.sequence_analysis.elm.parse_hgvs` reads a substitution on its
own.

.. _power-user-plaac:

PLAAC in full
-------------

:func:`~sparrow.sequence_analysis.plaac.plaac.score_sequence` gives every score
the PLAAC program reports - the HMM's prion-like domains and core, FoldIndex
disorder, PAPA prion propensity and the Michelitsch-Weissman Q/N score - as a
:class:`~sparrow.sequence_analysis.plaac.plaac.PLAACResult`, with the 1-based
positions of the original program. For many sequences,
:func:`~sparrow.sequence_analysis.plaac.plaac.score_sequences` builds the HMMs
once and scores them all:

.. code-block:: python

   from sparrow.sequence_analysis.plaac.plaac import score_sequence, score_sequences

   result = score_sequence("MFKSGNQNN" * 20)
   round(result.core_score, 2), result.prd_regions[0].prd_start, result.prd_regions[0].prd_end
   # (33.98, 1, 180)

   results = score_sequences({"A": "MFKSGNQNN" * 20, "B": "ACDEFGHIKLMNPQRSTVWY" * 10})

To score against a different background than the *S. cerevisiae* proteome, pass
``bg_freqs`` and lower ``alpha`` below 1: at ``alpha=1`` the *S. cerevisiae*
background is used whatever ``bg_freqs`` says, so ``score_sequence`` raises
rather than ignore it. ``fg_freqs`` replaces the frequencies of the prion-like
state, and needs all 20 amino acids, each above 0; so does ``bg_freqs`` at
``alpha=0``.

``prd_regions`` holds the prion-like domains of at least ``core_length``
residues, highest-scoring first; a shorter prion-like run is not a domain, but
shows in ``viterbi_path``. PLAAC also runs from the command line on a FASTA file,
as the original does::

   python -m sparrow.sequence_analysis.plaac.plaac -i my_sequences.fasta

.. _plaac-differences:

Differences from the original PLAAC
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

We checked the port against the `original Java program
<https://github.com/whitehead/plaac>`_ (commit ``6048688``, November 2026, just
after version 1.1.0) on the 5,880 yeast proteins that come with it, on short
fragments of 1 to 130 residues, and with other windows, core lengths and
backgrounds. The HMM, PLAAC, FoldIndex and PAPA scores and the prion-like domains
are the same for every sequence, apart from rounding in the last decimal place.

The original has some bugs, which are fixed here, so these results differ from
it on purpose:

.. list-table::
   :header-rows: 1
   :widths: 26 40 34

   * - What
     - In the original
     - In sparrow
   * - Mean charge, ``fi_mean_charge`` and ``disorder.charge`` (``FImeancharge``,
       ``CHARGE``)
     - The sign is the wrong way round: D and E count +1, and K and R -1.
     - K and R count +1, and D and E -1. FoldIndex uses the size of the charge
       and not its sign, so it is the same in both.
   * - Disordered residues, ``fi_num_disordered`` and ``fi_max_run``
       (``FInumaa``, ``FImaxrun``)
     - Always 0 for a protein with an even number of residues that is shorter
       than the window (40 residues or fewer by default), however disordered it
       is.
     - Counted the same way whether the number of residues is odd or even.
   * - Position of the best window, ``llr_start`` and ``core_start``
       (``LLRstart``, ``COREstart``)
     - Where several windows have the same highest score, which is common in
       repeats, rounding error decides which one is reported, and it can depend
       on the computer. The score itself is right.
     - The first of them. This moves the best window in 39 of the 5,880 yeast
       proteins and the core in 6, usually by one residue, and changes no scores.
   * - PAPA window, ``papa_seq`` (``PAPAaa``)
     - With no PAPA window, such as in a protein shorter than 41 residues, the
       first 20 residues are given as if they were one.
     - ``"-"``.
   * - Domain score, ``prd_score`` (``PRDscore``)
     - 0 for a protein with no prion-like domain, although PLAAC's own
       description of the column says NaN.
     - NaN.
   * - Ends of a domain, ``prd_start_seq`` and ``prd_end_seq`` (``STARTaa``,
       ``ENDaa``)
     - With ``core_length`` below 15, they can run past the ends of a short
       domain.
     - They stop at the ends of the domain.

These bugs are in how the original reads its input, so they only matter on the
command line:

* **The foreground file is never read.** ``-F`` opens the background file (``-B``)
  instead, and without one the LLR, core and domain scores are lost. sparrow
  reads the file it is given.
* **Spaces at the end of a line of sequence are scored as unknown residues**, and
  make the protein longer. sparrow ignores them.
* **A blank line ends the sequence**, so the rest of it is lost without a warning.
  sparrow skips blank lines.
* **A header with no sequence stops the program**, with an error. sparrow leaves
  that entry out.
* **Only the last of several stop codons is removed.** sparrow removes all of
  those at the end.
* **A sequence that starts with an unknown residue is counted in the background**,
  although sequences with unknown residues are meant to be left out. sparrow
  leaves it out.
* **A frequency of 0 for an amino acid gives scores of NaN or infinity.** sparrow
  refuses it, with an error naming the amino acid.

Two of the original's column descriptions are also wrong. LLRs are natural
logarithms, not base 4, and ``PAPAcombo`` is the same as ``PAPAprop``, not a
distance to PAPA's decision surface. sparrow gives the same numbers as the
original for both.

If you use PLAAC, please cite it: Lancaster AK, Nutter-Upham A, Lindquist S, King
OD. PLAAC: a web and command-line application to identify proteins with prion-like
amino acid composition. *Bioinformatics.* 2014;30(17):2501-2502.

Low-complexity domains
----------------------

The two searches ``Protein.low_complexity_domains`` chooses between with
``mode`` are functions of a sequence:

.. code-block:: python

   from sparrow.sequence_analysis.sequence_complexity import (
       low_complexity_domains_holt,
       low_complexity_domains_holt_permissive,
   )

   sequence = "QQQQQQQQ" + "AAAAAAAA" + "QQQQQQQQ"
   low_complexity_domains_holt(sequence, "Q", minimum_length=5)
   # [['QQQQQQQQ', 0, 8], ['QQQQQQQQ', 16, 24]]  - the eight As split them
   low_complexity_domains_holt_permissive(sequence, "Q", minimum_length=5)
   # [['QQQQQQQQAAAAAAAAQQQQQQQQ', 0, 24]]  - 16/24 = 67% Q passes 0.25
   low_complexity_domains_holt_permissive(sequence, "Q", minimum_length=5, fractional_threshold=0.7)
   # [['QQQQQQQQ', 0, 8], ['QQQQQQQQ', 16, 24]]  - but not 0.7

:mod:`sparrow.sequence_analysis.sequence_complexity` describes the search both
of them run.

Phosphoisoforms
---------------

:func:`~sparrow.sequence_analysis.phospho_isoforms.phosphoisoforms` is what
``Protein.generate_phosphoisoforms`` calls, and takes the ``Protein``:

.. code-block:: python

   from sparrow.sequence_analysis.phospho_isoforms import phosphoisoforms

   isoforms = phosphoisoforms(Protein("MKSPEEKTPRYS"), mode="custom", phosphosites=[2, 7])
   # the 4 isoforms of two sites

Reference
---------

The four modules are documented in full in :doc:`../api/sequence_analysis`.
