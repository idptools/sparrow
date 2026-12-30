"""Tests for sparrow.sequence_analysis.alignment.

There were none, which is why `SequenceAlignment(...)` shipped raising
``ValueError`` on construction with default arguments: sparrow defaulted
``medoid_threshold`` to 0, and pyFAMSA rejects any threshold below its
``medoid_seeds`` (100). Nothing exercised the constructor, so nothing caught it.

pyfamsa is installed only with sparrow's alignment extra, so these are skipped,
with the reason, where it is not installed. The test extra includes it, and CI
installs it, so they run there.
"""

import re

import pytest

pytest.importorskip("pyfamsa", reason="pyfamsa is not installed: it comes with sparrow's alignment extra")

from sparrow import Protein  # noqa: E402
from sparrow.sequence_analysis import alignment  # noqa: E402
from sparrow.sequence_analysis.alignment import SequenceAlignment  # noqa: E402

SEQUENCES = {
    "alpha": "MEEEKKKKSSSTTTDDDQQQ",
    "beta": "MEEEKKKASSSTTTDDDQQQ",
    "gamma": "MEEKKKKSSSTTTDD",
}


@pytest.fixture
def proteins():
    return {name: Protein(seq) for name, seq in SEQUENCES.items()}


def test_constructs_with_default_arguments(proteins):
    """The regression: defaults alone used to raise ValueError."""
    assert SequenceAlignment(proteins).aligner is not None


def test_default_leaves_pyfamsa_medoid_threshold_alone(proteins):
    """None must mean 'do not pass it', not 'pass 0'."""
    from pyfamsa import Aligner

    assert SequenceAlignment(proteins).aligner.medoid_threshold == Aligner().medoid_threshold


def test_explicit_medoid_threshold_is_forwarded(proteins):
    assert SequenceAlignment(proteins, medoid_threshold=500).aligner.medoid_threshold == 500


def test_msa_aligns_and_pads_to_equal_length(proteins):
    """Every aligned row must share one length, and gaps must appear."""
    msa = SequenceAlignment(proteins).construct_msa()
    rows = {seq.id.decode(): seq.sequence.decode() for seq in msa}
    assert set(rows) == set(SEQUENCES)
    assert len({len(r) for r in rows.values()}) == 1
    # gamma is the shortest input, so it must have been gapped
    assert "-" in rows["gamma"]
    # gaps aside, each row must still be its original sequence
    for name, row in rows.items():
        assert row.replace("-", "") == SEQUENCES[name]


def test_alignment_property_is_cached(proteins):
    sa = SequenceAlignment(proteins)
    assert sa.alignment is sa.alignment is sa.construct_msa()


def test_guide_tree_and_tree_heuristic_accept_documented_values(proteins):
    """The annotations must match what pyFAMSA actually accepts at runtime."""
    for tree in ("sl", "slink", "upgma", "nj"):
        assert SequenceAlignment(proteins, guide_tree=tree).aligner.guide_tree == tree
    for heuristic in (None, "medoid", "parttree"):
        sa = SequenceAlignment(proteins, medoid_threshold=200, tree_heuristic=heuristic)
        assert sa.aligner.tree_heuristic == heuristic


def test_save_msa_round_trips(proteins, tmp_path):
    import protfasta

    target = tmp_path / "msa.fasta"
    SequenceAlignment(proteins).save_msa(str(target))
    # alignment=True is required: the file contains gap characters, which
    # protfasta rejects under its default invalid_sequence_action="fail"
    written = protfasta.read_fasta(str(target), alignment=True)
    assert set(written) == set(SEQUENCES)
    assert len({len(v) for v in written.values()}) == 1


def test_html_display_warns_of_invalid_residues_but_not_of_gaps(proteins, capsys):
    pytest.importorskip("IPython", reason="IPython shows the HTML")
    aligned = SequenceAlignment(proteins)
    assert any(b"-" in row.sequence for row in aligned.alignment), "nothing to test without a gap"
    aligned.display_msa(html=True)
    assert "Warning" not in capsys.readouterr().out

    with_unknown = {name: Protein(sequence) for name, sequence in SEQUENCES.items()} | {
        "delta": Protein("MEEEKKKXSSST")
    }
    SequenceAlignment(with_unknown).display_msa(html=True)
    warnings_printed = [line for line in capsys.readouterr().out.splitlines() if "Warning" in line]
    assert len(warnings_printed) == 1
    assert "(X)" in warnings_printed[0]


@pytest.fixture
def long_names():
    """Sequences with names longer than the default padding, too long for one line of HTML."""
    first = "MEEEKKKKSSSTTTDDDQQQ" * 4
    return SequenceAlignment({"sp|P12345|FIRST_HUMAN": Protein(first), "short": Protein(first[:30] + first[36:])})


def test_the_sequences_line_up_whatever_the_length_of_their_names(long_names, capsys):
    long_names.display_msa()
    lines = capsys.readouterr().out.splitlines()
    rows = {row.id.decode(): row.sequence.decode() for row in long_names.alignment}
    width = len("sp|P12345|FIRST_HUMAN")
    assert lines == [f"{name.ljust(width)} {sequence}" for name, sequence in rows.items()]


def test_the_html_alignment_keeps_every_sequence_in_the_same_columns(long_names, monkeypatch):
    """Each sequence used to be wrapped on its own, apart from its name, so it did not read as an alignment."""
    shown = []
    monkeypatch.setattr(alignment, "display", lambda html: shown.append(html.data))
    long_names.display_msa(html=True)

    (html,) = shown
    text = re.sub("<[^>]*>", "", html)
    stretches = [stretch.split("\n") for stretch in text.split("\n\n")]
    rows = {row.id.decode(): row.sequence.decode() for row in long_names.alignment}
    width = len("sp|P12345|FIRST_HUMAN") + 1
    assert [[line[:width].strip() for line in stretch] for stretch in stretches] == [list(rows)] * len(stretches)
    for index, sequence in enumerate(rows.values()):
        assert "".join(stretch[index][width:] for stretch in stretches) == sequence
