"""Tests for sparrow.visualize.sequence_visuals.show_sequence."""

import re

import pytest

from sparrow import Protein
from sparrow.sparrow_exceptions import SparrowException
from sparrow.visualize.sequence_visuals import show_sequence

SEQ = "ACDEFGHIKL"


def test_returns_html_string():
    html = show_sequence(SEQ, return_raw_string=True)
    assert isinstance(html, str)
    assert html.startswith("<p")
    assert html.endswith("</p>")
    assert "<span" in html


def test_header_is_included():
    html = show_sequence(SEQ, header="my header", return_raw_string=True)
    assert "my header" in html
    # the malformed stray '>' before the header bold tag must not be present
    assert '">><b>' not in html


def test_blocksize_below_one_raises():
    with pytest.raises(SparrowException):
        show_sequence(SEQ, blocksize=0, return_raw_string=True)


def test_mutable_default_arguments_do_not_leak():
    # calling with defaults must not accumulate state across calls
    first = show_sequence(SEQ, return_raw_string=True)
    second = show_sequence(SEQ, return_raw_string=True)
    assert first == second


def test_bold_residues_render_bold():
    html = show_sequence("EEEE", bold_residues=["E"], return_raw_string=True)
    assert "<b>E</b>" in html


def test_protein_show_sequence_wrapper():
    html = Protein(SEQ).show_sequence(return_raw_string=True)
    assert isinstance(html, str) and "<span" in html


def _line_lengths(html):
    """How many residues are on each line."""
    return [line.count("<span") for line in html.split("<br>") if "<span" in line]


def test_a_line_holds_at_least_one_block():
    assert _line_lengths(show_sequence(SEQ * 3, blocksize=5, newline=10, return_raw_string=True)) == [10, 10, 10]
    # a newline smaller than the block gives lines of one block
    assert _line_lengths(show_sequence(SEQ * 3, newline=5, return_raw_string=True)) == [10, 10, 10]


def test_an_opaque_position_is_grey_whatever_its_residue():
    # B is not one of the 20 amino acids, so it is bold, and black unless opaque
    html = show_sequence("ABAB", opaque_positions=[1, 2], warnings=False, return_raw_string=True)
    assert html.count("#a9a9a9") == 2
    assert '<span style="color:#a9a9a9"><b>B</b></span>' in html
    assert '<span style="color:black"><b>B</b></span>' in html


def test_blocks_line_up_when_a_line_is_not_a_whole_number_of_them():
    html = show_sequence("A" * 60, blocksize=10, newline=25, return_raw_string=True)
    lines = [re.sub("<span[^>]*>|</?(span|p)[^>]*>", "", line) for line in html.split("<br>")]
    assert lines == ["A" * 10 + " " + "A" * 10 + " " + "A" * 5] * 2 + ["A" * 10]


def test_positions_outside_the_sequence_are_warned_of(capsys):
    arguments = {"bold_positions": [0, 3], "opaque_positions": [11], "return_raw_string": True}
    html = show_sequence(SEQ, **arguments)
    assert "positions [0, 11] are not in the sequence, which has 10 residues" in capsys.readouterr().out
    assert "<b>D</b>" in html
    show_sequence(SEQ, warnings=False, **arguments)
    assert capsys.readouterr().out == ""


def test_text_that_looks_like_html_is_shown_as_it_is():
    """A browser took <human> for a tag, so it was not shown."""
    html = show_sequence("A<C", header=">sp|P1 <human> A&B", warnings=False, return_raw_string=True)
    assert "<b>&gt;sp|P1 &lt;human&gt; A&amp;B</b>" in html
    assert "<b>&lt;</b>" in html
