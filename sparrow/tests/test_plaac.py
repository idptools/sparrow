"""Tests for the PLAAC entry points: score_sequence and score_sequences must refuse
the same inputs, and agree on what they score; for the prion-like domains
they return, which are the runs of at least core_length residues; and against
the original Java program, and the bugs in it that are fixed here."""

from pathlib import Path

import numpy as np
import pytest

from sparrow.sequence_analysis.plaac.plaac import (
    highest_scoring_window,
    main,
    score_sequence,
    score_sequences,
)
from sparrow.sparrow_exceptions import SparrowException

PRION_LIKE = "MFKSGNQNN" * 20
ORDINARY = "ACDEFGHIKLMNPQRSTVWY" * 10

# a custom background, which only counts when alpha is below 1
UNIFORM_BACKGROUND = dict.fromkeys("ACDEFGHIKLMNPQRSTVWY", 0.05)
MIXED_ALPHA = 0.5

# two prion-like runs, one shorter than the default core_length of 60 and one
# longer, and where PLAAC puts them
SHORT_RUN = "QN" * 15
LONG_RUN = "QN" * 50
TWO_RUNS = ORDINARY + SHORT_RUN + ORDINARY + LONG_RUN + ORDINARY
SHORT_RUN_POSITIONS = (200, 230)
LONG_RUN_POSITIONS = (430, 530)

# nine yeast proteins, and what the original Java program gives for them
# (https://github.com/whitehead/plaac at 6048688, 4 commits after v1.1.0, run with -s)
ORIGINAL_FASTA = Path(__file__).parent / "test_data" / "plaac_original.fasta"
ORIGINAL_TABLE = Path(__file__).parent / "test_data" / "plaac_original.tsv"

# the original writes three decimals, and the two programs can round the last one differently
ORIGINAL_ROUNDING = 0.00101


def test_score_sequences_matches_score_sequence():
    batch = score_sequences({"prion_like": PRION_LIKE, "ordinary": ORDINARY})
    for name, sequence in (("prion_like", PRION_LIKE), ("ordinary", ORDINARY)):
        single = score_sequence(sequence)
        # assert_equal treats NaN as equal to NaN: a sequence with no prion-like
        # core has a NaN core score
        np.testing.assert_equal(
            (batch[name].core_score, batch[name].core_start, batch[name].core_end),
            (single.core_score, single.core_start, single.core_end),
        )


@pytest.mark.parametrize("empty", ["", "*", "**"])
def test_an_empty_sequence_raises_in_both(empty):
    with pytest.raises(ValueError, match="Empty sequence"):
        score_sequence(empty)
    with pytest.raises(ValueError, match="'blank'"):
        score_sequences({"fine": PRION_LIKE, "blank": empty})


def test_score_sequences_names_every_empty_sequence():
    with pytest.raises(ValueError, match="'first'.*'second'"):
        score_sequences({"first": "", "fine": PRION_LIKE, "second": "*"})


def test_a_background_alpha_ignores_raises_in_both():
    with pytest.raises(ValueError, match="alpha=1.0"):
        score_sequence(PRION_LIKE, bg_freqs=UNIFORM_BACKGROUND)
    with pytest.raises(ValueError, match="alpha=1.0"):
        score_sequences({"prion_like": PRION_LIKE}, bg_freqs=UNIFORM_BACKGROUND)


def test_a_background_with_a_lower_alpha_is_used_by_both():
    single = score_sequence(PRION_LIKE, alpha=MIXED_ALPHA, bg_freqs=UNIFORM_BACKGROUND)
    batch = score_sequences({"prion_like": PRION_LIKE}, alpha=MIXED_ALPHA, bg_freqs=UNIFORM_BACKGROUND)
    assert batch["prion_like"].core_score == single.core_score


def _positions(regions):
    """The start and end of each prion-like domain."""
    return [(region.prd_start, region.prd_end) for region in regions]


def test_a_run_shorter_than_core_length_is_not_a_prion_like_domain():
    assert _positions(score_sequence(TWO_RUNS).prd_regions) == [LONG_RUN_POSITIONS]
    # a shorter core lets the short run in too
    regions = score_sequence(TWO_RUNS, core_length=len(SHORT_RUN)).prd_regions
    assert sorted(_positions(regions)) == [SHORT_RUN_POSITIONS, LONG_RUN_POSITIONS]


def test_a_sequence_with_only_a_short_run_has_no_prion_like_domain():
    result = score_sequence(ORDINARY + SHORT_RUN + ORDINARY)
    assert result.prd_regions == []
    assert (result.prd_start, result.prd_end, result.prd_length) == (0, -1, 0)
    assert np.isnan(result.core_score)
    # the run itself is still in the path
    assert sum(result.viterbi_path) > 0


@pytest.mark.parametrize("core_length", [len(SHORT_RUN), 60])
def test_the_top_level_fields_are_the_first_region(core_length):
    result = score_sequence(TWO_RUNS, core_length=core_length)
    first = result.prd_regions[0]
    for field in ("prd_start", "prd_end", "prd_length", "core_start", "core_end", "core_score"):
        assert getattr(result, field) == getattr(first, field), field


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"alpha": 1.5}, "alpha"),
        ({"alpha": -0.1}, "alpha"),
        ({"alpha": float("nan")}, "alpha"),
        ({"core_length": 0}, "core_length"),
        ({"core_length": 20.5}, "core_length"),
        ({"window_fi": 0}, "window_fi"),
        ({"window_papa": -1}, "window_papa"),
        ({"fg_freqs": UNIFORM_BACKGROUND | {"Q": -0.1}}, "'Q'"),
        ({"fg_freqs": UNIFORM_BACKGROUND | {"Q": float("nan")}}, "'Q'"),
        ({"fg_freqs": dict.fromkeys("ACDEFGHIKLMNPQRSTVWY", 0.0)}, "none above 0"),
        ({"fg_freqs": {"Q": 0.5, "N": 0.5}}, "These have none: A, C"),
        ({"alpha": 0.0, "bg_freqs": {"Q": 0.5, "N": 0.5}}, "These have none: A, C"),
    ],
)
def test_settings_that_cannot_be_used_raise_in_both(settings, message):
    with pytest.raises(SparrowException, match=message):
        score_sequence(PRION_LIKE, **settings)
    with pytest.raises(SparrowException, match=message):
        score_sequences({"prion_like": PRION_LIKE}, **settings)


def test_a_residue_left_out_of_the_background_counts_as_zero():
    without_w = {residue: 0.05 for residue in UNIFORM_BACKGROUND if residue != "W"}
    left_out = score_sequence(PRION_LIKE, alpha=MIXED_ALPHA, bg_freqs=without_w)
    given_as_zero = score_sequence(PRION_LIKE, alpha=MIXED_ALPHA, bg_freqs=without_w | {"W": 0.0})
    assert left_out.core_score == given_as_zero.core_score


def _table(text):
    """A summary table as a dict of rows by name, each a dict of values by column."""
    header, *rows = [line.split("\t") for line in text.splitlines()]
    assert all(len(row) == len(header) for row in rows)
    return {row[0]: dict(zip(header, row)) for row in rows}


def _original_with_its_bugs_fixed(row):
    """A row of the original's table, with the three columns that differ on purpose changed."""
    fixed = dict(row)
    fixed["FImeancharge"] = str(-float(row["FImeancharge"]))
    if row["PRDcount"] == "0":
        fixed["PRDscore"] = "NaN"
    if row["PAPAcen"] == "0":
        fixed["PAPAaa"] = "-"
    return fixed


def test_the_command_line_matches_the_original_program(capsys):
    main(["-i", str(ORIGINAL_FASTA), "-s"])
    ours = _table(capsys.readouterr().out)
    original = _table(ORIGINAL_TABLE.read_text())
    assert list(ours) == list(original)

    for name, row in original.items():
        expected = _original_with_its_bugs_fixed(row)
        assert list(ours[name]) == list(expected)
        for column, value in expected.items():
            try:
                number = float(value)
            except ValueError:
                assert ours[name][column] == value, (name, column)
            else:
                assert float(ours[name][column]) == pytest.approx(number, abs=ORIGINAL_ROUNDING, nan_ok=True), (
                    name,
                    column,
                )


def test_the_mean_charge_has_the_right_sign():
    assert score_sequence("K" * 50).fi_mean_charge == 1
    assert score_sequence("E" * 50).fi_mean_charge == -1
    # the original's sign made no difference to FoldIndex, which uses the size of the charge
    assert score_sequence("GK" * 25).fi_mean_combo < score_sequence("G" * 50).fi_mean_combo


@pytest.mark.parametrize("length", [5, 6, 39, 40, 41, 42])
def test_disorder_is_found_whether_the_length_is_odd_or_even(length):
    result = score_sequence("E" * length)
    assert (result.fi_num_disordered, result.fi_max_run) == (length, length)


def test_the_first_of_several_equal_windows_is_used():
    # every window of three has the same three numbers in it, so the same sum
    scores = [0.1, 0.2, 0.3] * 5
    # with differences between running totals, as the original does it, rounding picks a later one
    running_totals = np.concatenate([[0], np.cumsum(scores)])
    assert np.argmax(running_totals[3:] - running_totals[:-3]) > 0
    assert highest_scoring_window(scores, 3).start == 0


def test_the_best_window_is_the_best_of_every_window():
    scores = np.random.default_rng(seed=1).normal(size=50)
    for length in (1, 7, 50):
        totals = [scores[start : start + length].sum() for start in range(50 - length + 1)]
        best = highest_scoring_window(list(scores), length)
        assert (best.start, best.end) == (np.argmax(totals), np.argmax(totals) + length - 1)
        assert best.score == pytest.approx(max(totals))
    assert np.isnan(highest_scoring_window(list(scores), 51).score)


def test_a_protein_with_no_domain_or_papa_window_has_no_value_for_them():
    result = score_sequence(ORDINARY[:30])
    assert np.isnan([result.prd_score, result.core_score, result.papa_prop]).all()
    assert (result.papa_center, result.papa_seq) == (0, "-")


def test_the_ends_of_a_short_domain_stay_within_it():
    domain = "QN" * 5
    result = score_sequence(ORDINARY + domain + ORDINARY, core_length=len(domain))
    assert result.prd_length < 15
    assert result.prd_start_seq == result.prd_end_seq == result.prd_seq


def test_the_command_line_keeps_a_name_with_tabs_in_one_column(tmp_path, capsys):
    fasta, names = tmp_path / "in.fasta", tmp_path / "names.txt"
    fasta.write_text(f">P1\tGENE\n{ORDINARY}\n>P2\n{ORDINARY}\n>empty\n")
    names.write_text("P1\tGENE\nP2\tA title\n")

    main(["-i", str(fasta), "-s"])
    assert list(_table(capsys.readouterr().out)) == ["P1 GENE", "P2"]

    main(["-i", str(fasta), "-s", "-p", str(names)])
    rows = [line.split("\t") for line in capsys.readouterr().out.splitlines() if not line.startswith("#")]
    assert {row[1] for row in rows[1:]} == {"P1 GENE", "A title"}
    assert {len(row) for row in rows} == {16}


def test_the_foreground_file_is_used(tmp_path, capsys):
    # the original reads the background file's name here by mistake
    frequencies = tmp_path / "foreground.txt"
    frequencies.write_text("0.05\n" * 22)
    main(["-i", str(ORIGINAL_FASTA), "-F", str(frequencies)])
    foreground_line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("## fg_used"))
    assert "A=0.05000;C=0.05000;" in foreground_line
