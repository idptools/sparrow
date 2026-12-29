"""Tests for the PLAAC entry points: score_sequence and score_sequences must refuse
the same inputs, and agree on what they score; and for the prion-like domains
they return, which are the runs of at least core_length residues."""

import numpy as np
import pytest

from sparrow.sequence_analysis.plaac.plaac import score_sequence, score_sequences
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
