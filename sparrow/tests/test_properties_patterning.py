"""Tests for sparrow.properties.patterning.

Every statistic is pinned against **golden reference values captured from the
Cython extensions before they were removed**
(``test_data/cython_patterning_golden_v1.npz``, 400 randomly generated cases).
IWD, SCD and SHD were computed in ``double`` on both sides, so they agree to
~1e-13 or better. kappa carried its intermediates in C ``float`` there and
``float64`` here, so it agrees to ~1e-6, and
``test_kappa_is_more_accurate_than_the_cython_code`` shows the gap is the
compiled code's precision rather than an error here.

The last section pins the reason this module exists: NARDINI's omega and pair
features, kappa, delta and the patterning percentile are one statistic, computed
by one function, and agree with each other exactly.
"""

import random
from fractions import Fraction

import numpy as np
import pytest

from sparrow import Protein
from sparrow.nardini.groups import TYPES_8, patterning_feature_names
from sparrow.nardini.patterning import patterning_values
from sparrow.properties import encoding, patterning
from sparrow.sparrow_exceptions import PatterningException, SparrowException

from . import reference_data_path

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# groups spanning binary mode, singletons, and multi-residue sets
GROUP_PAIRS = [
    (["E", "D"], ["K", "R"]),
    (["Q"], ["N"]),
    (["G"], []),
    (["S", "T"], []),
    (["A"], ["G"]),
    (list("STNQCH"), list("ILMV")),
    (["W"], ["C"]),
]

# single precision is ~1.2e-7 relative; allow a small multiple for accumulation
KAPPA_TOLERANCE = 1e-5
DOUBLE_TOLERANCE = 1e-12


def _random_sequence(rng, length):
    return "".join(rng.choice(AMINO_ACIDS) for _ in range(length))


# =====================================================================
# golden reference values captured from the Cython extensions
# =====================================================================


@pytest.fixture(scope="module")
def golden():
    """400 cases scored by the Cython extensions before they were removed."""
    data = np.load(reference_data_path("cython_patterning_golden_v1.npz"), allow_pickle=False)
    return {key: data[key] for key in data.files}


def _case(golden, index):
    return dict(
        sequence=str(golden["sequence"][index]),
        group1=list(str(golden["group1"][index])),
        group2=list(str(golden["group2"][index])),
        targets=list(str(golden["targets"][index])),
        scd_group1=list(str(golden["scd_group1"][index])),
        scd_group2=list(str(golden["scd_group2"][index])),
        window_size=int(golden["window_size"][index]),
    )


def test_golden_fixture_is_intact(golden):
    assert len(golden["sequence"]) == 400
    # the fixture must exercise both real values and the -1 sentinel
    assert np.count_nonzero(golden["kappa_x_flat"] == -1) > 5
    assert np.count_nonzero(golden["kappa_x_flat"] != -1) > 300


def test_kappa_x_matches_cython_golden(golden):
    for index in range(len(golden["sequence"])):
        case = _case(golden, index)
        for key, flatten in (("kappa_x_flat", True), ("kappa_x_noflat", False)):
            expected = float(golden[key][index])
            got = patterning.kappa_x(case["sequence"], case["group1"], case["group2"], case["window_size"], flatten)[0]
            if expected == -1:
                assert got == -1
            else:
                assert got == pytest.approx(expected, rel=KAPPA_TOLERANCE, abs=1e-9), f"case {index}"


def test_sigma_matches_cython_golden(golden):
    for index in range(len(golden["sequence"])):
        case = _case(golden, index)
        got = patterning.sigma(case["sequence"], case["group1"], case["group2"] or ["K"])[0]
        assert got == pytest.approx(float(golden["sigma"][index]), rel=DOUBLE_TOLERANCE, abs=1e-15), f"case {index}"


def test_delta_matches_cython_golden(golden):
    for index in range(len(golden["sequence"])):
        case = _case(golden, index)
        got = patterning.delta(case["sequence"], case["group1"], case["group2"] or ["K"], case["window_size"])[0]
        assert got == pytest.approx(float(golden["delta"][index]), rel=DOUBLE_TOLERANCE, abs=1e-15), f"case {index}"


def test_patterning_percentile_statistic_matches_cython_golden(golden):
    """The deterministic half of patterning_percentile.

    Only the observed statistic can be compared - the null distribution depends
    on the RNG, and this implementation deliberately uses a different one.
    """
    for index in range(len(golden["sequence"])):
        case = _case(golden, index)
        _, observed, _ = patterning.patterning_percentile(
            case["sequence"], case["targets"], case["window_size"], 1, 1, return_distribution=True
        )
        assert observed[0] == pytest.approx(
            float(golden["percentile_observed"][index]), rel=KAPPA_TOLERANCE, abs=1e-9
        ), f"case {index}"


def test_kappa_is_more_accurate_than_the_cython_code(golden):
    """The residual kappa difference is the extension's single precision.

    Replaying its arithmetic in float32 lands far closer to the golden values
    than float64 does, which is only possible if the gap comes from the compiled
    code's precision rather than from an error here.
    """

    def float32_replica(sequence, group1, group2, window):
        ternary = encoding.ternarize_winged(sequence, group1, group2, window).astype(int)
        winged_length = ternary.size
        f32 = np.float32

        n_a = int((ternary == 1).sum())
        n_b = int((ternary == -1).sum())
        frac_a, frac_b = f32(n_a / winged_length), f32(n_b / winged_length)
        sigma = (
            f32(0.0) if (n_a + n_b) == 0 else f32(f32(frac_a - frac_b) * f32(frac_a - frac_b) / f32(frac_a + frac_b))
        )

        def delta(arr):
            total = f32(0.0)
            n_windows = winged_length - window + 1
            for start in range(n_windows):
                chunk = arr[start : start + window]
                a, b = int((chunk == 1).sum()), int((chunk == -1).sum())
                if a + b == 0:
                    asym = f32(0.0)
                else:
                    fa, fb = f32(a / window), f32(b / window)
                    asym = f32(f32(fa - fb) * f32(fa - fb) / f32(fa + fb))
                diff = f32(asym - sigma)
                total = f32(total + f32(diff * diff))
            return f32(total / f32(n_windows))

        segregated = patterning.segregated_arrangements(ternary.astype(np.int8)[None, :], window)[0].astype(int)
        return float(f32(delta(ternary) / delta(segregated)))

    float32_errors, float64_errors = [], []
    for index in range(80):
        case = _case(golden, index)
        expected = float(golden["kappa_x_noflat"][index])
        if expected == -1:
            continue
        got = patterning.kappa_x(case["sequence"], case["group1"], case["group2"], case["window_size"])[0]
        float64_errors.append(abs(expected - got))
        float32_errors.append(
            abs(expected - float32_replica(case["sequence"], case["group1"], case["group2"], case["window_size"]))
        )

    assert len(float64_errors) > 40
    assert np.mean(float32_errors) < np.mean(float64_errors) / 5


# =====================================================================
# kappa -- edge cases and error handling
# =====================================================================


def test_kappa_window_larger_than_sequence_returns_sentinel():
    assert patterning.kappa_x("ACDEF", ["E"], ["K"], 10, True)[0] == -1


def test_kappa_absent_group_returns_sentinel():
    # no E/D anywhere, then no K/R anywhere
    assert patterning.kappa_x(["KKKKRRRRKKKK", "EEEEDDDDEEEE"], ["E", "D"], ["K", "R"], 5, True).tolist() == [-1, -1]


def test_kappa_binary_mode_needs_only_group1():
    """With an empty group2 the second-group sentinel does not apply.

    Every residue is in group1 here, so the group2 count is zero - which would
    trip the sentinel if group2 had been supplied. In binary mode it must not.

    The value is 1.0, which is correct rather than degenerate: a single
    homogeneous block *is* the maximally segregated arrangement of its own
    composition, so delta equals delta_max.
    """
    value = patterning.kappa_x("GGGGGGGGGGGG", ["G"], [], 5, True)[0]
    assert value == pytest.approx(1.0)

    # a group1 that is genuinely absent still trips the first sentinel
    assert patterning.kappa_x("AAAAAAAAAAAA", ["G"], [], 5, True)[0] == -1


def test_kappa_rejects_small_window():
    with pytest.raises(PatterningException):
        patterning.kappa_x("ACDEFGHIK", ["E"], ["K"], 1)


def test_kappa_rejects_empty_group1():
    with pytest.raises(PatterningException):
        patterning.kappa_x("ACDEFGHIK", [], ["K"], 5)


def test_kappa_flatten_caps_at_one():
    # a hugely skewed composition can push kappa above 1
    sequence = "E" + "K" * 200
    unflattened = patterning.kappa_x(sequence, ["E"], ["K"], 5, flatten=False)[0]
    flattened = patterning.kappa_x(sequence, ["E"], ["K"], 5, flatten=True)[0]

    assert flattened <= 1.0
    if unflattened > 1:
        assert flattened == 1.0


def test_kappa_x_caps_at_one_by_default_as_compute_kappa_x_does():
    sequence = "K" * 40 + "EE" + "K" * 40
    assert patterning.kappa_x(sequence, ["E"], ["K"], 6, flatten=False)[0] > 1
    assert patterning.kappa_x(sequence, ["E"], ["K"], 6)[0] == Protein(sequence).compute_kappa_x("E", "K") == 1.0


def test_blocky_kappa_exceeds_mixed():
    blocky, mixed = patterning.kappa_x(["E" * 20 + "K" * 20, "EK" * 20], ["E"], ["K"], 5, True)
    assert 0 <= mixed < blocky <= 1


def test_charge_kappa_is_the_mean_of_windows_five_and_six():
    sequence = "MEEEKKKKSSSTTTDDDQQQQNNNNGGGGRRRRDDDD"
    k5 = patterning.kappa_x(sequence, ["R", "K"], ["E", "D"], 5, True)[0]
    k6 = patterning.kappa_x(sequence, ["R", "K"], ["E", "D"], 6, True)[0]
    assert patterning.kappa(sequence)[0] == (k5 + k6) / 2
    assert patterning.kappa(["EK", "EKEKE"]).tolist() == [-1, -1]


# =====================================================================
# batches
# =====================================================================


def test_kappa_x_of_a_ragged_batch_matches_one_at_a_time():
    """Sequences of different lengths, scored together and alone, to the last bit."""
    rng = random.Random(7)
    sequences = [_random_sequence(rng, rng.randint(3, 150)) for _ in range(120)]
    for group1, group2 in GROUP_PAIRS:
        batch = patterning.kappa_x(sequences, group1, group2, 5, True)
        alone = [patterning.kappa_x(sequence, group1, group2, 5, True)[0] for sequence in sequences]
        assert batch.tolist() == alone


def test_kappa_from_ternary_scores_scrambles_as_kappa_x_does():
    rng = random.Random(8)
    for _ in range(10):
        length = rng.randint(12, 150)
        base = _random_sequence(rng, length)
        scrambles = ["".join(rng.sample(base, length)) for _ in range(32)]
        group1, group2 = rng.choice(GROUP_PAIRS)
        window = rng.choice([3, 5, 6])

        codes = np.stack([encoding.residue_codes(s) for s in scrambles])
        ternary = encoding.ternarize_winged_batch(codes, group1, group2, window)
        got = patterning.kappa_from_ternary(ternary, window, True, group2_present=len(group2) > 0)
        expected = patterning.kappa_x(scrambles, group1, group2, window, True)
        assert got.tolist() == expected.tolist()


def test_kappa_x_of_an_empty_batch():
    assert patterning.kappa_x([], ["E"], ["K"], 5).shape == (0,)


def test_delta_of_a_sequence_shorter_than_the_window_is_nan():
    assert np.isnan(patterning.delta("EKE", ["E"], ["K"], 5)[0])


# =====================================================================
# patterning percentile
# =====================================================================


def test_patterning_percentile_ranks_blocky_above_mixed():
    percentiles = patterning.patterning_percentile(["Q" * 20 + "A" * 20, "QA" * 20], ["Q"], 5, 1000, 1)
    assert percentiles[0] == pytest.approx(1.0)
    assert percentiles[1] == pytest.approx(0.0, abs=0.01)


def test_patterning_percentile_is_reproducible_and_batch_independent():
    sequence = "MEEEKKKKSSSTTTDDDQQQQNNNN"
    alone = patterning.patterning_percentile(sequence, ["E", "D"], 5, 500, 17)
    together = patterning.patterning_percentile(["GSGSGSGSGS", sequence], ["E", "D"], 5, 500, 17)
    assert alone[0] == together[1]


def test_patterning_percentile_return_distribution():
    percentile, observed, null = patterning.patterning_percentile(
        "MEEEKKKKSSSTTTDDDQQQQNNNN", ["E", "D"], 5, 200, 1, return_distribution=True
    )
    assert null.shape == (1, 200)
    # the null is returned sorted, as in the compiled version
    assert np.all(np.diff(null[0]) >= 0)
    # and the percentile is the fraction of the null at or below the observation
    assert percentile[0] == pytest.approx(np.count_nonzero(null[0] <= observed[0]) / 200)


def _exact_binary_delta(in_group, window_size):
    """delta of one group against everything else, as an exact fraction."""
    length = len(in_group)
    whole = Fraction((2 * sum(in_group) - length) ** 2, length**2)
    windows = [sum(in_group[start : start + window_size]) for start in range(length - window_size + 1)]
    deviations = [(Fraction((2 * inside - window_size) ** 2, window_size**2) - whole) ** 2 for inside in windows]
    return sum(deviations) / len(deviations)


@pytest.mark.parametrize(
    ("sequence", "group"),
    [
        # one Q away from both ends: every shuffle ties it or falls below it, so it is 1.0
        ("NFCKKTRGPPMHLIAQSWYTVHHCMYVHERECFASPLVKKSPMRETNCCMTKSHHI", "Q"),
        ("A" * 40 + "Q" + "A" * 9, "Q"),
        ("GSGSQGSGSGSGSGSGQSGSGSGSGSGSGSGSGSQGSGSG", "Q"),
    ],
)
def test_patterning_percentile_counts_ties(sequence, group):
    # equal deltas are summed in a different order in each shuffle, so they can
    # differ in the last bit; the same shuffles in exact fractions say which tie
    window_size, count, seed = 5, 300, 1
    in_group = np.array([residue in group for residue in sequence], dtype=int)
    order = np.random.default_rng(seed).random((count, len(sequence))).argsort(axis=1)
    observed = _exact_binary_delta(in_group.tolist(), window_size)
    no_blockier = sum(_exact_binary_delta(shuffle, window_size) <= observed for shuffle in in_group[order].tolist())

    percentile = patterning.patterning_percentile(sequence, list(group), window_size, count, seed)
    assert percentile[0] == no_blockier / count


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(count=0), "at least 1"),
        (dict(count=-5), "at least 1"),
        (dict(count=10.5), "whole number"),
        (dict(window_size=100), "larger than sequence"),
        (dict(window_size=1), "2 or larger"),
        (dict(group=[]), "group is empty"),
        (dict(seed="not-an-int"), "seed"),
    ],
)
def test_patterning_percentile_validation(kwargs, match):
    call = dict(sequences="MEEEKKKKSSSTTTDDD", group=["E"], window_size=5, count=10, seed=1)
    call.update(kwargs)
    with pytest.raises(PatterningException, match=match):
        patterning.patterning_percentile(**call)


def test_binary_asymmetry():
    values = patterning.binary_asymmetry(["QQQQAAAA", "QQQQQQQQ", "AAAAAAAA", ""], ["Q"])
    assert values.tolist() == [0.0, 1.0, 1.0, 0.0]


# =====================================================================
# one statistic: NARDINI, kappa's delta, delta and the percentile agree
# =====================================================================

NARDINI_SEQUENCES = [
    "MEEEKKKKSSSTTTDDDQQQQNNNNGGGSSSEEEKKKWWWAAPPGSGSRRDE",
    "GRGRGGYGGSSSSQQQQAAAPPPGSGSKKKEEE" * 2,
]


@pytest.mark.parametrize("sequence", NARDINI_SEQUENCES)
def test_nardini_omega_is_the_patterning_percentile_statistic(sequence):
    """One type against all the rest, without wings, is exactly the percentile's delta."""
    names = patterning_feature_names("8")
    values = patterning_values(sequence, min_fraction=0.0)
    compared = 0
    for type_name, residues in TYPES_8.items():
        if not any(residue in sequence for residue in residues):
            continue  # NARDINI does not evaluate an absent type, and reports 0
        _, observed, _ = patterning.patterning_percentile(sequence, list(residues), 5, 1, 1, return_distribution=True)
        assert values[names.index(f"{type_name}-{type_name}")] == observed[0], type_name
        compared += 1
    assert compared >= 5


@pytest.mark.parametrize("sequence", NARDINI_SEQUENCES)
def test_nardini_pair_features_are_delta(sequence):
    """Two types against each other, without wings, is exactly Das & Pappu's delta."""
    names = patterning_feature_names("8")
    values = patterning_values(sequence, min_fraction=0.0)
    present = [(name, residues) for name, residues in TYPES_8.items() if any(r in sequence for r in residues)]
    compared = 0
    for i, (name_i, residues_i) in enumerate(present):
        for name_j, residues_j in present[i + 1 :]:
            expected = patterning.delta(sequence, list(residues_i), list(residues_j), 5)[0]
            assert values[names.index(f"{name_i}-{name_j}")] == expected, (name_i, name_j)
            compared += 1
    assert compared >= 10


# =====================================================================
# inverse-weighted distance
# =====================================================================


def test_iwd_matches_cython_golden(golden):
    for index in range(len(golden["sequence"])):
        case = _case(golden, index)
        got = patterning.iwd(case["sequence"], case["targets"])[0]
        assert got == pytest.approx(float(golden["iwd"][index]), rel=DOUBLE_TOLERANCE, abs=1e-14), f"case {index}"


def test_charged_iwd_matches_cython_golden(golden):
    for index in range(len(golden["sequence"])):
        case = _case(golden, index)
        for charge, key in (("-", "iwd_charge_neg"), ("+", "iwd_charge_pos")):
            got = patterning.iwd_charged_weighted(case["sequence"], charge)[0]
            assert got == pytest.approx(float(golden[key][index]), rel=DOUBLE_TOLERANCE, abs=1e-14), (
                f"case {index} charge {charge}"
            )
        got = patterning.bivariate_iwd_charged_weighted(case["sequence"])[0]
        assert got == pytest.approx(float(golden["iwd_bivariate"][index]), rel=DOUBLE_TOLERANCE, abs=1e-14), (
            f"case {index}"
        )


def test_iwd_edge_cases():
    # no targets, a single target (no pair to sum over), and an empty sequence
    assert patterning.iwd(["AAAA", "AAQAA", ""], ["Q"]).tolist() == [0.0, 0.0, 0.0]


def test_iwd_clustered_exceeds_dispersed():
    clustered, dispersed = patterning.iwd(["AAAAAQQQQQ", "AQAQAQAQAQ"], ["Q"])
    assert clustered > dispersed


def test_iwd_matches_the_pairwise_definition():
    """The FFT autocorrelation must give the explicit pairwise sum, dense or sparse."""
    rng = random.Random(13)
    for _ in range(40):
        sequence = _random_sequence(rng, rng.randint(2, 300))
        targets = rng.sample(list(AMINO_ACIDS), rng.randint(1, 10))
        positions = [i for i, residue in enumerate(sequence) if residue in targets]
        if positions:
            pairwise = sum(1 / abs(i - j) for i in positions for j in positions if i != j) / len(positions)
        else:
            pairwise = 0.0
        assert patterning.iwd(sequence, targets)[0] == pytest.approx(pairwise, rel=DOUBLE_TOLERANCE, abs=1e-14)


def test_iwd_from_masks_with_every_position_occupied():
    masks = np.ones((3, 25), dtype=bool)
    assert np.all(patterning.iwd_from_masks(masks) == patterning.iwd("Q" * 25, ["Q"])[0])


def test_charged_iwd_needs_a_sequence_as_long_as_its_window():
    with pytest.raises(SparrowException, match="larger than sequence"):
        patterning.iwd_charged_weighted("EEKKEE", "-")


def test_bivariate_iwd_is_high_for_blocks_and_near_zero_when_mixed():
    # what its description says: blocks of opposite charge, and how close they lie
    side_by_side, apart, mixed = patterning.bivariate_iwd_charged_weighted(
        ["E" * 12 + "K" * 12 + "G" * 16, "E" * 12 + "G" * 16 + "K" * 12, "EK" * 20]
    )
    assert side_by_side > apart > mixed
    assert mixed == pytest.approx(0.0, abs=1e-12)


def test_bivariate_iwd_is_divided_by_the_number_of_negative_residues():
    # swapping the charges swaps the denominator, and leaves the sum over pairs alone
    few_negative, many_negative = patterning.bivariate_iwd_charged_weighted(["E" * 4 + "K" * 12, "K" * 4 + "E" * 12])
    assert few_negative * 4 == pytest.approx(many_negative * 12)


def test_charged_iwd_rejects_an_unknown_charge():
    with pytest.raises(PatterningException):
        patterning.iwd_charged_weighted("EEEEKKKKEEEE", "?")


# =====================================================================
# SCD and SHD
# =====================================================================


def test_scd_and_shd_match_cython_golden(golden):
    for index in range(len(golden["sequence"])):
        case = _case(golden, index)
        sequence = case["sequence"]
        assert patterning.scd(sequence)[0] == pytest.approx(float(golden["scd"][index]), rel=1e-11, abs=1e-11), (
            f"case {index}"
        )
        custom = patterning.scd(sequence, case["scd_group1"], case["scd_group2"])[0]
        assert custom == pytest.approx(float(golden["scd_custom"][index]), rel=1e-11, abs=1e-11), f"case {index}"
        assert patterning.shd(sequence)[0] == pytest.approx(float(golden["shd"][index]), rel=1e-11, abs=1e-11), (
            f"case {index}"
        )


def test_scd_blocky_versus_mixed():
    """SCD is more negative for well-mixed charge, more positive for blocky."""
    blocky, mixed = patterning.scd(["E" * 20 + "K" * 20, "EK" * 20])
    assert blocky < mixed


def test_scd_and_shd_of_short_sequences_are_zero():
    assert patterning.scd(["", "E"]).tolist() == [0.0, 0.0]
    assert patterning.shd(["", "A"]).tolist() == [0.0, 0.0]


@pytest.mark.parametrize("batch", ["ACDEF", encoding.encode_batch("ACDEF")], ids=["string", "encoded"])
def test_shd_names_every_residue_missing_from_its_scale(batch):
    with pytest.raises(SparrowException, match=r"\['C', 'D', 'E', 'F'\]"):
        patterning.shd(batch, {"A": 0.5})


def test_shd_takes_any_alphabet_its_scale_covers():
    assert patterning.shd("0101", {"0": 0.0, "1": 1.0})[0] > 0


def test_iwd_zscore_matches_exhaustive_permutations():
    from itertools import combinations

    for length in range(3, 9):
        for marked in range(2, length):
            positions = list(combinations(range(length), marked))
            sequences = ["".join("K" if i in sites else "A" for i in range(length)) for sites in positions]
            raw = np.array([(2 / marked) * sum(1 / (j - i) for i, j in combinations(sites, 2)) for sites in positions])
            expected = (raw - raw.mean()) / raw.std()
            np.testing.assert_allclose(patterning.iwd_zscore(sequences, "KR"), expected, atol=1e-12)


def test_iwd_zscore_point_masses_and_mixed_lengths():
    from sparrow.properties import iwd_zscore

    scores = iwd_zscore(["", "K", "AK", "KK", "KKRR", "AAAA", "KKAAA"], "KR")
    np.testing.assert_array_equal(scores[:-1], 0.0)
    assert scores[-1] > 0
    assert scores[-1] == iwd_zscore("KKAAA", "KR")[0]
