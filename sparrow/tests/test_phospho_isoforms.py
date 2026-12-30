"""Tests for phosphoisoform generation."""

import itertools

import pytest

import sparrow
from sparrow import Protein
from sparrow.sequence_analysis import phospho_isoforms
from sparrow.sparrow_exceptions import SparrowException

SEQ = "MSRSTPYK"  # contains S, T, Y phosphosites


def test_phosphoisoforms_all_mode_returns_list():
    p = Protein(SEQ)
    isoforms = phospho_isoforms.phosphoisoforms(p, mode="all")
    assert isinstance(isoforms, list)
    assert SEQ in isoforms  # the unmodified sequence is one isoform


def test_phosphomimetic_is_glutamate():
    p = Protein(SEQ)
    isoforms = phospho_isoforms.phosphoisoforms(p, mode="all")
    # every isoform differs from wild-type only by S/T/Y -> E substitutions
    for iso in isoforms:
        assert len(iso) == len(SEQ)
        for wt, mod in zip(SEQ, iso):
            if wt != mod:
                assert wt in "STY" and mod == "E"


def test_protein_wrapper_all_mode():
    # regression: Protein.generate_phosphoisoforms previously passed a string
    # instead of the Protein object and raised AttributeError.
    p = Protein(SEQ)
    isoforms = p.generate_phosphoisoforms(mode="all")
    assert isinstance(isoforms, list)
    assert len(isoforms) > 1


def test_protein_wrapper_custom_mode():
    p = Protein(SEQ)
    # phosphosite at index 1 (the S) -> isoforms include the E substitution there
    isoforms = p.generate_phosphoisoforms(mode="custom", phosphosites=[1])
    assert any(iso[1] == "E" for iso in isoforms)


def test_custom_mode_requires_phosphosites():
    p = Protein(SEQ)
    with pytest.raises(Exception):
        p.generate_phosphoisoforms(mode="custom", phosphosites=None)


def test_invalid_mode_raises():
    p = Protein(SEQ)
    with pytest.raises(Exception):
        p.generate_phosphoisoforms(mode="not-a-mode")


def test_isoforms_are_in_binary_counting_order():
    # each site off (its own residue) or on (E), the last site changing fastest
    states = ["".join(state) for state in itertools.product("SE", "TE", "YE")]
    at_most_two_on = [state for state in states if state.count("E") <= 2]
    assert phospho_isoforms.phosphoisoforms(Protein("STY")) == states
    assert phospho_isoforms.phosphoisoforms(Protein("STY"), phospho_rate=0.7) == at_most_two_on


def test_many_sites_with_a_low_rate_make_only_the_isoforms_allowed():
    """There are 2**60 combinations of 60 sites, far too many to go through, but few have at most two on."""
    n_sites = 60
    isoforms = phospho_isoforms.phosphoisoforms(Protein("S" * n_sites), phospho_rate=2 / n_sites)
    assert len(isoforms) == 1 + n_sites + n_sites * (n_sites - 1) // 2
    assert max(isoform.count("E") for isoform in isoforms) == 2


def test_a_rate_that_is_not_exact_in_binary_allows_the_whole_number_of_sites():
    # 49 * (1 / 49) is 0.9999999999999999, which means one site, not none
    n_sites = 49
    isoforms = phospho_isoforms.phosphoisoforms(Protein("S" * n_sites), phospho_rate=1 / n_sites)
    assert len(isoforms) == 1 + n_sites


# far more isoforms than would fit in any memory, so a guard that did not work must
# not be allowed to start making them
@pytest.fixture
def make_nothing(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("started making the isoforms")

    monkeypatch.setattr(phospho_isoforms, "_build_phosphoSeqome", fail)


@pytest.mark.parametrize("n_sites", [36, 20_000])
def test_too_many_isoforms_are_refused_before_any_are_made(make_nothing, n_sites):
    with pytest.raises(SparrowException, match=f"over the limit of 2 GB.* {n_sites} in one sequence"):
        Protein("S" * n_sites).generate_phosphoisoforms(phospho_rate=1 if n_sites == 36 else 5 / n_sites)


def test_the_length_of_the_sequence_counts_as_well_as_the_sites(make_nothing):
    # 2**18 isoforms are about 0.1 GB for a short sequence and 2.7 GB for a long one
    sites = list(range(18))
    with pytest.raises(SparrowException, match="over the limit"):
        Protein("G" * 10_000).generate_phosphoisoforms(mode="custom", phosphosites=sites)
    phospho_isoforms.check_isoforms_fit_in_memory([Protein("G" * 100)], mode="custom", phosphosites=sites)


def test_the_memory_limit_can_be_changed():
    protein = Protein("S" * 10)
    with pytest.raises(SparrowException, match="over the limit of 1e-05 GB"):
        protein.generate_phosphoisoforms(max_memory_GB=1e-5)
    assert len(protein.generate_phosphoisoforms(max_memory_GB=1)) == 2**10


def test_a_batch_is_limited_by_all_its_isoforms_together(make_nothing):
    # each needs about 0.3 GB, which is allowed, but ten of them need 2.7 GB
    sequence = "S" * 20
    phospho_isoforms.check_isoforms_fit_in_memory([Protein(sequence)])
    with pytest.raises(SparrowException, match="over the limit of 2 GB"):
        sparrow.batch([sequence] * 10, "generate_phosphoisoforms")


@pytest.mark.parametrize(
    ("options", "problem"),
    [
        ({"phospho_rate": 2}, "phospho_rate must be between 0 and 1"),
        ({"phospho_rate": float("nan")}, "phospho_rate must be between 0 and 1"),
        ({"phospho_rate": "0.5"}, "phospho_rate must be between 0 and 1"),
        ({"max_memory_GB": 0}, "max_memory_GB must be a number above 0"),
        ({"max_memory_GB": "2"}, "max_memory_GB must be a number above 0"),
        # this used to turn the limit off
        ({"max_memory_GB": float("nan")}, "max_memory_GB must be a number above 0"),
    ],
)
def test_options_are_checked_before_any_site_is_predicted(monkeypatch, options, problem):
    def fail(protein):
        raise AssertionError("ran the networks")

    monkeypatch.setattr(phospho_isoforms, "_predict_all_phosphosites", fail)
    with pytest.raises(SparrowException, match=problem):
        Protein(SEQ).generate_phosphoisoforms(mode="predict", **options)
