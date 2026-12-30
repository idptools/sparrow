"""sparrow.batch: many sequences in, Protein objects out, with the named values computed."""

import dataclasses
import inspect
from pathlib import Path

import numpy as np
import pytest

import sparrow
import sparrow.batching
from sparrow import Protein
from sparrow.batching import _available_names
from sparrow.data.amino_acids import AA_hydro_KD
from sparrow.nardini.table import FeatureVector
from sparrow.predictors import BATCH_METHODS
from sparrow.predictors.base import BaseNetworkPredictor
from sparrow.properties import PROPERTY_NAMES
from sparrow.sparrow_exceptions import SparrowException
from sparrow.tests.parrot2_markers import prediction_param, runnable_here

# lengths either side of MIN_LENGTH_ALBATROSS_RE_RG (35), so both the scaled and
# the unscaled ALBATROSS networks are used, with charged, Q-rich and S-rich stretches
SEQUENCES = {
    "short": "MEEEKKKKSSSTTTDDDQQQQ",
    "medium": "MEEEKKKKSSSTTTDDDQQQQQQQQNNNNYYGRGRGSSSSSSSSAEDKRQQQQNQQQQY",
    "long": "MKYLAAYLLLNAAGNTPDATKIKAILESVGIEIEDEKVSSVLSALEGKSVDELITEGNEKLAAVPAAGPASAGGAAAASGDAAAEEEKEEEAAEESDDDMGFGLFD",
}

# A prediction made in a batch differs from one made alone by the precision of
# the networks' 32-bit arithmetic: about 1e-7 relative for a single value, and,
# for per-residue values rounded to a few decimal places (metapredict's to 4,
# the signal, domain and phosphorylation probabilities to 5), up to one rounded
# place, relative to the largest value
PREDICTION_RELATIVE_TOLERANCE = 1e-6
PREDICTION_ABSOLUTE_TOLERANCE = 2e-4
PREDICTION_NAMES = [f"predictor.{method}" for method in BATCH_METHODS]

# few scrambles, so the NARDINI tests are quick; a seed, so they are reproducible
NARDINI_ARGUMENTS = {"seed": 1}

# arguments for each name whose method needs some
ARGUMENTS = {
    "compute_SCD_x": {"group1": ["E", "D"], "group2": ["R", "K"]},
    "compute_SHD_custom": {"hydro_dict": AA_hydro_KD},
    "compute_iwd": {"target_residues": "Q"},
    "compute_iwd_charged_weighted": {"charge": "-"},
    "compute_kappa_x": {"group1": ["E", "D"], "group2": ["R", "K"]},
    "compute_patch_fraction": {"residue_selector": "Q"},
    "compute_residue_fractions": {"residue_selector": ["Q", "N"]},
    "linear_composition_profile": {"composition_list": ["Q"]},
    "linear_property_profile": {"mode": "hydropathy-kyte-1982"},
    "linear_sequence_profile": {"mode": "FCR"},
    "low_complexity_domains": {"residue_selector": "Q", "minimum_length": 5},
    "low_complexity_mask": {"residue_selector": "Q", "minimum_length": 5},
    "nardini.vector": NARDINI_ARGUMENTS,
    "nardini.patterning": NARDINI_ARGUMENTS,
    "nardini.gin_cluster": NARDINI_ARGUMENTS,
    "nardini.gin_report": NARDINI_ARGUMENTS,
}


def read_back(protein, name, arguments):
    """The value a name refers to, read from a protein as a user would."""
    accessor, _, attribute = name.rpartition(".")
    owner = getattr(protein, accessor) if accessor else protein
    value = getattr(owner, attribute)
    if sparrow.batching._request(name, arguments).is_property:
        return value
    return value(**arguments)


def assert_close_prediction(first, second, name):
    """Assert two predictions are equal to the precision a batch keeps (see above)."""
    batched, alone = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    assert batched.shape == alone.shape, name
    if batched.ndim == 0:
        assert np.isclose(batched, alone, rtol=PREDICTION_RELATIVE_TOLERANCE, atol=0), name
        return
    scale = max(1.0, float(np.max(np.abs(alone)))) if alone.size else 1.0
    assert np.allclose(
        batched, alone, rtol=PREDICTION_RELATIVE_TOLERANCE, atol=PREDICTION_ABSOLUTE_TOLERANCE * scale
    ), name


def assert_same(first, second, name):
    """Assert two values are equal: a deep-learning prediction, or anything built
    from one, to the precision a batch keeps; everything else exactly."""
    from_prediction = name in PREDICTION_NAMES or name.startswith("polymeric.predicted")
    if from_prediction and not isinstance(first, (dict, FeatureVector)):
        assert_close_prediction(first, second, name)
    elif isinstance(first, FeatureVector):
        assert np.array_equal(first.values, second.values), name
    elif dataclasses.is_dataclass(first):
        assert_same(dataclasses.asdict(first), dataclasses.asdict(second), name)
    elif isinstance(first, dict):
        assert first.keys() == second.keys(), name
        for key in first:
            assert_same(first[key], second[key], name)
    elif isinstance(first, (tuple, list)) and not isinstance(first, str):
        assert len(first) == len(second), name
        for one, other in zip(first, second):
            assert_same(one, other, name)
    elif isinstance(first, np.ndarray):
        assert np.array_equal(first, second), name
    else:
        assert first == second, name


def fail(*args, **kwargs):
    """Stands in for anything a test says must not be called."""
    raise AssertionError("called where it should not have been")


# .................................................................
# what goes in, and what comes out
#
def test_sparrow_batch_is_the_batch_function():
    assert sparrow.batch is sparrow.batching.batch


def test_a_list_gives_a_list_in_the_same_order():
    proteins = sparrow.batch(list(SEQUENCES.values()), ["FCR"])
    assert isinstance(proteins, list)
    assert [protein.sequence for protein in proteins] == list(SEQUENCES.values())


def test_a_dict_gives_a_dict_with_the_same_keys_in_the_same_order():
    proteins = sparrow.batch(SEQUENCES, ["FCR"])
    assert list(proteins) == list(SEQUENCES)
    assert all(proteins[key].sequence == sequence for key, sequence in SEQUENCES.items())


def test_a_protein_given_is_filled_in_and_returned():
    protein = Protein(SEQUENCES["medium"])
    proteins = sparrow.batch([protein, SEQUENCES["long"]], ["FCR"])
    assert proteins[0] is protein
    assert isinstance(proteins[1], Protein)


@pytest.mark.parametrize("as_path", [str, Path])
def test_a_fasta_file_gives_a_dict_keyed_by_header(tmp_path, as_path):
    fasta = tmp_path / "sequences.fasta"
    fasta.write_text("".join(f">{key}\n{sequence}\n" for key, sequence in SEQUENCES.items()))
    proteins = sparrow.batch(as_path(fasta), ["FCR"])
    assert list(proteins) == list(SEQUENCES)
    assert proteins["long"].FCR == Protein(SEQUENCES["long"]).FCR


def test_one_sequence_is_refused_with_a_pointer_to_protein():
    with pytest.raises(SparrowException, match=r"is not a file.*Protein\(sequence\)"):
        sparrow.batch(SEQUENCES["medium"], ["FCR"])


@pytest.mark.parametrize("empty", [[], {}])
def test_no_sequences_is_refused(empty):
    with pytest.raises(SparrowException, match="No sequences"):
        sparrow.batch(empty, ["FCR"])


def test_an_item_that_is_not_a_sequence_is_refused_by_its_key():
    with pytest.raises(SparrowException, match="Item 'bad' is a int"):
        sparrow.batch({"good": SEQUENCES["medium"], "bad": 7}, ["FCR"])


@pytest.mark.parametrize(
    "name", ["predictor.dssp_helicity", "predictor.disorder", "predictor.pLDDT", "nardini.gin_cluster"]
)
@pytest.mark.parametrize("sequence", ["MEEXKKK", ""])
def test_a_sequence_that_cannot_be_predicted_or_scored_is_refused_by_its_key(name, sequence):
    # the first already has its prediction, so the network is given only the others
    done = Protein(SEQUENCES["medium"])
    sparrow.batch([done], [name])

    with pytest.raises(SparrowException, match="'bad'"):
        sparrow.batch({"done": done, "good": SEQUENCES["short"], "bad": sequence}, [name])
    with pytest.raises(SparrowException, match=r"(sequence|for) 2\b"):
        sparrow.batch([done, SEQUENCES["short"], sequence], [name])


@pytest.mark.parametrize(
    "name", ["FCR", "charge_at_pH", {"linear_sequence_profile": {"mode": "FCR"}}, "nardini.composition"]
)
def test_a_sequence_a_value_cannot_be_computed_for_is_refused_by_its_key(name):
    with pytest.raises(SparrowException, match="for sequence 'bad': "):
        sparrow.batch({"good": SEQUENCES["short"], "bad": "MEEXKKKSSS"}, [name])
    with pytest.raises(SparrowException, match="for sequence 1: "):
        sparrow.batch([SEQUENCES["short"], "MEEXKKKSSS"], [name])


def test_an_error_that_is_not_sparrows_own_names_the_sequence_and_keeps_its_type():
    # PLAAC raises a ValueError for a sequence that is only stop codons
    with pytest.raises(ValueError, match="for sequence 'bad': Empty sequence"):
        sparrow.batch({"good": SEQUENCES["short"], "bad": "*"}, ["plaac_prion_like_domains"])


def test_an_error_that_cannot_be_made_from_a_message_still_names_the_sequence(monkeypatch):
    def fail(self):
        raise UnicodeDecodeError("ascii", b"", 0, 1, "a reason")

    monkeypatch.setattr(Protein, "FCR", property(fail))
    monkeypatch.setattr(sparrow.batching, "PROPERTY_NAMES", ())
    with pytest.raises(SparrowException, match="for sequence 'only': .*a reason"):
        sparrow.batch({"only": SEQUENCES["short"]}, ["FCR"])


@pytest.mark.parametrize("name", [prediction_param(name) for name in PREDICTION_NAMES])
@pytest.mark.parametrize("sequence", ["MEEXKKKSSS", ""])
def test_a_sequence_that_cannot_be_predicted_raises_the_same_alone_as_in_a_batch(name, sequence):
    with pytest.raises(SparrowException) as alone:
        read_back(Protein(sequence), name, {})
    with pytest.raises(SparrowException) as batched:
        sparrow.batch([sequence], [name])
    assert type(alone.value) is type(batched.value)


# .................................................................
# what is asked for
#
@pytest.mark.parametrize(
    "names", ["FCR", ["FCR"], ("FCR", "FCR"), {"FCR": {}}, {"FCR": None}, [{"FCR": None}], ["kappa", {"FCR": {}}]]
)
def test_a_name_a_list_and_a_dict_are_all_accepted(names):
    proteins = sparrow.batch(SEQUENCES, names)
    assert proteins["medium"].FCR == Protein(SEQUENCES["medium"]).FCR


@pytest.mark.parametrize(
    ("name", "suggestion"),
    [("FRC", "'FCR'"), ("predictor.disorde", "'predictor.disorder'"), ("nardini.vectors", "'nardini.vector'")],
)
def test_an_unknown_name_is_refused_with_a_suggestion(name, suggestion):
    with pytest.raises(SparrowException, match=f"is not something a Protein computes. Did you mean {suggestion}"):
        sparrow.batch(SEQUENCES, [name])


@pytest.mark.parametrize(
    "name",
    [
        "sequence",
        "show_sequence",
        "plugin",
        "predictor",
        "_store",
        "predictor._network",
        "polymeric.EMPIRICAL_MODES",
        "nardini.vector.values",
        "elsewhere.FCR",
        # an old name, which works on a Polymeric with a warning, is not offered here
        "polymeric.get_mean_afrc_radius_of_gyration",
    ],
)
def test_something_that_is_not_a_value_is_refused(name):
    with pytest.raises(SparrowException, match="is not something a Protein computes"):
        sparrow.batch(SEQUENCES, [name])


def test_a_property_given_arguments_is_refused():
    with pytest.raises(SparrowException, match="FCR is a property, so it takes no arguments"):
        sparrow.batch(SEQUENCES, {"FCR": {"pH": 7.0}})


def test_recompute_is_refused():
    with pytest.raises(SparrowException, match="cannot take 'recompute'"):
        sparrow.batch(SEQUENCES, {"predictor.disorder": {"recompute": True}})


def test_an_argument_the_method_does_not_take_is_refused():
    with pytest.raises(SparrowException, match="charge_at_pH cannot be called with"):
        sparrow.batch(SEQUENCES, {"charge_at_pH": {"ph": 6.0}})


def test_a_missing_argument_is_refused_with_how_to_give_it():
    with pytest.raises(SparrowException, match=r"missing a required argument.*in a dict"):
        sparrow.batch(SEQUENCES, ["compute_iwd"])


@pytest.mark.parametrize(
    ("name", "arguments", "problem"),
    [
        ("low_complexity_domains", {}, "missing a required argument: 'residue_selector'"),
        ("low_complexity_mask", {"mode": "holt-permissive"}, "missing a required argument: 'residue_selector'"),
        (
            "low_complexity_domains",
            {"residue_selector": "Q", "min_length": 5},
            "unexpected keyword argument 'min_length'",
        ),
        ("plaac_prion_like_domains", {"corelength": 30}, "unexpected keyword argument 'corelength'"),
        ("compute_iwd_charged_weighted", {}, "missing a required argument: 'charge'"),
    ],
)
def test_arguments_a_method_passes_on_are_checked_before_anything_is_computed(monkeypatch, name, arguments, problem):
    monkeypatch.setattr("sparrow.properties.compute", fail)
    with pytest.raises(SparrowException, match=f"{name} cannot be called with .*{problem}"):
        sparrow.batch(SEQUENCES, ["FCR", {name: arguments}])


def test_every_method_that_passes_arguments_on_is_checked():
    # a method with **kwargs has to be listed with the function they go to
    methods = []
    for name in _available_names():
        accessor, _, attribute = name.rpartition(".")
        member = inspect.getattr_static(sparrow.batching._owner_class(accessor or None), attribute)
        if inspect.isfunction(member) and inspect.getfullargspec(member).varkw is not None:
            methods.append(name)
    assert sorted(methods) == sorted(sparrow.batching._KWARGS_FUNCTIONS)


@pytest.mark.parametrize("names", [{"charge_at_pH": 6.0}, [{"charge_at_pH": 6.0}]])
def test_arguments_that_are_not_a_dict_or_none_are_refused(names):
    with pytest.raises(SparrowException, match="must be a dict, such as .*, or None"):
        sparrow.batch(SEQUENCES, names)


def test_an_entry_that_is_neither_a_name_nor_a_dict_is_refused():
    with pytest.raises(SparrowException, match="Each entry of names must be a name"):
        sparrow.batch(SEQUENCES, ["FCR", 7])


def test_a_mixed_list_and_a_dict_ask_for_the_same_values():
    mixed = ["FCR", "kappa", {"charge_at_pH": {"pH": 6.0}}]
    as_dict = {"FCR": None, "kappa": None, "charge_at_pH": {"pH": 6.0}}
    assert sparrow.batching._requests(mixed) == sparrow.batching._requests(as_dict)


def test_the_same_value_written_several_ways_is_asked_for_once():
    # pH 7.4 is charge_at_pH's default, so all three of those are one value
    names = ["FCR", {"FCR": None}, "charge_at_pH", {"charge_at_pH": {}}, {"charge_at_pH": {"pH": 7.4}}]
    assert [request.name for request in sparrow.batching._requests(names)] == ["FCR", "charge_at_pH"]


def test_a_name_can_be_asked_for_with_several_sets_of_arguments(monkeypatch):
    import sparrow.protein

    names = [{"charge_at_pH": {"pH": 6.0}}, {"charge_at_pH": {"pH": 7.0}}]
    proteins = sparrow.batch(SEQUENCES, names)
    expected = [Protein(SEQUENCES["medium"]).charge_at_pH(pH=pH) for pH in (6.0, 7.0)]

    def fail(*args, **kwargs):
        raise AssertionError("computed again")

    monkeypatch.setattr(sparrow.protein.charge, "charge_at_pH", fail)
    assert [proteins["medium"].charge_at_pH(pH=pH) for pH in (6.0, 7.0)] == expected


@pytest.mark.parametrize("names", [[], {}, [{}]])
def test_no_names_is_refused(names):
    with pytest.raises(SparrowException, match="No names"):
        sparrow.batch(SEQUENCES, names)


def test_every_name_is_checked_before_anything_is_computed(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("computed before every name was checked")

    monkeypatch.setattr("sparrow.properties.compute", fail)
    with pytest.raises(SparrowException, match="is not something a Protein computes"):
        sparrow.batch(SEQUENCES, ["FCR", "not_a_value"])


@pytest.mark.parametrize(
    ("name", "arguments", "problem"),
    [
        ("predictor.dssp_helicity", {"mode": "clas"}, "mode passed value"),
        ("predictor.dssp_coil", {"threshold": 2}, "Threshold must be between 0 and 1"),
        ("predictor.dssp_extended", {"minimum_extended_length": 0}, "Minlen must be 1 or greater"),
        ("predictor.serine_phosphorylation", {"raw_values": True, "return_sites_only": True}, "cannot have both"),
        ("nardini.gin_cluster", {"background": None}, "a background is required"),
        ("nardini.vector", {"num_scrambles": 10}, "num_scrambles"),
        ("nardini.patterning", {"blob_size": 0}, "blob_size"),
        ("nardini.gin_report", {"n_alternatives": -3}, "n_alternatives"),
        ("generate_phosphoisoforms", {"mode": "predict", "phospho_rate": 2}, "phospho_rate"),
        ("generate_phosphoisoforms", {"mode": "predict", "max_memory_GB": 0}, "max_memory_GB"),
        # checked by its own method, which runs before any network does
        ("linear_sequence_profile", {"mode": "FRC"}, "for sequence 'short': "),
    ],
)
def test_the_values_of_arguments_are_checked_before_the_networks_run(monkeypatch, name, arguments, problem):
    monkeypatch.setattr(BaseNetworkPredictor, "predict_many", fail)
    monkeypatch.setattr("sparrow.nardini.batch.score_in_parallel", fail)
    with pytest.raises(SparrowException, match=problem):
        sparrow.batch(SEQUENCES, ["predictor.asphericity", "nardini.vector", {name: arguments}])


@pytest.mark.parametrize(
    "name",
    [
        "predictor.serine_phosphorylation",
        {"predictor.tyrosine_phosphorylation": {"return_sites_only": True}},
        {"generate_phosphoisoforms": {"mode": "predict"}},
    ],
)
def test_phosphosites_are_refused_for_a_sequence_too_short_to_have_them(monkeypatch, name):
    monkeypatch.setattr(BaseNetworkPredictor, "predict_many", fail)
    with pytest.raises(SparrowException, match="for sequence 'tiny': .*length is less than"):
        sparrow.batch({**SEQUENCES, "tiny": "MSTY"}, [name])


def test_the_raw_phosphorylation_values_need_no_minimum_length():
    protein = sparrow.batch(["MSTY"], {"predictor.serine_phosphorylation": {"raw_values": True}})[0]
    assert len(protein.predictor.serine_phosphorylation(raw_values=True)) == 4


@pytest.mark.parametrize("batch_size", [0, -1])
def test_a_batch_size_below_one_is_refused(batch_size):
    with pytest.raises(SparrowException, match="batch_size must be at least 1"):
        sparrow.batch(SEQUENCES, ["predictor.asphericity"], batch_size=batch_size)


@pytest.mark.parametrize("batch_size", [1, 16, 100])
def test_any_batch_size_from_one_up_works_for_the_networks_and_metapredict(batch_size):
    names = ["predictor.asphericity", "predictor.disorder", "predictor.pLDDT"]
    proteins = sparrow.batch(SEQUENCES, names, batch_size=batch_size)
    for key, sequence in SEQUENCES.items():
        for name in names:
            assert_close_prediction(read_back(proteins[key], name, {}), read_back(Protein(sequence), name, {}), name)


@pytest.mark.parametrize(("batch_size", "given"), [(1, 32), (32, 32), (33, 64), (100, 128), (1024, 1024)])
def test_metapredict_is_given_the_next_batch_size_up_that_it_takes(batch_size, given):
    from sparrow.predictors import _metapredict_options

    assert _metapredict_options(batch_size, None, False, "auto")["batch_size"] == given


# .................................................................
# the values
#
def test_the_scalar_properties_are_each_proteins_own_to_the_last_bit():
    proteins = sparrow.batch(SEQUENCES, PROPERTY_NAMES)
    for key, sequence in SEQUENCES.items():
        alone = Protein(sequence)
        for name in PROPERTY_NAMES:
            assert getattr(proteins[key], name) == getattr(alone, name), name


def test_the_scalar_properties_are_computed_once_for_the_whole_batch(monkeypatch):
    import sparrow.properties.composition as composition

    calls = []
    real_fraction_charged = composition.fraction_charged

    def counting_fraction_charged(counts):
        calls.append(counts)
        return real_fraction_charged(counts)

    monkeypatch.setattr(composition, "fraction_charged", counting_fraction_charged)
    proteins = sparrow.batch(SEQUENCES, ["FCR"])
    assert [protein.FCR for protein in proteins.values()]
    assert len(calls) == 1


@pytest.mark.parametrize("name", [prediction_param(name) for name in PREDICTION_NAMES])
def test_each_prediction_is_each_proteins_own(name):
    proteins = sparrow.batch(SEQUENCES, [name])
    for key, sequence in SEQUENCES.items():
        batched = read_back(proteins[key], name, {})
        alone = read_back(Protein(sequence), name, {})
        assert type(batched) is type(alone), name
        assert_same(batched, alone, name)


@pytest.mark.parametrize("arguments", [{"use_scaled": False}, {"use_scaled": False, "safe": False}])
def test_each_sequence_uses_the_network_its_method_would(arguments):
    # a short sequence uses the scaled network unless safe is False, as the method does
    proteins = sparrow.batch(SEQUENCES, {"predictor.radius_of_gyration": arguments})
    for key, sequence in SEQUENCES.items():
        batched = proteins[key].predictor.radius_of_gyration(**arguments)
        alone = Protein(sequence).predictor.radius_of_gyration(**arguments)
        assert np.isclose(batched, alone, rtol=PREDICTION_RELATIVE_TOLERANCE, atol=0), key


def test_reading_a_batch_prediction_runs_nothing(monkeypatch):
    from metapredict import meta

    names = runnable_here(PREDICTION_NAMES)
    proteins = sparrow.batch(SEQUENCES, names)

    # no network is loaded, and metapredict is not called, to read what was made in the batch
    monkeypatch.setattr("sparrow.predictors.base.load_parrot_network", fail)
    for function_name in ("predict_disorder", "predict_disorder_domains", "predict_pLDDT"):
        monkeypatch.setattr(meta, function_name, fail)
    for protein in proteins.values():
        for name in names:
            read_back(protein, name, {})


def test_each_network_runs_once_for_the_whole_batch(monkeypatch):
    calls = []
    real_predict_many = BaseNetworkPredictor.predict_many

    def counting_predict_many(self, sequences, **options):
        calls.append((type(self).__name__, len(sequences)))
        return real_predict_many(self, sequences, **options)

    monkeypatch.setattr(BaseNetworkPredictor, "predict_many", counting_predict_many)
    # and no protein predicts for itself
    monkeypatch.setattr(BaseNetworkPredictor, "predict", fail)

    names = [
        "predictor.dssp_helicity",
        "predictor.dssp_coil",
        {"predictor.dssp_extended": {"mode": "probability"}},
        "predictor.serine_phosphorylation",
        {"predictor.serine_phosphorylation": {"raw_values": True}},
        "predictor.radius_of_gyration",
    ]
    proteins = sparrow.batch(SEQUENCES, names)
    # DSSP once and serine phosphorylation once, whatever was asked of them, and the
    # scaled Rg network once, for all three sequences
    assert sorted(calls) == [
        ("DSSPPredictor", 3),
        ("ScaledRgPredictor", 3),
        ("SerPhosphorylationPredictor", 3),
    ]
    for protein in proteins.values():
        protein.predictor.dssp_extended(threshold=0.3)
        protein.predictor.serine_phosphorylation(return_sites_only=True)


def test_metapredict_runs_once_for_each_set_of_options(monkeypatch):
    from metapredict import meta

    calls = []
    real_predict_disorder = meta.predict_disorder

    def counting_predict_disorder(sequences, **options):
        calls.append(len(sequences))
        return real_predict_disorder(sequences, **options)

    monkeypatch.setattr(meta, "predict_disorder", counting_predict_disorder)
    monkeypatch.setattr(meta, "predict_disorder_domains", fail)
    names = [
        "predictor.disorder",
        "predictor.disorder_domains",
        "predictor.binary_disorder",
        {"predictor.binary_disorder": {"disorder_threshold": 0.3}},
    ]
    sparrow.batch(SEQUENCES, names)
    # disorder and disorder_domains read metapredict's defaults; binary_disorder
    # reads its own arguments, which here are two sets
    assert calls == [3, 3, 3]


def test_a_prediction_already_made_is_kept():
    protein = Protein(SEQUENCES["long"])
    alone = protein.predictor.radius_of_gyration()
    sparrow.batch([protein], ["predictor.radius_of_gyration"])
    assert protein.predictor.radius_of_gyration() is alone


def test_the_polymeric_predictions_read_the_batch_predictions(monkeypatch):
    # no protein predicts for itself during the batch
    monkeypatch.setattr(BaseNetworkPredictor, "predict", fail)
    names = ["polymeric.predicted_rg", "polymeric.predicted_nu", "polymeric.predicted_nu_dep_end_to_end_distribution"]
    proteins = sparrow.batch(SEQUENCES, names)
    monkeypatch.undo()

    for key, sequence in SEQUENCES.items():
        assert np.isclose(
            proteins[key].polymeric.predicted_rg,
            Protein(sequence).polymeric.predicted_rg,
            rtol=PREDICTION_RELATIVE_TOLERANCE,
            atol=0,
        )


def test_phosphoisoforms_from_predicted_sites_read_the_batch_predictions(monkeypatch):
    # a low rate, since every combination of the sites would be a great many
    arguments = {"mode": "predict", "phospho_rate": 0.2}
    with monkeypatch.context() as patched:
        patched.setattr(BaseNetworkPredictor, "predict", fail)
        proteins = sparrow.batch(SEQUENCES, {"generate_phosphoisoforms": arguments})

    isoforms = {key: protein.generate_phosphoisoforms(**arguments) for key, protein in proteins.items()}
    assert isoforms == {
        key: Protein(sequence).generate_phosphoisoforms(**arguments) for key, sequence in SEQUENCES.items()
    }
    assert len(isoforms["short"]) > 1


def test_the_nardini_vectors_are_each_proteins_own_to_the_last_bit():
    proteins = sparrow.batch(SEQUENCES, {"nardini.vector": NARDINI_ARGUMENTS}, n_processes=1)
    for key, sequence in SEQUENCES.items():
        alone = Protein(sequence).nardini.vector(**NARDINI_ARGUMENTS)
        assert np.array_equal(proteins[key].nardini.vector(**NARDINI_ARGUMENTS).values, alone.values)


def test_the_nardini_methods_read_the_batch_scrambles(monkeypatch):
    import sparrow.nardini.batch
    import sparrow.nardini.vectors

    scored = []
    real_score_in_parallel = sparrow.nardini.batch.score_in_parallel

    def counting_score_in_parallel(pairs, *args, **options):
        scored.extend(pairs)
        return real_score_in_parallel(pairs, *args, **options)

    monkeypatch.setattr(sparrow.nardini.batch, "score_in_parallel", counting_score_in_parallel)
    # patterning first, since it is the one that another method's result also answers
    names = {name: NARDINI_ARGUMENTS for name in ["nardini.patterning", "nardini.vector", "nardini.gin_cluster"]}
    proteins = sparrow.batch(SEQUENCES, names, n_processes=1)

    # GIN uses the default vector, and patterning is half of it, so each sequence is
    # scored once for all three, and not at all when it already has the result
    assert len(scored) == len(SEQUENCES)
    sparrow.batch(proteins, names, n_processes=1)
    assert len(scored) == len(SEQUENCES)

    def fail(*args, **kwargs):
        raise AssertionError("a protein scrambled its own sequence")

    monkeypatch.setattr(sparrow.nardini.vectors, "nardini_vectors", fail)
    for protein in proteins.values():
        protein.nardini.vector(**NARDINI_ARGUMENTS)
        protein.nardini.gin_cluster(**NARDINI_ARGUMENTS)
        protein.nardini.patterning(**NARDINI_ARGUMENTS)


def test_a_value_is_free_to_read_with_the_arguments_given_and_computed_with_others(monkeypatch):
    import sparrow.protein

    proteins = sparrow.batch(SEQUENCES, {"charge_at_pH": {"pH": 6.0}})
    expected = Protein(SEQUENCES["medium"]).charge_at_pH(pH=6.0)

    def fail(*args, **kwargs):
        raise AssertionError("computed again")

    monkeypatch.setattr(sparrow.protein.charge, "charge_at_pH", fail)
    assert proteins["medium"].charge_at_pH(pH=6.0) == expected
    with pytest.raises(AssertionError, match="computed again"):
        proteins["medium"].charge_at_pH(pH=7.0)


@pytest.mark.parametrize("name", [prediction_param(name) for name in _available_names()])
def test_every_name_batch_accepts_gives_what_a_protein_computes(monkeypatch, name):
    arguments = ARGUMENTS.get(name, {})
    with monkeypatch.context() as patched:
        # whatever is asked for, no protein runs a network for itself during the batch
        patched.setattr(BaseNetworkPredictor, "predict", fail)
        proteins = sparrow.batch(SEQUENCES, {name: arguments}, n_processes=1)
    for key, sequence in SEQUENCES.items():
        assert_same(read_back(proteins[key], name, arguments), read_back(Protein(sequence), name, arguments), name)


def test_the_arguments_table_names_only_names_batch_accepts():
    assert set(ARGUMENTS) <= set(_available_names())
