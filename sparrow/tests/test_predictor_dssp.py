# Import package, test suite, and other packages as needed
import protfasta
import numpy as np
import pytest
import sparrow
from sparrow.protein import Protein
import pickle

# test both predictor versions and ensure v2 is default
from sparrow.predictors.dssp.dssp_predictor import DSSPPredictor, classes_from_probability

from . import reference_data_path

# The thresholds and minimum region lengths the DSSP methods use unless told otherwise
DEFAULT_THRESHOLD = 0.5
DEFAULT_MINIMUM_LENGTH = {"helicity": 5, "extended": 5, "coil": 1}


## ABOUT:
## Updated in July 2023 based on Stephen's enhanced helicity predictor. The test data used
## here was generate by the notebook in generate_test_data/generate_dssp_data.ipynb
##
## The stored classes were made when a region had to be longer than the minimum length. A
## region of exactly the minimum length now counts too, so expected_classes() adds those
## regions, found in the stored probabilities, to the stored classes.
##


def load_reference(filename):
    """One of the stored reference dictionaries, keyed by the headers of test_seqs_100.fasta."""
    with open(reference_data_path(filename), "rb") as f:
        return pickle.load(f)


def runs_above(probability, threshold):
    """The (start, end) of each run of residues whose probability is above threshold, end exclusive."""
    above = np.concatenate([[0], np.asarray(probability) > threshold, [0]]).astype(int)
    steps = np.diff(above)
    return list(zip(np.flatnonzero(steps == 1), np.flatnonzero(steps == -1)))


def expected_classes(stored_classes, stored_probability, threshold, minimum_length):
    """The stored classes, with the regions of exactly the minimum length set to 1.

    Those regions are the only difference from the stored classes: each is
    checked to be all 0 there, and nothing else is changed.
    """
    expected = np.array(stored_classes)
    for start, end in runs_above(stored_probability, threshold):
        if end - start == minimum_length:
            assert not expected[start:end].any()
            expected[start:end] = 1
    return expected


def test_dssp_helicity_simple():
    """
    Initial sanity check just to make sure things work at a basic level...
    """

    s = "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHELPPGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD"

    X1 = DSSPPredictor(version=1)
    X2 = DSSPPredictor(version=2)

    valid_v2 = np.array(
        [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
    )

    valid_v1 = np.array(
        [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
    )

    # test defaults

    # check v2 works correctly at the predictor level
    assert np.array_equal(X2.predict_helicity_smart(seq=s), valid_v2)

    # check v1 works correctly at the predictor level
    assert np.array_equal(X1.predict_helicity_smart(seq=s), valid_v1)

    # check default classifier from protein is working
    assert np.array_equal(Protein(s).predictor.dssp_helicity(), valid_v2)


##
## The six tests below systematically test the predictors against a set of 100 natural
## sequences using the defaults. Important to ensure defaults don't silently change!!!
##


def test_dssp_helicity_class_test100():

    # read seqs
    seqs = protfasta.read_fasta(reference_data_path("test_seqs_100.fasta"))

    # read precomputed data
    with open(reference_data_path("helicity_class_v2_default_test_seqs_100.pickle"), "rb") as f:
        test_data = pickle.load(f)
    probabilities = load_reference("helicity_prob_v2_default_test_seqs_100.pickle")

    for k in seqs:
        P = Protein(seqs[k])
        expected = expected_classes(
            test_data[k], probabilities[k], DEFAULT_THRESHOLD, DEFAULT_MINIMUM_LENGTH["helicity"]
        )
        assert np.array_equal(P.predictor.dssp_helicity(), expected)


def test_dssp_helicity_prob_test100():

    # read seqs
    seqs = protfasta.read_fasta(reference_data_path("test_seqs_100.fasta"))

    # read precomputed data
    with open(reference_data_path("helicity_prob_v2_default_test_seqs_100.pickle"), "rb") as f:
        test_data = pickle.load(f)

    for k in seqs:
        P = Protein(seqs[k])
        assert np.allclose(P.predictor.dssp_helicity(mode="probability"), test_data[k], rtol=1e-03, atol=1e-03)


def test_dssp_extended_class_test100():

    # read seqs
    seqs = protfasta.read_fasta(reference_data_path("test_seqs_100.fasta"))

    # read precomputed data
    with open(reference_data_path("extended_class_v2_default_test_seqs_100.pickle"), "rb") as f:
        test_data = pickle.load(f)
    probabilities = load_reference("extended_prob_v2_default_test_seqs_100.pickle")

    for k in seqs:
        P = Protein(seqs[k])
        expected = expected_classes(
            test_data[k], probabilities[k], DEFAULT_THRESHOLD, DEFAULT_MINIMUM_LENGTH["extended"]
        )
        assert np.array_equal(P.predictor.dssp_extended(), expected)


def test_dssp_extended_prob_test100():

    # read seqs
    seqs = protfasta.read_fasta(reference_data_path("test_seqs_100.fasta"))

    # read precomputed data
    with open(reference_data_path("extended_prob_v2_default_test_seqs_100.pickle"), "rb") as f:
        test_data = pickle.load(f)

    for k in seqs:
        P = Protein(seqs[k])
        assert np.allclose(P.predictor.dssp_extended(mode="probability"), test_data[k], rtol=1e-03, atol=1e-03)


def test_dssp_coil_class_test100():

    # read seqs
    seqs = protfasta.read_fasta(reference_data_path("test_seqs_100.fasta"))

    # read precomputed data
    with open(reference_data_path("coil_class_v2_default_test_seqs_100.pickle"), "rb") as f:
        test_data = pickle.load(f)
    probabilities = load_reference("coil_prob_v2_default_test_seqs_100.pickle")

    for k in seqs:
        P = Protein(seqs[k])
        expected = expected_classes(test_data[k], probabilities[k], DEFAULT_THRESHOLD, DEFAULT_MINIMUM_LENGTH["coil"])
        assert np.array_equal(P.predictor.dssp_coil(), expected)


def test_dssp_coil_prob_test100():

    # read seqs
    seqs = protfasta.read_fasta(reference_data_path("test_seqs_100.fasta"))

    # read precomputed data
    with open(reference_data_path("coil_prob_v2_default_test_seqs_100.pickle"), "rb") as f:
        test_data = pickle.load(f)

    for k in seqs:
        P = Protein(seqs[k])
        assert np.allclose(P.predictor.dssp_coil(mode="probability"), test_data[k], rtol=1e-03, atol=1e-03)


##
## The three tests below systematically test the classifier with a variety of thresholds and
## minimum element sizes to ensure this all works as expected.
##


def test_dssp_helicity_class_test100_non_default():

    # read seqs
    seqs = protfasta.read_fasta(reference_data_path("test_seqs_100.fasta"))

    # read precomputed data
    with open(reference_data_path("helicity_class_v2_non_default_test_seqs_100.pickle"), "rb") as f:
        test_data = pickle.load(f)
    probabilities = load_reference("helicity_prob_v2_default_test_seqs_100.pickle")

    for k in seqs:
        P = Protein(seqs[k])

        thresh = test_data[k][0]
        minlen = test_data[k][1]
        vals = test_data[k][2]

        expected = expected_classes(vals, probabilities[k], thresh, minlen)
        assert np.array_equal(P.predictor.dssp_helicity(threshold=thresh, minimum_helical_length=minlen), expected)


def test_dssp_extended_class_test100_non_default():

    # read seqs
    seqs = protfasta.read_fasta(reference_data_path("test_seqs_100.fasta"))

    # read precomputed data
    with open(reference_data_path("extended_class_v2_non_default_test_seqs_100.pickle"), "rb") as f:
        test_data = pickle.load(f)
    probabilities = load_reference("extended_prob_v2_default_test_seqs_100.pickle")

    for k in seqs:
        P = Protein(seqs[k])

        thresh = test_data[k][0]
        minlen = test_data[k][1]
        vals = test_data[k][2]

        expected = expected_classes(vals, probabilities[k], thresh, minlen)
        assert np.array_equal(P.predictor.dssp_extended(threshold=thresh, minimum_extended_length=minlen), expected)


def test_dssp_coil_class_test100_non_default():

    # read seqs
    seqs = protfasta.read_fasta(reference_data_path("test_seqs_100.fasta"))

    # read precomputed data
    with open(reference_data_path("coil_class_v2_non_default_test_seqs_100.pickle"), "rb") as f:
        test_data = pickle.load(f)
    probabilities = load_reference("coil_prob_v2_default_test_seqs_100.pickle")

    for k in seqs:
        P = Protein(seqs[k])

        thresh = test_data[k][0]
        minlen = test_data[k][1]
        vals = test_data[k][2]

        expected = expected_classes(vals, probabilities[k], thresh, minlen)
        assert np.array_equal(P.predictor.dssp_coil(threshold=thresh, minimum_coil_length=minlen), expected)


##
## The minimum region length
##


@pytest.mark.parametrize("minimum_length", [1, 2, 5])
def test_a_run_of_exactly_the_minimum_length_counts(minimum_length):
    # a run one residue too short at the start, one of the minimum length in the middle
    # and at the end, each with room between them
    short, exact = [0.9] * (minimum_length - 1), [0.9] * minimum_length
    probability = short + [0.1] + exact + [0.1, 0.1] + exact

    expected = [0] * (minimum_length - 1) + [0] + [1] * minimum_length + [0, 0] + [1] * minimum_length
    assert classes_from_probability(probability, minlen=minimum_length).tolist() == expected
    # and at the start of the sequence
    assert classes_from_probability(probability[::-1], minlen=minimum_length).tolist() == expected[::-1]


def test_a_minimum_length_of_one_drops_nothing():
    probability = np.random.default_rng(3).random(200)
    assert np.array_equal(classes_from_probability(probability, minlen=1), probability > DEFAULT_THRESHOLD)


def test_every_route_keeps_a_strand_of_exactly_the_minimum_length():
    # indices 230-234 of p53 (TIHYN), a run of exactly five with P(extended) of 0.65 to 0.84
    p53 = "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHELPPGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD"
    batched = sparrow.batch([p53], ["predictor.dssp_extended"], device="cpu")[0]
    routes = {
        "Protein.predictor": Protein(p53).predictor.dssp_extended(),
        "sparrow.batch": batched.predictor.dssp_extended(),
        "DSSPPredictor": DSSPPredictor().predict_extended_smart(p53),
    }
    for route, classes in routes.items():
        assert classes[229:236].tolist() == [0, 1, 1, 1, 1, 1, 0], route


def test_predict_dssp_numbers_helix_extended_and_coil():
    predictor = DSSPPredictor()
    helix, coil = "AEAAAKEAAAKEAAAKEALAKAAEAAAK", "GSPGSPGSPGSNGSPGSPGSPGDGSPGS"
    strand = "KTYTVTVNGKTYEFTVEVDGKTVTVTVE"
    for sequence, number in ((helix, 0), (strand, 1), (coil, 2)):
        assert np.argmax(np.bincount(predictor.predict_dssp(sequence))) == number


def test_the_stored_classes_are_missing_only_regions_of_exactly_the_minimum_length():
    # the reference files are the originals; this is all that the tests above add to them
    added = {}
    for kind, minimum_length in DEFAULT_MINIMUM_LENGTH.items():
        classes = load_reference(f"{kind}_class_v2_default_test_seqs_100.pickle")
        probabilities = load_reference(f"{kind}_prob_v2_default_test_seqs_100.pickle")
        added[kind] = 0
        for header, stored in classes.items():
            expected = expected_classes(stored, probabilities[header], DEFAULT_THRESHOLD, minimum_length)
            regions = runs_above(expected, DEFAULT_THRESHOLD)
            changed = np.flatnonzero(expected != np.asarray(stored))
            in_exact_regions = [
                i for start, end in regions if end - start == minimum_length for i in range(start, end)
            ]
            assert changed.tolist() == in_exact_regions
            added[kind] += len(changed)
    assert all(count > 0 for count in added.values()), added
