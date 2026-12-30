"""Tests for GIN cluster assignment and the bundled NARDINI reference data.

As in ``test_nardini.py``, the assignment algorithm from the reference notebook is
transcribed here (``_reference_assign``) and used as an oracle, so any change to
the production implementation that would alter a published cluster call fails
loudly. The notebook is MIT-licensed, like the rest of the GIN resource; see
``sparrow/data/nardini/SOURCES.md`` and ``LICENSE-GIN`` beside it.
"""

import csv
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sparrow.nardini import (
    DEFAULT_GIN_REFERENCE,
    GIN_CLIP,
    GIN_REFERENCES,
    REFERENCE_SPECIES,
    TYPES_8,
    assign_gin_clusters,
    build_gin_reference,
    composition_feature_names,
    gin_cluster_definitions,
    load_gin_reference,
    load_reference_background,
    nardini_vectors,
    patterning_feature_names,
)
from sparrow.nardini.patterning import NULL_METHODS
from sparrow.sparrow_exceptions import SparrowException, SparrowWarning

# The synthetic fixtures here are deliberately small, so build_background warns
# that they are weak. That warning is asserted directly in the dedicated tests
# below (pytest.warns overrides this filter); everywhere else it is just noise.
pytestmark = pytest.mark.filterwarnings("ignore::sparrow.sparrow_exceptions.BackgroundQualityWarning")


#: The centroids as published, which the documentation compares with the bundled ones.
PUBLISHED_CENTROID_FILE = (
    Path(__file__).resolve().parents[2] / "docs" / "gin_centroids" / "published_gin_centroids_human_v1.csv"
)

# sequences designed to land in specific published clusters
NOTEBOOK_IDR = "MENDPRVRKFASDGAQWAIKWQKKGWSTLTSRQKQTARAAMGIKLSPVAQPVQKVTRLSAPVALAYREVSTQPRVSTARD"
DE_TRACT = "EEEEEEDDDDEEEEEEDDDDEEEEEEDDDDEEEEEEDDDD"
S_PATCH = "SSSSSSSSSSGGSSSSSSSSSSGGSSSSSSSSSSGGSSSS"
Q_TRACT = "QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ"
K_BLOCK = "KKKKKKKKKKSSSSKKKKKKKKKKSSSSKKKKKKKKKKSS"


# =====================================================================
# Reference implementation, transcribed from notebook cell 8
# =====================================================================


def _reference_assign(zvec, centroids):
    """Return ``(cluster, min_inter_cluster_distance, distances)``."""
    currzvecaa = list(zvec)

    pos = [i for i, ltr in enumerate(currzvecaa) if ltr > 3]
    for p in pos:
        currzvecaa[p] = 3
    pos = [i for i, ltr in enumerate(currzvecaa) if ltr < -3]
    for p in pos:
        currzvecaa[p] = -3

    distances = []
    for c in range(0, len(centroids)):
        distances.append(np.nansum((centroids[c] - currzvecaa) ** 2))

    minval = min(distances)
    tmpdiff = []
    for m in range(0, len(distances)):
        if distances[m] != minval:
            tmpdiff.append(distances[m] - minval)
        else:
            tmpdiff.append(100)

    return pd.Series(distances).idxmin(), min(tmpdiff), np.array(distances)


# =====================================================================
# bundled reference backgrounds
# =====================================================================


@pytest.mark.parametrize("species", sorted(REFERENCE_SPECIES))
def test_reference_backgrounds_load(species):
    background = load_reference_background(species)

    assert len(background) == 54
    assert tuple(background.feature_names) == composition_feature_names()
    assert np.all(np.isfinite(background.mean))
    assert np.all(np.isfinite(background.std))
    assert np.all(background.std >= 0)
    # the published tables do not record how many IDRs went into them
    assert background.num_sequences is None
    assert background.metadata["species"] == REFERENCE_SPECIES[species]
    assert "citation" in background.metadata


def test_reference_background_accepts_latin_name():
    by_key = load_reference_background("human")
    by_latin = load_reference_background("Homo sapiens")
    assert np.array_equal(by_key.mean, by_latin.mean)


def test_changing_a_reference_background_does_not_change_the_next_one():
    background = load_reference_background("human")
    expected = background.std.copy()

    background.std[0] = 1e6
    background.metadata["species"] = "Mus musculus"

    again = load_reference_background("human")
    assert np.array_equal(again.std, expected)
    assert again.metadata["species"] == "Homo sapiens"


def test_reference_background_unknown_species_raises():
    with pytest.raises(SparrowException, match="No bundled NARDINI background"):
        load_reference_background("tardigrade")


def test_reference_background_zero_variance_features_are_safe():
    """Yeast and worm genuinely have no C patches, so std is exactly 0 there."""
    from sparrow.nardini import composition_values

    for species in ("yeast", "worm"):
        background = load_reference_background(species)
        index = list(background.feature_names).index("C Patch")
        assert background.std[index] == 0.0

        z = background.zscores(composition_values(NOTEBOOK_IDR))
        assert np.all(np.isfinite(z))
        assert z[index] == 0.0


def test_reference_background_works_end_to_end():
    result = nardini_vectors(
        {"a": NOTEBOOK_IDR},
        background=load_reference_background("human"),
        seed=1,
    )
    assert result.zscores.shape == (1, 90)
    assert np.all(np.isfinite(result.zscores))


# =====================================================================
# GIN reference data
# =====================================================================


@pytest.mark.parametrize("name", sorted(GIN_REFERENCES))
def test_gin_reference_shape_and_metadata(name):
    reference = load_gin_reference(name)

    assert len(reference) == 30
    assert reference.centroids.shape == (30, 90)
    assert list(reference.clusters) == list(range(30))
    assert reference.metadata["species"] == "Homo sapiens"
    assert reference.metadata["clip"] == 3.0
    assert "Ruff" in reference.metadata["citation"]


@pytest.mark.parametrize("name", sorted(GIN_REFERENCES))
def test_gin_reference_feature_order_matches_sparrow(name):
    """The centroids are only meaningful if our feature order matches theirs."""
    reference = load_gin_reference(name)
    expected = list(patterning_feature_names("8")) + list(composition_feature_names())
    assert list(reference.feature_names) == expected


def test_changing_a_gin_reference_does_not_change_the_next_one(gin_result):
    expected = assign_gin_clusters(gin_result)

    reference = load_gin_reference()
    reference.centroids[:] = 0
    reference.descriptions[7] = "changed"
    # an assignment holds the reference it used, which is the caller's to change too
    expected.reference.centroids[:] = 0

    again = assign_gin_clusters(gin_result)
    assert np.array_equal(again.all_distances, expected.all_distances)
    assert load_gin_reference().describe(7) == "D/E-tracts"


def test_gin_reference_name_ignores_case_and_spaces():
    assert np.array_equal(load_gin_reference("scramble").centroids, load_gin_reference(" Scramble ").centroids)


def test_bundled_references_and_backgrounds_survive_pickling():
    """nardini_proteins sends the background to its worker processes this way."""
    background = load_reference_background("human")
    reference = load_gin_reference()

    assert np.array_equal(pickle.loads(pickle.dumps(background)).std, background.std)
    copied = pickle.loads(pickle.dumps(reference))
    assert np.array_equal(copied.centroids, reference.centroids)
    assert copied.settings == reference.settings


def test_only_references_that_match_sparrow_vectors_are_bundled():
    """Every bundled reference must be fit to vectors sparrow can compute."""
    assert set(GIN_REFERENCES) == {"analytical", "scramble"}
    assert DEFAULT_GIN_REFERENCE == "analytical"
    assert load_gin_reference().null_method == "analytical"

    for name in GIN_REFERENCES:
        assert load_gin_reference(name).metadata["window_convention"] == "n - b + 1 complete windows"


def test_references_are_named_after_their_null_method():
    """The matching reference is found by name, so there must be one per null method."""
    assert set(GIN_REFERENCES) == set(NULL_METHODS)
    for name in GIN_REFERENCES:
        assert load_gin_reference(name).null_method == name


@pytest.mark.parametrize("name", ["mouse", "published"])
def test_unknown_gin_reference_raises(name):
    """The published centroids are documented in docs/gin_centroids, not loadable."""
    with pytest.raises(SparrowException, match="No bundled GIN reference"):
        load_gin_reference(name)


@pytest.mark.parametrize("name", sorted(GIN_REFERENCES))
def test_refit_references_keep_the_published_clusters(name):
    """The refit moves each centroid a little and keeps every cluster's identity.

    Each refit centroid must be nearest its own published counterpart, and move by
    well under 1% of the spacing between published centroids. The descriptions are
    the published ones, and the cluster sizes are recounts over the same 24,508 human
    IDRs, so they total the same and barely change.
    """
    if not PUBLISHED_CENTROID_FILE.exists():
        pytest.skip("the published centroids are only in a checkout of the repository")
    with open(PUBLISHED_CENTROID_FILE, newline="") as handle:
        published = list(csv.DictReader(handle))

    refit = load_gin_reference(name)
    assert [int(row["cluster"]) for row in published] == list(refit.clusters)
    assert [row["description"] for row in published] == list(refit.descriptions.values())

    published_centroids = np.array([[float(row[feature]) for feature in refit.feature_names] for row in published])
    distances = ((refit.centroids[:, None, :] - published_centroids[None, :, :]) ** 2).sum(axis=2)
    assert list(np.argmin(distances, axis=1)) == list(refit.clusters)
    assert np.max(np.diag(distances)) < 0.01 * refit.separation_scale

    published_sizes = np.array([int(row["num_idrs"]) for row in published])
    refit_sizes = np.array([refit.num_idrs[cluster] for cluster in refit.clusters])
    assert published_sizes.sum() == refit_sizes.sum() == 24508
    assert np.all(np.abs(refit_sizes - published_sizes) <= 0.05 * published_sizes)


def test_scramble_reference_records_how_it_was_built():
    metadata = load_gin_reference("scramble").metadata

    assert metadata["window_convention"] == "n - b + 1 complete windows"
    assert "gin_centroids_human_v1" in metadata["initial_centroids"]
    assert metadata["num_clustering_idrs"] == 4529
    assert metadata["clustering_num_scrambles"] == 100000
    assert metadata["seed"] == 42
    assert metadata["build_script"] == "devtools/scripts/build_corrected_gin_reference.py"


def test_gin_cluster_definitions():
    """The default return is plain dictionaries - no pandas required."""
    definitions = gin_cluster_definitions()

    assert isinstance(definitions, list)
    assert len(definitions) == 30
    assert [d["cluster"] for d in definitions] == list(range(30))
    assert definitions[7]["description"] == "D/E-tracts"
    assert definitions[6]["description"] == "S patches"
    assert definitions[11]["description"] == "Q-tracts"
    # the published analysis assigned 24,508 human IDRs across the 30 clusters
    assert sum(d["num_idrs"] for d in definitions) == 24508


def test_gin_cluster_definitions_as_dataframe():
    frame = gin_cluster_definitions(as_dataframe=True)

    assert list(frame.index) == list(range(30))
    assert frame.loc[7, "description"] == "D/E-tracts"
    assert frame["num_idrs"].sum() == 24508


def test_gin_cluster_definitions_follow_the_requested_reference():
    """Each reference has its own counts; the default is the analytical one."""
    assert gin_cluster_definitions() == load_gin_reference("analytical").definitions()
    assert gin_cluster_definitions(reference="scramble") == load_gin_reference("scramble").definitions()
    assert gin_cluster_definitions(reference="scramble") != gin_cluster_definitions()


def test_gin_reference_describe():
    reference = load_gin_reference()
    assert reference.describe(7) == "D/E-tracts"
    assert "no description" in reference.describe(999)


# =====================================================================
# assignment -- agreement with the reference implementation
# =====================================================================


@pytest.fixture(scope="module")
def gin_result():
    """NARDINI+ vectors for a spread of designed sequences, human background."""
    sequences = {
        "notebook_idr": NOTEBOOK_IDR,
        "de_tract": DE_TRACT,
        "s_patch": S_PATCH,
        "q_tract": Q_TRACT,
        "k_block": K_BLOCK,
        "p_patch": "PPPPPPPPPPAAPPPPPPPPPPAAPPPPPPPPPPAAPPPP",
        "aromatic": "YYYYYFFFFFWWWWWYYYYYFFFFFGGGGGSSSSSTTTTT",
    }
    return nardini_vectors(
        sequences,
        background=load_reference_background("human"),
        seed=42,
    )


@pytest.fixture(scope="module")
def scramble_result(gin_result):
    return nardini_vectors(
        dict(zip(gin_result.names, gin_result.sequences)),
        background=load_reference_background("human"),
        null_method="scramble",
        num_scrambles=200,
        seed=1,
    )


@pytest.mark.parametrize("name", sorted(GIN_REFERENCES))
def test_assignment_matches_reference_implementation(gin_result, scramble_result, name):
    reference = load_gin_reference(name)
    if reference.null_method != gin_result.null_method:
        gin_result = scramble_result
    assignment = assign_gin_clusters(gin_result, reference=name)

    for index in range(len(gin_result)):
        expected_cluster, expected_sep, expected_distances = _reference_assign(
            gin_result.zscores[index], reference.centroids
        )

        assert int(assignment.clusters[index]) == int(expected_cluster)
        assert np.allclose(assignment.all_distances[index], expected_distances, rtol=1e-12)
        # separations agree unless the reference hit its 100 sentinel, which does
        # not happen for real z-vectors
        if expected_sep < 100:
            assert assignment.separations[index] == pytest.approx(expected_sep)


@pytest.mark.parametrize("name", sorted(GIN_REFERENCES))
def test_assignment_places_designed_sequences_in_matching_clusters(gin_result, scramble_result, name):
    """A D/E tract should land in 'D/E-tracts', a Q tract in 'Q-tracts', etc."""
    if load_gin_reference(name).null_method != gin_result.null_method:
        gin_result = scramble_result
    frame = assign_gin_clusters(gin_result, reference=name).to_dataframe()

    assert frame.loc["de_tract", "description"] == "D/E-tracts"
    assert frame.loc["s_patch", "description"] == "S patches"
    assert frame.loc["q_tract", "description"] == "Q-tracts"
    assert frame.loc["k_block", "description"] == "K blocks"


# =====================================================================
# assignment -- behaviour
# =====================================================================


def test_assignment_of_a_centroid_recovers_its_own_cluster():
    """Assigning a centroid must return that cluster at distance zero."""
    reference = load_gin_reference()

    assignment = assign_gin_clusters(reference.centroids, reference=reference)

    assert list(assignment.clusters) == list(reference.clusters)
    assert np.allclose(assignment.distances, 0.0)
    assert np.all(assignment.separations > 0)


def test_assignment_accepts_a_single_vector():
    reference = load_gin_reference()
    assignment = assign_gin_clusters(reference.centroids[7], reference=reference)

    assert len(assignment) == 1
    assert int(assignment.clusters[0]) == 7
    assert assignment.descriptions[0] == "D/E-tracts"


def test_assignment_records(gin_result):
    """The default view is plain dictionaries - no pandas required."""
    records = assign_gin_clusters(gin_result).records()

    assert [r["name"] for r in records] == list(gin_result.names)
    assert set(records[0]) == {
        "name",
        "cluster",
        "description",
        "distance",
        "separation",
        "n_saturated",
        "composition_rms_z",
        "is_typical",
    }
    assert all(r["distance"] >= 0 for r in records)
    assert all(r["separation"] >= 0 for r in records)


def test_assignment_dataframe(gin_result):
    frame = assign_gin_clusters(gin_result).to_dataframe()

    assert list(frame.index) == list(gin_result.names)
    assert "composition_rms_z" in frame.columns
    assert np.all(frame["distance"] >= 0)


def test_assignment_via_result_convenience_method(gin_result):
    direct = assign_gin_clusters(gin_result)
    convenience = gin_result.gin_clusters()

    assert list(direct.clusters) == list(convenience.clusters)
    assert np.allclose(direct.separations, convenience.separations)


def test_reference_can_be_given_by_name(scramble_result):
    """A bundled reference's name and the reference object must be interchangeable."""
    by_name = assign_gin_clusters(scramble_result, reference="scramble")
    by_object = assign_gin_clusters(scramble_result, reference=load_gin_reference("scramble"))
    via_result = scramble_result.gin_clusters(reference="scramble")

    assert by_name.reference.null_method == "scramble"
    assert np.array_equal(by_name.all_distances, by_object.all_distances)
    assert np.array_equal(by_name.all_distances, via_result.all_distances)


def test_ranked_clusters(gin_result):
    assignment = assign_gin_clusters(gin_result)
    ranked = assignment.ranked_clusters("de_tract", n=5)

    assert len(ranked) == 5
    distances = [d for _, _, d in ranked]
    assert distances == sorted(distances)
    # the best entry must agree with the assignment itself
    assert ranked[0][0] == int(assignment.clusters[list(gin_result.names).index("de_tract")])


def test_ranked_clusters_by_index_and_unknown_name(gin_result):
    assignment = assign_gin_clusters(gin_result)
    assert assignment.ranked_clusters(0, n=3) == assignment.ranked_clusters(gin_result.names[0], n=3)

    with pytest.raises(SparrowException):
        assignment.ranked_clusters("not-a-sequence")


@pytest.mark.parametrize("n", [-3, 1.5, True, None])
def test_ranked_clusters_refuses_a_number_it_cannot_list(gin_result, n):
    # -3 used to list the nearest 27
    with pytest.raises(SparrowException, match="n must be a whole number of clusters"):
        assign_gin_clusters(gin_result).ranked_clusters(0, n=n)


def test_assignment_requires_composition_block():
    patterning_only = nardini_vectors({"a": NOTEBOOK_IDR}, seed=1)
    assert not patterning_only.has_composition

    with pytest.raises(SparrowException, match="full 90-feature"):
        assign_gin_clusters(patterning_only)

    with pytest.raises(SparrowException, match="full 90-feature"):
        patterning_only.gin_clusters()


@pytest.mark.filterwarnings("ignore::sparrow.sparrow_exceptions.ClusteringQualityWarning")
def test_patterning_only_vectors_work_with_a_patterning_only_reference(gin_result):
    """Clusters can be built without a background, so they have to be usable too."""
    patterning_only = nardini_vectors(dict(zip(gin_result.names, gin_result.sequences)))
    reference = build_gin_reference(patterning_only, k=2, seed=0)

    assignment = assign_gin_clusters(patterning_only, reference=reference)

    from_array = assign_gin_clusters(patterning_only.zscores, reference=reference)
    assert np.array_equal(assignment.clusters, from_array.clusters)
    assert np.all(np.isnan(assignment.composition_rms_z))
    assert np.array_equal(patterning_only.gin_clusters(reference=reference).clusters, assignment.clusters)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"blob_size": 10}, "blob_size=10 against centroids built with blob_size=5"),
        ({"min_fraction": 0.02}, "min_fraction=0.02 against centroids built with min_fraction=0.1"),
        # the same eight types in another order put every patterning feature in the wrong column
        ({"typeset": dict(sorted(TYPES_8.items()))}, "typeset='ala=A aro=FWY .*' against .* typeset='8'"),
    ],
)
def test_vectors_with_other_settings_are_refused(options, message):
    vectors = nardini_vectors({"a": NOTEBOOK_IDR}, background=load_reference_background("human"), **options)

    with pytest.raises(SparrowException, match=message):
        assign_gin_clusters(vectors)

    # a reference that does not record its settings has nothing to check against
    unrecorded = load_gin_reference()
    unrecorded.settings = None
    assert len(assign_gin_clusters(vectors, reference=unrecorded)) == 1


def test_default_typeset_given_as_a_dict_is_accepted(gin_result):
    vectors = nardini_vectors(
        dict(zip(gin_result.names, gin_result.sequences)),
        background=load_reference_background("human"),
        typeset={name: sorted(residues) for name, residues in TYPES_8.items()},
    )
    assert np.array_equal(assign_gin_clusters(vectors).clusters, assign_gin_clusters(gin_result).clusters)


@pytest.mark.filterwarnings("ignore::sparrow.sparrow_exceptions.ClusteringQualityWarning")
def test_window_size_does_not_matter_for_iwd_vectors(gin_result):
    sequences = dict(zip(gin_result.names, gin_result.sequences))
    background = load_reference_background("human")
    default = nardini_vectors(sequences, background=background, backend="iwd")
    other_window = nardini_vectors(sequences, background=background, backend="iwd", blob_size=9)
    reference = build_gin_reference(default, k=2, seed=0)

    expected = assign_gin_clusters(default, reference=reference).clusters
    assert np.array_equal(assign_gin_clusters(other_window, reference=reference).clusters, expected)


def test_nan_is_refused():
    """Nothing but NaN used to be cluster 0, at distance 0 and marked typical."""
    vectors = np.zeros((3, 90))
    vectors[1, 40] = np.nan

    with pytest.raises(SparrowException, match="1 of 3 vectors contain NaN, the first being 'seq_1'"):
        assign_gin_clusters(vectors, reference="analytical")


def test_assignment_rejects_wrong_width():
    with pytest.raises(SparrowException, match="90 NARDINI"):
        assign_gin_clusters(np.zeros((2, 36)), reference="analytical")


@pytest.mark.parametrize("backend,method", [("iwd", "analytical"), ("iwd", "scramble")])
def test_assignment_rejects_non_nardini_backend(backend, method):
    """The bundled centroids live in NARDINI omega/kappa space and nothing else.

    Assigning an IWD vector against them would silently return
    plausible-looking but meaningless cluster labels, so it must be refused.

    The guard compares the vector's backend against the *reference's* rather than
    hard-coding 'nardini', so that a reference you built yourself in IWD space
    accepts IWD vectors - see test_nardini_clustering.py. The bundled
    references are 'nardini', so this case is still refused.
    """
    result = nardini_vectors(
        {"a": NOTEBOOK_IDR},
        background=load_reference_background("human"),
        seed=1,
        backend=backend,
        null_method=method,
    )
    assert result.has_composition  # the failure must be about the backend

    for call in (lambda: assign_gin_clusters(result), result.gin_clusters):
        with pytest.raises(SparrowException, match="different scales") as info:
            call()
        message = str(info.value)
        assert f"'{backend}' vector" in message
        assert "'nardini' space" in message
        # and it says how to proceed, either way
        assert "build_gin_reference()" in message


def test_default_reference_matches_how_the_vectors_were_computed(gin_result, scramble_result):
    """Each null method has its own refit centroids, and assignment must pick the right ones."""
    assert gin_result.gin_clusters().reference.null_method == "analytical"
    assert scramble_result.gin_clusters().reference.null_method == "scramble"


@pytest.mark.parametrize("null_method,wrong", [("analytical", "scramble"), ("scramble", "analytical")])
def test_mismatched_null_method_is_refused_and_names_the_right_reference(
    gin_result, scramble_result, null_method, wrong
):
    result = gin_result if null_method == "analytical" else scramble_result
    with pytest.raises(SparrowException, match=f"pass reference='{null_method}'"):
        assign_gin_clusters(result, reference=wrong)


def test_bare_array_warns_unless_the_reference_is_named(gin_result):
    """An array has lost its null method, so choosing centroids for it cannot be silent."""
    with pytest.warns(SparrowWarning, match="reference='scramble'"):
        assumed = assign_gin_clusters(gin_result.zscores)
    assert assumed.reference.null_method == "analytical"

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        named = assign_gin_clusters(gin_result.zscores, reference="analytical")
    assert np.array_equal(named.all_distances, assumed.all_distances)


def test_assignment_accepts_the_nardini_backend_explicitly():
    result = nardini_vectors(
        {"a": NOTEBOOK_IDR},
        background=load_reference_background("human"),
        seed=1,
        backend="nardini",
    )
    assert len(result.gin_clusters()) == 1


def test_clipping_is_applied_by_default():
    """An extreme feature must not be allowed to dominate the distance."""
    reference = load_gin_reference()

    # start from a centroid, then blow one feature far out of range
    vector = reference.centroids[7].copy()
    vector[40] = 500.0

    clipped = assign_gin_clusters(vector, reference=reference)
    unclipped = assign_gin_clusters(vector, reference=reference, clip=None)

    # with clipping the assignment survives one crazy feature
    assert int(clipped.clusters[0]) == 7
    # without it, the distance explodes
    assert unclipped.distances[0] > clipped.distances[0] * 100


def test_clip_value_default_matches_published_procedure():
    assert GIN_CLIP == 3.0


def test_assignment_repr(gin_result):
    assert "sequences" in repr(assign_gin_clusters(gin_result))
    assert "clusters" in repr(load_gin_reference())


def test_assignment_is_deterministic_given_a_seed():
    kwargs = dict(background=load_reference_background("human"), seed=5)
    a = nardini_vectors({"x": NOTEBOOK_IDR}, **kwargs).gin_clusters()
    b = nardini_vectors({"x": NOTEBOOK_IDR}, **kwargs).gin_clusters()

    assert list(a.clusters) == list(b.clusters)
    assert np.allclose(a.distances, b.distances)


def test_all_distances_shape(gin_result):
    assignment = assign_gin_clusters(gin_result)
    assert assignment.all_distances.shape == (len(gin_result), 30)


def test_custom_reference_is_used():
    """A caller-supplied reference must override the bundled one."""
    from sparrow.nardini.gin import GINReference

    reference = load_gin_reference()
    # a two-cluster reference built from two of the real centroids
    custom = GINReference(
        feature_names=reference.feature_names,
        clusters=np.array([0, 1]),
        centroids=reference.centroids[[7, 11]],
        descriptions={0: "fake DE", 1: "fake Q"},
    )

    assignment = assign_gin_clusters(reference.centroids[11], reference=custom)
    assert int(assignment.clusters[0]) == 1
    assert assignment.descriptions[0] == "fake Q"


def test_gin_reference_rejects_inconsistent_shape():
    from sparrow.nardini.gin import GINReference

    with pytest.raises(SparrowException):
        GINReference(
            feature_names=("a", "b", "c"),
            clusters=np.array([0, 1]),
            centroids=np.zeros((2, 5)),
        )
