"""Read and write the GIN centroids as they were published.

The published centroids (Ruff et al. 2026) were fit to vectors that include one
incomplete patterning window per sequence, so they do not match the vectors sparrow
computes. sparrow therefore does not ship them. They are kept in
``docs/gin_centroids``, which explains the difference, for two jobs only: they are the
starting point of the refit in ``build_corrected_gin_reference.py``, and the baseline
in ``compare_gin_centroids.py``. This module is how those scripts read them.
"""

import csv
import os
import sys
from pathlib import Path

import numpy as np

# make sure we import the in-tree sparrow
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from sparrow.nardini.gin import GINReference  # noqa: E402

COMPARISON_DIR = Path(__file__).resolve().parents[2] / "docs" / "gin_centroids"
PUBLISHED_CENTROID_FILE = COMPARISON_DIR / "published_gin_centroids_human_v1.csv"

#: The columns that come before the 90 feature columns.
LABEL_COLUMNS = ("cluster", "description", "num_idrs")


def write_published_centroids(
    feature_names: list[str],
    centroids: np.ndarray,
    descriptions: dict[int, str],
    num_idrs: dict[int, int],
    path: Path = PUBLISHED_CENTROID_FILE,
) -> None:
    """Write the published centroids as one CSV, a row per cluster.

    Parameters
    ----------
    feature_names : list of str
        The 90 NARDINI+ feature names, in the order of the centroid columns.
    centroids : numpy.ndarray
        ``(30, 90)`` centroid coordinates, as z-scores. Row ``i`` is cluster ``i``.
    descriptions : dict
        The published description of each cluster.
    num_idrs : dict
        The published number of human IDRs in each cluster.
    path : pathlib.Path, optional
        Where to write. Default the copy in ``docs/gin_centroids``.
    """
    assert centroids.shape == (len(descriptions), len(feature_names))

    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow([*LABEL_COLUMNS, *feature_names])
        for cluster, centroid in enumerate(centroids):
            # repr of a Python float is the shortest text that reads back as the same number
            coordinates = [repr(value) for value in centroid.tolist()]
            writer.writerow([cluster, descriptions[cluster], num_idrs[cluster], *coordinates])


def read_published_centroids(path: Path = PUBLISHED_CENTROID_FILE) -> GINReference:
    """Read the published centroids back.

    Parameters
    ----------
    path : pathlib.Path, optional
        The CSV to read. Default the copy in ``docs/gin_centroids``.

    Returns
    -------
    sparrow.nardini.gin.GINReference
        The 30 published centroids. They are marked as ``null_method='scramble'``,
        which is how the published vectors were made. Nothing marks the extra
        patterning window, so do not assign sparrow's vectors to them.
    """
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))

    feature_names = [name for name in rows[0] if name not in LABEL_COLUMNS]
    clusters = np.array([int(row["cluster"]) for row in rows])
    assert np.array_equal(clusters, np.arange(len(rows))), "clusters must be numbered from 0, in order"

    return GINReference(
        feature_names=feature_names,
        clusters=clusters,
        centroids=np.array([[float(row[name]) for name in feature_names] for row in rows]),
        descriptions={int(row["cluster"]): row["description"] for row in rows},
        num_idrs={int(row["cluster"]): int(row["num_idrs"]) for row in rows},
        backend="nardini",
        null_method="scramble",
    )
