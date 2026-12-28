"""Compare the published GIN centroids with the two sets sparrow ships.

Writes the tables and figure on the ``docs/gin_centroids`` page. It reads only files in
this repository, so run it again whenever ``build_corrected_gin_reference.py`` has
changed the shipped centroids.

Usage
-----
    python devtools/scripts/compare_gin_centroids.py
"""

import csv
import os
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

# make sure we import the in-tree sparrow
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from published_gin_centroids import COMPARISON_DIR, read_published_centroids  # noqa: E402

from sparrow.nardini.gin import GINReference, load_gin_reference  # noqa: E402

SIZE_TABLE_FILE = COMPARISON_DIR / "gin_cluster_sizes.csv"
SHIFT_TABLE_FILE = COMPARISON_DIR / "gin_centroid_shifts.csv"
FIGURE_FILE = COMPARISON_DIR / "gin_centroid_comparison.svg"

#: How each shipped centroid set is drawn. The two nearly coincide, so one is a small
#: filled point inside the other's open circle.
REFIT_MARKERS = {
    "scramble": {"color": "black", "markersize": 5, "markerfacecolor": "none", "markeredgewidth": 0.6},
    "analytical": {"color": "red", "markersize": 2, "markeredgewidth": 0},
}
SPACING_MARKER = {"color": "blue", "markersize": 3.5, "markeredgewidth": 0}

FIGURE_SIZE_INCHES = (7.0, 3.0)
FIGURE_STYLE = {
    "font.family": "Arial",
    "font.size": 8,
    # keep text as text, so it can be edited in Illustrator
    "svg.fonttype": "none",
    # fixed ids, so an unchanged figure is an unchanged file
    "svg.hashsalt": "gin_centroids",
    "axes.grid": False,
    "legend.frameon": False,
}


def squared_shifts(published: GINReference, refit: GINReference) -> np.ndarray:
    """How far each centroid moved in a refit.

    Parameters
    ----------
    published, refit : GINReference
        The centroids before and after, with clusters and features in the same order.

    Returns
    -------
    numpy.ndarray
        Squared Euclidean distance per cluster, in squared z-score units. This is
        the distance GIN assignment uses.
    """
    assert published.feature_names == refit.feature_names
    assert np.array_equal(published.clusters, refit.clusters)
    return ((refit.centroids - published.centroids) ** 2).sum(axis=1)


def distance_to_nearest_cluster(reference: GINReference) -> np.ndarray:
    """How far each centroid is from the closest other centroid in the same set.

    Parameters
    ----------
    reference : GINReference
        The centroids.

    Returns
    -------
    numpy.ndarray
        Squared Euclidean distance per cluster, in squared z-score units.
    """
    differences = reference.centroids[:, None, :] - reference.centroids[None, :, :]
    distances = (differences**2).sum(axis=2)
    np.fill_diagonal(distances, np.inf)
    return distances.min(axis=1)


def write_table(path: Path, published: GINReference, columns: dict[str, list[str]]) -> None:
    """Write a CSV with a row per cluster, with the headings the page shows.

    Parameters
    ----------
    path : pathlib.Path
        Where to write.
    published : GINReference
        The published centroids, for the cluster numbers and descriptions.
    columns : dict
        The remaining columns, by heading, each with one entry per cluster.
    """
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["Cluster", "Description", *columns])
        for cluster in published.clusters.tolist():
            writer.writerow(
                [cluster, published.descriptions[cluster], *(values[cluster] for values in columns.values())]
            )
    print(f"wrote {path}")


def cluster_size_columns(published: GINReference, refits: dict[str, GINReference]) -> dict[str, list[str]]:
    """The number of human IDRs in each cluster, for each set of centroids.

    Parameters
    ----------
    published : GINReference
        The published centroids.
    refits : dict
        The shipped centroids, by name.

    Returns
    -------
    dict
        One column per set of centroids, for :func:`write_table`.
    """
    references = {"published": published, **refits}
    return {
        name.capitalize(): [str(reference.num_idrs[cluster]) for cluster in published.clusters.tolist()]
        for name, reference in references.items()
    }


def shift_columns(published: GINReference, refits: dict[str, GINReference]) -> dict[str, list[str]]:
    """How far each refit moved each centroid, and how far apart the clusters are.

    Parameters
    ----------
    published : GINReference
        The published centroids.
    refits : dict
        The shipped centroids, by name.

    Returns
    -------
    dict
        One column per refit and one for the distance to the nearest other published
        centroid, for :func:`write_table`. All are squared distances.
    """
    columns = {
        name.capitalize(): [f"{shift:.4f}" for shift in squared_shifts(published, refit)]
        for name, refit in refits.items()
    }
    columns["Spacing"] = [f"{distance:.1f}" for distance in distance_to_nearest_cluster(published)]
    return columns


def draw_coordinates(axes: Axes, published: GINReference, refits: dict[str, GINReference]) -> None:
    """Plot every refit centroid coordinate against its published value.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Where to draw.
    published : GINReference
        The published centroids.
    refits : dict
        The shipped centroids, by name.
    """
    for name, refit in refits.items():
        axes.plot(
            published.centroids.ravel(),
            refit.centroids.ravel(),
            "o",
            label=name,
            **REFIT_MARKERS[name],
        )
    axes.set_xlabel("Published centroid coordinate (z-score)")
    axes.set_ylabel("Refit centroid coordinate (z-score)")
    axes.set_aspect("equal")
    axes.legend(loc="upper left", handletextpad=0.2)


def draw_shifts(axes: Axes, published: GINReference, refits: dict[str, GINReference]) -> None:
    """Plot how far each centroid moved, beside how far apart the clusters are.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Where to draw.
    published : GINReference
        The published centroids.
    refits : dict
        The shipped centroids, by name.
    """
    spacing = distance_to_nearest_cluster(published)
    axes.plot(published.clusters, spacing, "o", label="to nearest other cluster", **SPACING_MARKER)
    for name, refit in refits.items():
        shifts = squared_shifts(published, refit)
        axes.plot(published.clusters, shifts, "o", label=f"moved by refit ({name})", **REFIT_MARKERS[name])
    axes.set_yscale("log")
    axes.set_ylim(1e-4, 1e3)
    axes.set_xlabel("GIN cluster number")
    axes.set_ylabel("Squared distance (z-score$^2$)")
    axes.legend(loc="center right", handletextpad=0.2)


def main() -> None:
    """Write the tables and the figure, and print the summary numbers."""
    published = read_published_centroids()
    refits = {name: load_gin_reference(name) for name in REFIT_MARKERS}

    write_table(SIZE_TABLE_FILE, published, cluster_size_columns(published, refits))
    write_table(SHIFT_TABLE_FILE, published, shift_columns(published, refits))

    with matplotlib.rc_context(FIGURE_STYLE):
        figure, (coordinate_axes, shift_axes) = plt.subplots(1, 2, figsize=FIGURE_SIZE_INCHES, layout="constrained")
        draw_coordinates(coordinate_axes, published, refits)
        draw_shifts(shift_axes, published, refits)
        figure.savefig(FIGURE_FILE, metadata={"Date": None})
        plt.close(figure)
    print(f"wrote {FIGURE_FILE}")

    print(f"published centroid spacing (median squared distance): {published.separation_scale:.1f}")
    for name, refit in refits.items():
        shifts = squared_shifts(published, refit)
        largest_difference = np.abs(refit.centroids - published.centroids).max()
        print(
            f"{name}: squared shift median {np.median(shifts):.4f}, max {shifts.max():.4f} "
            f"(cluster {int(np.argmax(shifts))}); largest change in one coordinate {largest_difference:.3f}"
        )


if __name__ == "__main__":
    main()
