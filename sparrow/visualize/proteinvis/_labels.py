"""Fitting the labels of sites and domains, once the width of a residue is known.

Each label is first written centered on its residue, or on the middle of its
domain. Here it is moved sideways if it would run off the figure or over the
track's own label, the labels of sites that would overlap are put on rows, and
the track is made taller if its labels need it.
"""

from __future__ import annotations

from collections.abc import Sequence

from matplotlib.axes import Axes
from matplotlib.text import Annotation, Text

from sparrow.visualize.proteinvis._style import _POINTS_PER_INCH

# The least space between two labels side by side, and between one row of
# labels and the next, in points
_LABEL_GAP_PT = 2.0
_ROW_GAP_PT = 0.5

# How much of a label's height is below the point it is written at, by its vertical alignment
_FRACTION_BELOW = {"bottom": 0.0, "center": 0.5, "top": 1.0}


def _text_size_pt(text: Text) -> tuple[float, float]:
    """The size of a piece of text, as drawn.

    Parameters
    ----------
    text : matplotlib.text.Text
        The text, already in the figure.

    Returns
    -------
    tuple of float
        ``(width, height)``, in points.
    """
    assert text.figure is not None, "the text has been drawn, so it is in a figure"
    points_per_pixel = _POINTS_PER_INCH / text.figure.dpi
    extent = text.get_window_extent()
    return extent.width * points_per_pixel, extent.height * points_per_pixel


def _row_height_pt(texts: Sequence[Text]) -> float:
    """The height each row of labels needs, so that one row clears the next.

    Parameters
    ----------
    texts : sequence of matplotlib.text.Text
        The labels.

    Returns
    -------
    float
        The height of the tallest label and the gap between rows, in points;
        0 if there are no labels.
    """
    heights_pt = [_text_size_pt(text)[1] for text in texts if text.get_text()]
    return max(heights_pt) + _ROW_GAP_PT if heights_pt else 0.0


def _fit_labels_across(
    labels: Sequence[Annotation],
    residue_width_pt: float,
    tracks_left_pt: float,
    room_pt: tuple[float, float],
    on_rows: bool,
) -> None:
    """Move a track's labels so that none is cut off and, if they can go on rows, none overlaps another.

    Parameters
    ----------
    labels : sequence of matplotlib.text.Annotation
        The labels, each written at an offset from the residue it is for.
    residue_width_pt : float
        The width of a residue, in points.
    tracks_left_pt : float
        From the left edge of the figure to the left edge of the tracks, in points.
    room_pt : tuple of float
        How far left and right the labels can reach, in points from the left
        edge of the figure.
    on_rows : bool
        Whether a label that would overlap another is moved up to a row above it.
    """
    left_limit_pt, right_limit_pt = room_pt
    row_height_pt = _row_height_pt(labels)
    # the right edge of the last label on each row, lowest row first
    row_ends_pt: list[float] = []

    for label in sorted(labels, key=lambda label: label.xy[0]):
        width_pt, _ = _text_size_pt(label)
        # residue 1 spans from 0.5 to 1.5 on the axis, which starts at 0.5
        centered_left_pt = tracks_left_pt + (label.xy[0] - 0.5) * residue_width_pt - width_pt / 2
        left_pt = max(min(centered_left_pt, right_limit_pt - width_pt), left_limit_pt)

        row = 0
        if on_rows:
            free_rows = (index for index, end_pt in enumerate(row_ends_pt) if end_pt + _LABEL_GAP_PT <= left_pt)
            row = next(free_rows, len(row_ends_pt))
            row_ends_pt[row : row + 1] = [left_pt + width_pt]

        _, offset_y_pt = label.xyann
        label.xyann = (left_pt - centered_left_pt, offset_y_pt + row * row_height_pt)


def _make_room_for_labels(ax: Axes, labels: Sequence[Annotation], height_in: float) -> float:
    """Extend a track above and below, as far as its labels need.

    What is drawn on the track stays the size it was made: its y-axis runs
    from 0 to 1 over ``height_in``, and is extended past them.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The track's axes.
    labels : sequence of matplotlib.text.Annotation
        Its labels.
    height_in : float
        The height the track was made with, in inches.

    Returns
    -------
    float
        The height it needs, in inches.
    """
    height_pt = height_in * _POINTS_PER_INCH
    bottom_pt, top_pt = 0.0, height_pt
    for label in labels:
        _, label_height_pt = _text_size_pt(label)
        written_at_pt = label.xy[1] * height_pt + label.xyann[1]
        label_bottom_pt = written_at_pt - _FRACTION_BELOW[label.get_verticalalignment()] * label_height_pt
        bottom_pt = min(bottom_pt, label_bottom_pt)
        top_pt = max(top_pt, label_bottom_pt + label_height_pt)

    ax.set_ylim(bottom_pt / height_pt, top_pt / height_pt)
    return (top_pt - bottom_pt) / _POINTS_PER_INCH
