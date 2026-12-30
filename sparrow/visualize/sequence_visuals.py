import html

# from IPython import display
from IPython.display import display
from IPython.display import HTML

from sparrow.data.amino_acids import AA_COLOR
from sparrow.sparrow_exceptions import SparrowException


# The color of a residue in opaque_positions, a light grey
_OPAQUE_COLOR = "#a9a9a9"


def _residue_spans(
    seq: str,
    colors: dict[str, str] | None = None,
    bold_positions: list[int] | None = None,
    bold_residues: list[str] | None = None,
    opaque_positions: list[int] | None = None,
    warnings: bool = True,
) -> list[str]:
    """
    Function that generates the HTML for each residue of a sequence, colored as show_sequence colors it.

    Parameters
    ----------
    seq : str
        The amino acid sequence.

    colors, bold_positions, bold_residues, opaque_positions, warnings
        As for show_sequence.

    Returns
    -------
    list of str
        One HTML span for each residue, in order.
    """
    colors = colors or {}
    bold_residues = bold_residues or []
    bold = set(bold_positions or [])
    opaque = set(opaque_positions or [])

    outside = sorted(position for position in bold | opaque if not 1 <= position <= len(seq))
    if outside and warnings:
        print("Warning: positions %s are not in the sequence, which has %i residues" % (outside, len(seq)))

    spans = []
    for position, residue in enumerate(seq, start=1):
        # override with user-suppplied pallete if present, else fall back on the
        # standard pallete, and mark anything in neither in bold black
        invalid = residue not in AA_COLOR and residue not in colors
        if invalid:
            if warnings:
                print("Warning: found invalid amino acid (%s) at position %i" % (residue, position))
            c = "black"
        elif residue in colors:
            c = colors[residue]
        else:
            c = AA_COLOR[residue]

        # check if residue should be light grey and opaque
        # This overrides other coloring
        if position in opaque:
            c = _OPAQUE_COLOR

        text = html.escape(residue)
        # if the residue is invalid, or its type OR position is to be bolded...
        if invalid or residue in bold_residues or position in bold:
            text = "<b>%s</b>" % text
        spans.append('<span style="color:%s">%s</span>' % (c, text))
    return spans


def show_sequence(
    seq,
    blocksize=10,
    newline=50,
    fontsize=14,
    font_family="Courier",
    colors=None,
    header=None,
    bold_positions=None,
    bold_residues=None,
    opaque_positions=None,
    return_raw_string=False,
    warnings=True,
):
    """
    Function that generates an HTML colored string that either renders in the browser or returns the
    html string. Contains various customizable components.

    Parameters
    -------------

    seq : str
        The amino acid sequence to render.

    blocksize : int
        Defines how big blocks of residues are. Default=10. If set to -1 uses length of the sequence (i.e. no spaces are
        inserted).

    newline : int
        Defines how many residues are shown before a newline is printed. Default is 50. If set to -1 uses the length of
        the sequence (i.e. everything is rendered on one line). A line always holds at least one block, so a newline
        smaller than blocksize gives lines of blocksize residues: for shorter lines, make blocksize smaller too.
        The blocks are counted from the start of each line, so they line up from one line to the next.

    fontsize : int
        Fontsize used. Default is 14

    font_family : str
        Which font family (from HTML fonts) is used. Using a non-monospace font makes no sense as columns will be
        unaligned. Default is Courier.

    colors : dict
        Dictionary that allows overiding of default color scheme. Should be of format key-value as 'residue'-'color' where
        residue is a residue in the string and color is a valid HTML color (which can be a Hexcode, standard HTML color name).
        Note that this also lets you define colors for non-standard amino acids should these be useful. Default is an empty
        dictionary. Note also that the standard amino acid colorings are defined at sparrow.data.amino_acids.AA_COLOR

    header : str
        If provided, a string giving a FASTA-style header (include the leading caret yourself). It is written as it is,
        so it cannot hold HTML of its own. Default None.

    bold_positions : list
        List of positions (indexing from 1 onwards) which will be bolded. Useful for highlighting specific regions. Note that this
        defines individual residues so (for example) to bold residues 10 to 15 would require bold_positions=[10,11,12,13,14,15].
        Default is an empty list.

    bold_residues : list
        List of residue types that can be bolded. Useful for highlighting specific residue groups.  Default is an empty list.

    opaque_positions : list
        List of positions (indexing from 1 onwards) which will be grey and slighlty opaque. Useful for highlighting specific regions.
        Note that this defines individual residues so (for example) to grey out residues 10 to 15 would require
        opaque_positions=[10,11,12,13,14,15]. Default is an empty list.

    return_raw_string : bool
        If set to true, the function returns the actual raw HTML string, as opposed to an in-notebook rendering.
        Default is False

    warnings : bool
        If set to true, the function will print warnings if invalid amino acids are found, or if bold_positions or
        opaque_positions has any that are not in the sequence. Default is True.


    Returns
    ----------
    None or str
        If return_raw_string is set to true then an HTML-compatible string is returned.


    Raises
    -------
    sparrow.sparrow_exceptions.SparrowException
        Raises a sparrow exception if invalid input is provided (within reason).

    """

    # resolve the -1 sentinels FIRST, so that an explicit newline=-1 means "the
    # whole sequence on one line" rather than being silently clamped to blocksize
    if blocksize == -1:
        blocksize = len(seq)
    if newline == -1:
        newline = len(seq)

    # a block can never be wider than a line
    if blocksize > newline:
        newline = blocksize

    if blocksize < 1:
        raise SparrowException("blocksize must be >= 1")

    if newline < 1:
        raise SparrowException("newline must be >= 1 (or -1 for the sequence length)")

    colorString = '<p style="font-family:%s;font-size: %ipx">' % (font_family, fontsize)

    if header:
        colorString = colorString + "<b>%s</b><br>" % (html.escape(str(header)))

    spans = _residue_spans(seq, colors, bold_positions, bold_residues, opaque_positions, warnings)
    for index, span in enumerate(spans):
        # blocks are counted along each line, so they line up from one line to the next
        column = index % newline
        if index > 0 and column == 0:
            colorString = colorString + "<br>"
        elif column > 0 and column % blocksize == 0:
            colorString = colorString + " "
        colorString = colorString + span

    colorString = colorString + "</p>"

    if return_raw_string:
        return colorString
    else:
        display(HTML(colorString))
        # HTML(colorString)
