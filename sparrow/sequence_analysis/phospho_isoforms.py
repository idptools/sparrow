"""Phosphoisoforms: every phosphorylation state of a sequence, as phosphomimetic sequences.

Each candidate phosphosite (S, T or Y) is either left alone or replaced with
glutamate (E), the usual phosphomimetic, and every combination is returned as a
sequence. Computing a property over all of them - its distribution of NCPR or
kappa, say - shows how far phosphorylation could move it, which you can compare
with the value for the unmodified sequence. The approach is adapted from
localCIDER's phosphorylation isoforms (Holehouse AS, et al. CIDER: Resources to
Analyze Sequence-Ensemble Relationships of Intrinsically Disordered Proteins.
Biophys J. 2017;112(1):16-21); this implementation is by Garrett M. Ginell.

A sequence with ``n`` candidate sites has ``2**n`` isoforms, so for a sequence
with more than about twenty S/T/Y residues restrict the sites - with
``mode='predict'`` or ``mode='custom'`` - or cap how many may be phosphorylated
at once with ``phospho_rate``. The memory the isoforms need is worked out before
any are made, and a request for more than ``max_memory_GB`` is refused.

From a :class:`~sparrow.protein.Protein`, ``Protein.generate_phosphoisoforms``
calls :func:`phosphoisoforms`.

Examples
--------
>>> from sparrow import Protein
>>> protein = Protein("MKSPEEKTPRYS")
>>> isoforms = phosphoisoforms(protein)
>>> len(isoforms)                  # four S/T/Y sites
16
>>> ncpr = [Protein(isoform).NCPR for isoform in isoforms]
>>> round(protein.NCPR, 3), round(min(ncpr), 3)
(0.083, -0.25)
"""

import itertools
import math
import numbers
from decimal import Decimal
from typing import Any

from sparrow.sparrow_exceptions import SparrowException
from sparrow.tools.utilities import warn_renamed

# functions that lost their get_ prefix: old name -> new name. The old names
# still work, with a DeprecationWarning, for one release.
_RENAMED_FUNCTIONS = {"get_phosphoisoforms": "phosphoisoforms"}

# How far below a whole number of sites n_sites * phospho_rate may fall and still
# count as that number. A rate such as 0.29 is not exact in binary, so 100 sites at
# 0.29 is 28.999999999999996, which would otherwise allow 28 sites rather than 29
_SITE_COUNT_TOLERANCE = 1e-9

#: The most memory the phosphoisoforms may need, in GB (1e9 bytes), unless the caller
#: says otherwise. This is about 5.7 million isoforms of 100 residues: 22 sites
DEFAULT_MAX_MEMORY_GB = 2

# How the candidate sites can be chosen
_MODES = ("all", "predict", "custom")

_BYTES_PER_GB = 1e9

# Peak memory for each isoform beyond its residues, which take a byte each: the string
# itself, and the set of sites it was made from. Measured as 185-235 bytes for 16 to 20
# sites and 40 to 600 residues, and rounded up
_BYTES_PER_ISOFORM = 250


## -----------------------------------------
##
def _predict_all_phosphosites(protein):
    """
    Gets list of predicted phosphosites

    BASED OFF OF:
        predictors in sparrow:
        https://github.com/idptools/sparrow/tree/main/sparrow/predictors/phosphorylation

    Parameters
    ------------
    protein : sparrow.Protein
        sparrow Protein object


    Returns:
    ----------
    list
        list of predicted positions of sites of phosphorylated T, S, and Y
        Note positions are returned as indexed from 0

    """

    # predict phosphosites
    pS = protein.predictor.serine_phosphorylation(return_sites_only=True)
    pT = protein.predictor.threonine_phosphorylation(return_sites_only=True)
    pY = protein.predictor.tyrosine_phosphorylation(return_sites_only=True)

    return list(pS + pT + pY)


## ----------------------------------------
##
def _all_phosphosites(sequence):
    """
    Function which returns a list of all the positions which *could* be
    phosphorylated (i.e. are T/S/Y). NOTE this does not use any kind of
    smart lookup, metadata, or analysis. It's literally, where are the Y/T/S
    residues.
    Note positions are returned as indexed from 0

    Parameters
    ------------
    sequence : str
        Valid amino acid sequence

    Returns:
    ----------
    list
        list of integers corresponding to S/T/Y positions in your sequence

    """
    sites = []
    idx = 0
    for i in sequence:
        if i in ["Y", "S", "T"]:
            sites.append(idx)
        idx = idx + 1
    return sites


## ----------------------------------------
##
def check_isoform_options(mode="all", phospho_rate=1, phosphosites=None, max_memory_GB=DEFAULT_MAX_MEMORY_GB):
    """Check every option that can be judged without looking at a sequence.

    With ``mode='predict'`` finding the sites means running three networks, so a
    mistaken option is refused before that rather than after.

    Parameters
    ----------
    mode, phospho_rate, phosphosites, max_memory_GB
        As for :func:`phosphoisoforms`.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If ``mode`` is not valid, or is ``'custom'`` with no ``phosphosites``; if
        ``phospho_rate`` is not a number between 0 and 1; or if ``max_memory_GB``
        is not a number above 0.
    """
    if mode not in _MODES:
        raise SparrowException(f"Invalid mode passed [{mode}]. Must be one of: 'all', 'predict', 'custom'")
    if mode == "custom" and phosphosites is None:
        raise SparrowException("To use mode='custom' the phosphosites keyword must be defined")

    # NaN is refused by both of these, since any comparison with it is False. As a
    # limit it would otherwise let any number of isoforms through
    if not isinstance(phospho_rate, numbers.Real) or not 0 <= phospho_rate <= 1:
        raise SparrowException(f"phospho_rate must be between 0 and 1 (got {phospho_rate!r})")
    if not isinstance(max_memory_GB, numbers.Real) or not max_memory_GB > 0:
        raise SparrowException(f"max_memory_GB must be a number above 0 (got {max_memory_GB!r})")


## ----------------------------------------
##
def _candidate_sites(protein, mode, phosphosites):
    """The positions that may be phosphorylated, for each way of choosing them.

    Parameters
    ----------
    protein : sparrow.protein.Protein
        The protein.
    mode, phosphosites
        As for :func:`phosphoisoforms`, already checked.

    Returns
    -------
    list of int
        0-indexed positions.
    """
    if mode == "all":
        return _all_phosphosites(protein.sequence)
    if mode == "predict":
        return _predict_all_phosphosites(protein)
    return phosphosites


## ----------------------------------------
##
def _most_sites_on(n_sites, phospho_rate):
    """The most sites that may be phosphorylated at once.

    Parameters
    ----------
    n_sites : int
        The number of candidate sites.
    phospho_rate : float
        As for :func:`phosphoisoforms`, already checked.

    Returns
    -------
    int
    """
    return int(n_sites * phospho_rate + _SITE_COUNT_TOLERANCE)


## ----------------------------------------
##
def check_isoforms_fit_in_memory(
    proteins, mode="all", phospho_rate=1, phosphosites=None, max_memory_GB=DEFAULT_MAX_MEMORY_GB
):
    """Check that every phosphoisoform of some proteins would fit in memory together, without making any.

    The number of isoforms doubles with each site, so a protein with 36 S, T and
    Y residues has 69 billion of them, which would take every byte the computer
    has. :func:`phosphoisoforms` checks one protein with this, and
    :func:`sparrow.batch` a whole batch.

    Parameters
    ----------
    proteins : list of sparrow.protein.Protein
        The proteins.
    mode, phospho_rate, phosphosites, max_memory_GB
        As for :func:`phosphoisoforms`. The limit is on all the proteins together.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If the isoforms would need more than ``max_memory_GB``, or the other
        arguments are not valid.
    """
    check_isoform_options(mode, phospho_rate, phosphosites, max_memory_GB)

    n_isoforms = 0
    n_bytes = 0
    most_sites = 0
    for protein in proteins:
        n_sites = len(_candidate_sites(protein, mode, phosphosites))
        # the number of ways to choose which sites are on, for each number of them allowed
        count = sum(math.comb(n_sites, number_on) for number_on in range(_most_sites_on(n_sites, phospho_rate) + 1))
        n_isoforms += count
        n_bytes += count * (len(protein.sequence) + _BYTES_PER_ISOFORM)
        most_sites = max(most_sites, n_sites)

    if n_bytes > max_memory_GB * _BYTES_PER_GB:
        # the numbers can have thousands of digits, which a Decimal can write as a power of ten
        n_gigabytes = Decimal(n_bytes) / Decimal(_BYTES_PER_GB)
        raise SparrowException(
            f"There would be {Decimal(n_isoforms):.1e} phosphoisoforms, needing about {n_gigabytes:.1e} GB of memory, "
            f"which is over the limit of {max_memory_GB} GB. The number doubles with each candidate site, and there "
            f"are {most_sites} in one sequence. Use phospho_rate to limit how many are phosphorylated at once, "
            "mode='predict' or mode='custom' to have fewer candidates, or max_memory_GB to raise the limit."
        )


## -----------------------------------
##
def _build_phosphoSeqome(sequence, phosphosites, phospho_rate=1):
    """
    Build all phospho-isoforms based on provided phosphosites

    Parameters
    ------------
    sequence : str
        Valid amino acid sequence

    phosphosites : list
        List of valid phosphosite positions

    phospho_rate : float
        Value between 0 and 1 which defines the maximum percent of phosphosites
        can be 'phosphorylated' a each sequence. Defult is 1 (IE all sites can be
        phosphorylated)

    Returns
    ----------
    list
        list of sequences for all posible phospho-isoforms
        based off of the provided inputed list of phosphosites

        When phospho_rate = 1 (100%)
            the length of output list = 2^n where n=len(phosphosites)

    Raises
    ----------
    sparrow.sparrow_exceptions.SparrowException
        If a phosphosite index falls outside the sequence.
    """

    for site in phosphosites:
        if site < 0 or site >= len(sequence):
            raise SparrowException(
                f"Phosphosite index {site} is outside the sequence "
                f"(length {len(sequence)}). Indices are expected to be 0-based."
            )

    n_sites = len(phosphosites)
    _max_phospho_number = _most_sites_on(n_sites, phospho_rate)

    # every set of sites that can be ON together, each as indices into phosphosites.
    # Only the sets allowed are made: all 2^n of them would take far too long for a
    # protein with many sites, however few phospho_rate allows at once
    phosphostates = []
    for number_on in range(_max_phospho_number + 1):
        phosphostates.extend(itertools.combinations(range(n_sites), number_on))

    # the isoforms are in binary counting order, a site being 1 if it is ON and the
    # last site changing fastest: none, the last, the last but one, the last two...
    phosphostates.sort(key=lambda sites_on: sum(1 << (n_sites - 1 - indx) for indx in sites_on))

    phosphoSeqome = []
    for sites_on in phosphostates:
        newseq = list(sequence)

        # set the AA at each ON position to a negative residue (we use E but could
        # be D), so each sequence represents a different phosphostate
        for indx in sites_on:
            newseq[phosphosites[indx]] = "E"

        phosphoSeqome.append("".join(newseq))

    return phosphoSeqome


## -----------------------------------
##
def phosphoisoforms(protein, mode="all", phospho_rate=1, phosphosites=None, max_memory_GB=DEFAULT_MAX_MEMORY_GB):
    """Every phosphoisoform of a protein, with phosphorylated sites replaced by E.

    Replacing a phosphorylated residue with the phosphomimetic glutamate gives an
    approximate way to compute charge-dependent sequence properties of the
    phosphorylated protein.

    Parameters
    ----------
    protein : sparrow.protein.Protein
        The protein.
    mode : {'all', 'predict', 'custom'}, optional
        How the candidate phosphosites are chosen. Default ``'all'``.

        * ``'all'`` - every S, T and Y residue.
        * ``'predict'`` - the sites sparrow's serine, threonine and tyrosine
          phosphorylation predictors call (``Protein.predictor``).
        * ``'custom'`` - the positions in ``phosphosites``.
    phospho_rate : float, optional
        The largest fraction of the candidate sites phosphorylated in any one
        isoform, between 0 and 1: isoforms have at most
        ``n_sites * phospho_rate`` sites changed, rounded down. Default 1,
        which allows every combination.
    phosphosites : list of int, optional
        0-indexed positions of the candidate sites, used only (and required) with
        ``mode='custom'``. They need not be S, T or Y. Default None.
    max_memory_GB : float, optional
        The most memory the isoforms may need, in GB. It is worked out before any
        are made, and a request for more is refused. Default 2, which is every
        combination of 22 sites for a sequence of 100 residues.

    Returns
    -------
    list of str
        One sequence per phosphoisoform; the first is the unmodified sequence.
        With ``n`` candidate sites and ``phospho_rate=1`` there are ``2**n``.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If ``mode`` is not one of 'all', 'predict' or 'custom'; if
        ``mode='custom'`` but no ``phosphosites`` were given; if ``phospho_rate``
        is outside 0-1; if ``max_memory_GB`` is not above 0; if a phosphosite index
        falls outside the sequence; or if the isoforms would need more than
        ``max_memory_GB``.

    Examples
    --------
    >>> from sparrow import Protein
    >>> phosphoisoforms(Protein("MSAPTEEY"))[:4]
    ['MSAPTEEY', 'MSAPTEEE', 'MSAPEEEY', 'MSAPEEEE']
    >>> len(phosphoisoforms(Protein("MSAPTEEY"), phospho_rate=0.5))   # at most one site
    4
    >>> phosphoisoforms(Protein("MSAPTEEY"), mode="custom", phosphosites=[1])
    ['MSAPTEEY', 'MEAPTEEY']
    """

    check_isoforms_fit_in_memory([protein], mode, phospho_rate, phosphosites, max_memory_GB)
    sites = _candidate_sites(protein, mode, phosphosites)
    return _build_phosphoSeqome(protein.sequence, sites, phospho_rate=phospho_rate)


def __getattr__(name: str) -> Any:
    """Resolve a function's old ``get_`` name, with a ``DeprecationWarning``.

    Parameters
    ----------
    name : str
        The attribute asked for.

    Returns
    -------
    Any
        The renamed function.

    Raises
    ------
    AttributeError
        If ``name`` is not one of the renamed functions.
    """
    if name not in _RENAMED_FUNCTIONS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    new_name = _RENAMED_FUNCTIONS[name]
    warn_renamed(f"{__name__}.{name}", f"{__name__}.{new_name}")
    return globals()[new_name]
