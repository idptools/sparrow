import numpy as np

from sparrow.sparrow_exceptions import SparrowException


def check_result_options(seq, raw_values=False, return_sites_only=False, windowsize=4):
    """Check that a phosphorylation method can return what it was asked for, before its network is run.

    Parameters
    ----------
    seq : str
        Amino acid sequence.
    raw_values, return_sites_only, windowsize
        As for :func:`phosphorylation_result`.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If ``raw_values`` and ``return_sites_only`` are both True, or
        phosphosites are wanted for a sequence too short to have them.
    """
    if raw_values and return_sites_only:
        raise SparrowException("A phosphorylation prediction cannot have both raw_values and return_sites_only")
    if not raw_values:
        _check_long_enough(seq, windowsize)


def _check_long_enough(seq, windowsize):
    """Check that a sequence is at least as long as the window phosphosites are found in.

    Parameters
    ----------
    seq : str
        Amino acid sequence.
    windowsize : int
        Residues either side of the central one, as for :func:`return_hits`.

    Raises
    ------
    sparrow.sparrow_exceptions.SparrowException
        If the sequence is shorter than ``2 * windowsize + 1`` residues.
    """
    if len(seq) < (2 * windowsize) + 1:
        raise SparrowException(
            f"Cannot predict phosphosites when the sequence length is less than 1+{2 * windowsize}. NB: length = {len(seq)}"
        )


def return_hits(seq, phospho_probability, target_res, windowsize=4, threshold=0.6, return_sites_only=False):
    """
    Function that parses through a sequence and annotated phosphosite
    probabilities to extract out specific positions or a per-residue
    binary mask of phosphorylatio or non-phosphorylation.

    This function works by sliding a +/- windowsize window across the
    sequence and if the central residue in that window has a probability
    of at least threshold then all the target_res in that window are set
    to be putative phosphosites. The window includes the residues exactly
    windowsize before and after the central one, and stops at the ends of
    the sequence.

    Parameters
    --------------
    seq : str
        Amino acid sequence

    phospho_probability : list
        A list with per-residue probabilities for a residue to have been
        phosphorylated or not.

    windowsize : int
        Define the size of the window this algorithm uses to extend the
        influenc of a local phosphosite probability. Note the windowsize
        gets applied +/- a central position

    target_res : str
        A string with a single residue which each residue in the sequence
        is compared against.

    threshold : float
        A threshold value used to deliniate between phosphosites for masking.
        Default is 0.6.

    return_sites_only : bool
        A flag which, if set to True, means the function returns only the positions
        found in a list. If set to False the function returns a binary mask
        list equal in length to the sequence, where '1's mean the residue
        is predicted to be a phosphosite and '0' mean they're not. Default
        is False.

    Returns
    -----------
    list
        Returns EITHER a list (len == seq) if return_positions = False which
        contains a per-residue phosphomask (i.e. 1 = phospho 0 if not) OR
        returns a list of index positions that correspond to phosphosites.

        If return_positions is True, the function guarentees the order of
        indices returned will be numerical

    """

    ## sanity checking first
    if len(target_res) != 1:
        raise SparrowException("Target res must be a single amino acid")

    if threshold > 1 or threshold < 0:
        raise SparrowException("Probability threshold used in phosphosite masking must be between 0 and 1")

    if windowsize < 1:
        raise SparrowException("Window size must be a positive integer")

    if len(seq) != len(phospho_probability):
        raise SparrowException("Sequence length and probability vector must be the same length")

    seqlen = len(seq)

    potential_hits = set([])

    _check_long_enough(seq, windowsize)

    # for each residue
    for idx, res in enumerate(seq):
        # if this is a low-probablity residue skip and move on
        if phospho_probability[idx] < threshold:
            continue

        # if we're in the N-terminal residues just excise out a fragment of
        # varying size until we get into the sequence
        if idx < windowsize:
            slice_start = 0
            current_slice = seq[slice_start : idx + windowsize + 1]

        # while in the 'middle' of the sequence
        elif idx >= windowsize and idx <= (seqlen - (windowsize + 1)):
            slice_start = idx - windowsize
            current_slice = seq[slice_start : idx + windowsize + 1]

        # at the C-terminus
        else:
            slice_start = idx - windowsize
            current_slice = seq[slice_start:]

        # for each residue in the
        for local_idx, aa in enumerate(current_slice):
            if aa == target_res:
                global_pos = local_idx + slice_start

                if global_pos not in potential_hits:
                    potential_hits.add(global_pos)

    # if we just want to return the phosphoindices. Note
    # we sort these to guarentee the order of return.
    if return_sites_only:
        return sorted(list(potential_hits))
    else:
        return_list = []
        for i in range(0, len(seq)):
            if i in potential_hits:
                return_list.append(1)
            else:
                return_list.append(0)

        return return_list


def phosphorylation_result(
    seq, phospho_probability, target_res, raw_values=False, return_sites_only=False, windowsize=4, threshold=0.6
):
    """A phosphorylation predictor's result, made from its per-residue probabilities.

    The phosphorylation networks predict the probability that each residue is
    phosphorylated; everything the predictors return is made from that, here,
    whether the probability was predicted for this sequence alone or in a
    batch.

    Parameters
    ----------
    seq : str
        Upper-case amino acid sequence.
    phospho_probability : list of float
        The probability that each residue is phosphorylated.
    target_res : str
        The residue the predictor is for: ``'S'``, ``'T'`` or ``'Y'``.
    raw_values : bool, optional
        Return the probabilities themselves, as an array. Default False.
    return_sites_only : bool, optional
        Return only the positions of the predicted phosphosites. Default False.
    windowsize : int, optional
        As for :func:`return_hits`. Default 4.
    threshold : float, optional
        As for :func:`return_hits`. Default 0.6.

    Returns
    -------
    numpy.ndarray or list
        The probabilities if ``raw_values``; a list of site positions if
        ``return_sites_only``; otherwise a binary mask array, 1 at each
        predicted phosphosite.
    """
    if raw_values:
        return np.array(phospho_probability)

    if return_sites_only:
        return return_hits(
            seq, phospho_probability, target_res, windowsize=windowsize, threshold=threshold, return_sites_only=True
        )

    return np.array(return_hits(seq, phospho_probability, target_res, windowsize=windowsize, threshold=threshold))
