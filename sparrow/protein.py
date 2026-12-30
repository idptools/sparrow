"""Core Protein module.

This module exposes the :class:`Protein` class, a lightweight container providing
on-demand computation of sequence-derived biophysical parameters and access to
predictors, polymeric properties, plugins, and sequence analysis utilities.

"""

from protfasta import utilities as protfasta_utilities

from sparrow import sparrow_exceptions
from sparrow.data import amino_acids

from sparrow.properties import PROPERTY_NAMES, charge, composition, encoding, patches, patterning, profiles
from sparrow.sequence_analysis import (
    elm,
    phospho_isoforms,
    sequence_complexity,
)
from sparrow.sequence_analysis.plaac.plaac import score_sequence as plaac_score_sequence
from sparrow.tools import utilities
from sparrow.visualize import sequence_visuals

__all__ = ["Protein"]

# The analyses linear_sequence_profile offers, each a batch property that
# sparrow.properties.profiles.window_profile scores over every window at once.
_LINEAR_PROFILE_MODES = {
    "FCR": composition.fraction_charged,
    "NCPR": composition.net_charge_per_residue,
    "aromatic": composition.fraction_aromatic,
    "aliphatic": composition.fraction_aliphatic,
    "polar": composition.fraction_polar,
    "proline": composition.fraction_proline,
    "positive": composition.fraction_positive,
    "negative": composition.fraction_negative,
    "hydrophobicity": composition.hydrophobicity,
    "seg-complexity": composition.seg_complexity,
    # every window has the same length, so kappa scores them all as one array
    "kappa": patterning.kappa,
}


class Protein:
    def __init__(self, s, validate=False):
        """
        Construct a Protein object from a single amino acid sequence.

        The sequence is stored upper-cased. Construction is lazy: no sequence
        parameters are computed here, and each property/method calculates (and
        caches) its value on first access.

        Parameters
        ----------
        s : str
            Amino acid sequence. Stored upper-cased.
        validate : bool, optional
            If True, the sequence is checked for non-standard residues and any
            that are found are converted to standard amino acids according to
            the rules below. If a residue cannot be converted, a
            ``SparrowException`` is raised. Default is False.

            * ``B -> N``
            * ``U -> C``
            * ``X -> G``
            * ``Z -> Q``
            * ``* -> <empty string>``
            * ``- -> <empty string>``
            * a space ``-> <empty string>``

        Raises
        ------
        sparrow.sparrow_exceptions.SparrowException
            If ``validate`` is True and the sequence still contains an invalid
            residue after attempted conversion.

        See Also
        --------
        sparrow.sequence_analysis.plugins.PluginManager : Plugin interface.
        sparrow.predictors.Predictor : Sequence-based predictors.
        sparrow.polymer.Polymeric : Polymer property calculations.
        """

        # If validation is needed...
        if validate:
            s = s.upper()
            if encoding.is_valid_protein_sequence(s) is False:
                fixed = protfasta_utilities.convert_to_valid(s)

                if encoding.is_valid_protein_sequence(fixed) is False:
                    raise sparrow_exceptions.SparrowException(f"Invalid amino acid in {fixed}")

                self.__seq = fixed
            else:
                self.__seq = s.upper()

        else:
            self.__seq = s.upper()

        # every value this protein has computed: a property's under its name, a
        # method's under its name and arguments. sparrow.batch fills it from
        # outside through _store.
        self.__results = {}

        # the sequence encoded and counted once, shared by every property
        self.__encoded = None
        self.__residue_counts = None

        # the accessors, each made on first use
        self.__predictor_object = None
        self.__polymeric_object = None
        self.__plugin_object = None
        self.__nardini_object = None
        self.__visualizer_object = None

    # .................................................................
    #
    def __encoded_sequence(self):
        """This sequence as residue codes, encoded once and shared by every
        property that needs them."""
        if self.__encoded is None:
            self.__encoded = encoding.encode_batch(self.__seq)
        return self.__encoded

    def __counts(self):
        """Residue counts of this sequence, computed once and shared by every
        composition property."""
        if self.__residue_counts is None:
            self.__residue_counts = composition.count_residues(self.__encoded_sequence())
        return self.__residue_counts

    def _store(self, name, value):
        """Adopt the value of a scalar property computed outside this Protein.

        Used by sparrow.batch, which computes a property for a whole batch with
        :func:`sparrow.properties.compute` - the same function, with the same
        arguments, that the property calls - and stores each sequence's value
        here, so that the property returns it rather than computing it again.
        The value is the one the property would compute, to the last bit; one
        this protein has already computed is kept.

        Parameters
        ----------
        name : str
            The property, one of :data:`sparrow.properties.PROPERTY_NAMES`.
        value : float
            Its value for this sequence.

        Returns
        -------
        None

        Raises
        ------
        sparrow.sparrow_exceptions.SparrowException
            If ``name`` is not one of the scalar properties.
        """
        if name not in PROPERTY_NAMES:
            raise sparrow_exceptions.SparrowException(
                f"{name!r} is not a scalar Protein property; these are {list(PROPERTY_NAMES)}"
            )
        self.__results.setdefault(name, float(value))

    # .................................................................
    #
    @property
    def molecular_weight(self):
        """
        Molecular weight of the protein in Daltons.

        Computed as the sum of the amino acids' molecular weights minus one
        water molecule per peptide bond. Calculated on first access and cached.

        Returns
        -------
        float
            Molecular weight in Daltons (Da).
        """

        if "molecular_weight" not in self.__results:
            self.__results["molecular_weight"] = float(composition.molecular_weight(self.__counts())[0])

        return utilities.copy_of(self.__results["molecular_weight"])

    # .................................................................
    #
    @property
    def amino_acid_fractions(self):
        """
        Per-amino-acid fractional composition of the sequence.

        Calculated on first access and cached.

        Returns
        -------
        dict
            Dictionary with the 20 standard single-letter amino acid codes as
            keys and the fraction of the sequence made up by each residue as
            values (each between 0 and 1; the values sum to 1).
        """

        if "amino_acid_fractions" not in self.__results:
            self.__results["amino_acid_fractions"] = dict(
                zip(encoding.RESIDUES, composition.amino_acid_fractions(self.__counts())[0].tolist())
            )

        return utilities.copy_of(self.__results["amino_acid_fractions"])

    # .................................................................
    #
    @property
    def FCR(self):
        """
        Returns the fraction of charged residues (FCR) in the sequence.
        Charged residues are Asp, Glu, Lys and Arg.

        Returns
        --------
        float
            Float between 0 and 1

        """
        if "FCR" not in self.__results:
            self.__results["FCR"] = float(composition.fraction_charged(self.__counts())[0])
        return utilities.copy_of(self.__results["FCR"])

    # .................................................................
    #
    @property
    def fraction_positive(self):
        """
        Returns the fraction of positively charged residues in the sequence.
        Positive residues are Arg and Lys (not His at physiological pH).

        Returns
        --------
        float
            Float between 0 and 1

        """
        if "fraction_positive" not in self.__results:
            self.__results["fraction_positive"] = float(composition.fraction_positive(self.__counts())[0])

        return utilities.copy_of(self.__results["fraction_positive"])

    # .................................................................
    #
    @property
    def fraction_negative(self):
        """
        Returns the fraction of negatively charged residues in the
        sequence. Negative residues are Asp and Glu.

        Returns
        --------
        float
            Float between 0 and 1
        """
        if "fraction_negative" not in self.__results:
            self.__results["fraction_negative"] = float(composition.fraction_negative(self.__counts())[0])

        return utilities.copy_of(self.__results["fraction_negative"])

    # .................................................................
    #
    @property
    def NCPR(self):
        """
        Returns the net charge per residue of the sequence. Net
        charge is defined as (fraction positive) - (fraction negative)

        Returns
        --------
        float
            Float between -1 and +1
        """

        if "NCPR" not in self.__results:
            self.__results["NCPR"] = float(composition.net_charge_per_residue(self.__counts())[0])

        return utilities.copy_of(self.__results["NCPR"])

    # .................................................................
    #
    @property
    def kappa(self):
        """
        Charge segregation parameter (kappa) for the sequence.

        Kappa measures how the positive (Arg, Lys) and negative (Asp, Glu)
        residues are patterned along the sequence: values near 0 indicate
        well-mixed charges and values near 1 indicate segregated (blocky)
        charges. It is computed as the average of kappa evaluated with window
        sizes 5 and 6, with values above 1 flattened to 1.

        Returns -1 when kappa is undefined, i.e. the sequence is shorter than 6
        residues or it lacks residues from one of the charge groups. Calculated
        on first access and cached.

        Returns
        -------
        float
            Kappa value between 0 and 1, or -1 if undefined.

        See Also
        --------
        compute_kappa_x : Generic kappa for arbitrary residue groups / windows.
        """

        if "kappa" not in self.__results:
            self.__results["kappa"] = float(patterning.kappa(self.__encoded_sequence())[0])

        return utilities.copy_of(self.__results["kappa"])

    @property
    def SCD(self):
        """
        Returns the default sequence charge decoration (SCD) parameter,
        a charge-patterning metric defined by Sawle and Ghosh (2015).

        Charge groups are fixed to the acidic (E, D) and basic (R, K) residues;
        use :meth:`compute_SCD_x` for arbitrary groups. Calculated on first
        access and cached.

        Returns
        -------
        float
            The sequence charge decoration.

        References
        ----------
        Sawle, L. & Ghosh, K. A theoretical method to compute sequence-dependent
        configurational properties in charged polymers and proteins. J. Chem.
        Phys. 143, 085101 (2015).
        """
        if "SCD" not in self.__results:
            self.__results["SCD"] = float(
                patterning.scd(self.__encoded_sequence(), group1=["E", "D"], group2=["R", "K"])[0]
            )

        return utilities.copy_of(self.__results["SCD"])

    @property
    def SHD(self):
        """
        Returns the default sequence hydropathy decoration (SHD) parameter,
        a hydrophobicity-patterning metric defined by Zheng et al. (2020).

        Hydrophobicity values use the HPS model's hydropathy scale
        (:data:`sparrow.data.amino_acids.AA_hydro_HPS`), which is what SHD was
        defined with; use :meth:`compute_SHD_custom` to supply your own.
        Calculated on first access and cached.

        Returns
        -------
        float
            The sequence hydropathy decoration.

        References
        ----------
        Zheng, W. et al. Hydropathy Patterning Complements Charge Patterning to
        Describe Conformational Preferences of Disordered Proteins. J. Phys.
        Chem. Lett. 11, 3408-3415 (2020).
        """
        if "SHD" not in self.__results:
            self.__results["SHD"] = float(patterning.shd(self.__seq)[0])

        return utilities.copy_of(self.__results["SHD"])

    # .................................................................
    #
    @property
    def fraction_aromatic(self):
        """
        Returns the fraction of aromatic residues in the sequence. Aromatic
        residues are Tyr, Phe, Trp.

        Returns
        --------
        float
            Float between 0 and 1
        """

        if "fraction_aromatic" not in self.__results:
            self.__results["fraction_aromatic"] = float(composition.fraction_aromatic(self.__counts())[0])

        return utilities.copy_of(self.__results["fraction_aromatic"])

    # .................................................................
    #
    @property
    def fraction_aliphatic(self):
        """
        Returns the fraction of aliphatic residues in the sequence.
        Aliphatic residues are Ala, Leu, Ile, Met, Val.

        Returns
        --------
        float
            Float between 0 and 1
        """

        if "fraction_aliphatic" not in self.__results:
            self.__results["fraction_aliphatic"] = float(composition.fraction_aliphatic(self.__counts())[0])

        return utilities.copy_of(self.__results["fraction_aliphatic"])

    # .................................................................
    #
    @property
    def fraction_polar(self):
        """
        Returns the fraction of polar residues in the sequence.
        Polar residues are Gln, Asn, Ser, Thr, His and Gly.

        Returns
        --------
        float
            Float between 0 and 1
        """

        if "fraction_polar" not in self.__results:
            self.__results["fraction_polar"] = float(composition.fraction_polar(self.__counts())[0])

        return utilities.copy_of(self.__results["fraction_polar"])

    # .................................................................
    #
    @property
    def fraction_proline(self):
        """
        Returns the fraction of proline residues.

        Returns
        --------
        float
            Float between 0 and 1
        """
        if "fraction_proline" not in self.__results:
            self.__results["fraction_proline"] = self.amino_acid_fractions["P"]

        return utilities.copy_of(self.__results["fraction_proline"])

    # .................................................................
    #
    @property
    def hydrophobicity(self):
        """
        Mean hydrophobicity of the sequence on the Kyte-Doolittle scale.

        Returns the sequence-averaged per-residue hydrophobicity (the mean over
        all residues). The scale (:data:`sparrow.data.amino_acids.AA_hydro_KD`)
        is shifted by +4.5 from the published one, so it runs from 0 (Arg) to 9
        (Ile) rather than from -4.5 to 4.5.
        Calculated on first access and cached. For a per-residue
        hydrophobicity track, use :meth:`linear_sequence_profile` with
        ``mode='hydrophobicity'``.

        Returns
        -------
        float
            Mean per-residue Kyte-Doolittle hydrophobicity, between 0 and 9.
        """
        if "hydrophobicity" not in self.__results:
            self.__results["hydrophobicity"] = float(composition.hydrophobicity(self.__counts())[0])

        return utilities.copy_of(self.__results["hydrophobicity"])

    # .................................................................
    #
    @property
    def fraction_chain_expanding(self):
        """
        Fraction of residues that are chain-expanding (E, D, R, K, P).

        Chain-expanding residues drive a disordered chain towards more expanded
        conformations, through a mix of charge-charge repulsion and backbone
        stiffening. Calculated on first access and cached.

        Returns
        -------
        float
            Fraction between 0 and 1.
        """
        if "fraction_chain_expanding" not in self.__results:
            self.__results["fraction_chain_expanding"] = float(
                composition.fraction_chain_expanding(self.__counts())[0]
            )

        return utilities.copy_of(self.__results["fraction_chain_expanding"])

    # .................................................................
    #
    @property
    def fraction_disorder_promoting(self):
        """
        Fraction of residues that are disorder-promoting.

        Uses the standard disorder-promoting set (T, A, G, R, D, H, Q, K, S, E, P);
        see :data:`sparrow.data.amino_acids.DISORDER_PROMOTING`. Calculated on
        first access and cached.

        Returns
        -------
        float
            Fraction between 0 and 1.
        """
        if "fraction_disorder_promoting" not in self.__results:
            self.__results["fraction_disorder_promoting"] = float(
                composition.fraction_disorder_promoting(self.__counts())[0]
            )

        return utilities.copy_of(self.__results["fraction_disorder_promoting"])

    # .................................................................
    #
    @property
    def isoelectric_point(self):
        """
        Estimated isoelectric point (pI) of the sequence.

        Found by bisecting on pH until the mean charge of the titratable side
        chains is within 0.02 of zero
        (:data:`sparrow.properties.charge.PI_THRESHOLD`), using the side-chain
        pKa values in :data:`sparrow.data.amino_acids.AA_PKA` (EMBOSS's, except
        lysine at 10.0 rather than 10.8). Termini are not included. Both the
        tolerance and the pKa values match localCIDER's
        ``get_isoelectric_point()``. A sequence with no titratable residues
        returns 7.0. Calculated on first access and cached.

        The charge of a sequence with nearly equal numbers of acids and bases
        changes little with pH around neutral, so there the tolerance can leave
        the estimate a pH unit or more from where the charge is exactly zero: 26
        Lys and 25 Glu give 7.0, where the exact value is 8.6.

        Returns
        -------
        float
            The estimated pI.

        See Also
        --------
        charge_at_pH : The charge this bisects on, at a pH of your choosing.
        """
        if "isoelectric_point" not in self.__results:
            self.__results["isoelectric_point"] = float(charge.isoelectric_point(self.__counts())[0])

        return utilities.copy_of(self.__results["isoelectric_point"])

    # .................................................................
    #
    @property
    def PPII_propensity(self):
        """
        Mean polyproline II (PPII) propensity on the Hilser scale.

        PPII is an extended left-handed helical conformation that disordered
        regions sample readily; a high mean propensity is associated with more
        expanded ensembles. Calculated on first access and cached.

        Returns
        -------
        float
            Mean per-residue PPII propensity
            (:data:`sparrow.data.amino_acids.AA_PPII_HILSER`).
        """
        if "PPII_propensity" not in self.__results:
            self.__results["PPII_propensity"] = float(composition.polyproline_II_propensity(self.__counts())[0])

        return utilities.copy_of(self.__results["PPII_propensity"])

    # .................................................................
    #
    @property
    def RK_ratio(self):
        """
        ``log10`` of the arginine-to-lysine ratio, with a +1 pseudo-count.

        Positive means R-rich, negative means K-rich, zero means balanced. R and K
        carry the same formal charge but behave differently - arginine's guanidinium
        group supports cation-pi and stacking interactions that lysine does not - so
        the split between them is informative where net charge alone is not.

        The +1 pseudo-count keeps the value finite when either residue is absent,
        which is common in short IDRs. This matches the NARDINI+ ``'R/K Ratio'``
        feature. Calculated on first access and cached.

        Returns
        -------
        float
            ``log10((count(R) + 1) / (count(K) + 1))``.
        """
        if "RK_ratio" not in self.__results:
            self.__results["RK_ratio"] = float(composition.log_residue_ratio(self.__counts(), "R", "K")[0])

        return utilities.copy_of(self.__results["RK_ratio"])

    # .................................................................
    #
    @property
    def ED_ratio(self):
        """
        ``log10`` of the glutamate-to-aspartate ratio, with a +1 pseudo-count.

        Positive means E-rich, negative means D-rich. As with
        :attr:`RK_ratio`, the two residues share a formal charge but differ in
        side-chain length and helix propensity. Matches the NARDINI+
        ``'E/D Ratio'`` feature. Calculated on first access and cached.

        Returns
        -------
        float
            ``log10((count(E) + 1) / (count(D) + 1))``.
        """
        if "ED_ratio" not in self.__results:
            self.__results["ED_ratio"] = float(composition.log_residue_ratio(self.__counts(), "E", "D")[0])

        return utilities.copy_of(self.__results["ED_ratio"])

    # .................................................................
    #
    def charge_at_pH(self, pH=7.4, normalize=True):
        """
        Mean charge of the titratable side chains at a given pH.

        Henderson-Hasselbalch with the side-chain pKa values in
        :data:`sparrow.data.amino_acids.AA_PKA` (EMBOSS's, except lysine at 10.0
        rather than 10.8), treating
        K/R/H as bases and E/D/Y/C as acids. Termini are not included, so this is
        not the same quantity as :attr:`NCPR` (which counts formal charges and
        assumes full ionization).

        Calculated on first use for each ``pH`` and ``normalize``, and cached.

        Parameters
        ----------
        pH : float, optional
            pH at which to evaluate the charge, a single number. Default 7.4.
        normalize : bool, optional
            If True (default) divide by the number of titratable residues, giving
            a mean charge per titratable group. If False, return the summed charge.

        Returns
        -------
        float
            The (mean) net charge. 0.0 if there are no titratable residues.

        Raises
        ------
        sparrow.sparrow_exceptions.SparrowException
            If ``pH`` is not a single number. For the charge at several pHs, call
            this once for each.

        See Also
        --------
        isoelectric_point : The pH at which this is within 0.02 of zero.
        NCPR : Net charge per residue from formal charges.
        """
        key = utilities.cache_key("charge_at_pH", pH, normalize)
        if key not in self.__results:
            self.__results[key] = float(charge.charge_at_pH(self.__counts(), pH=pH, normalize=normalize)[0])

        return utilities.copy_of(self.__results[key])

    # .................................................................
    #
    @property
    def complexity(self):
        """
        Wootton-Federhen (SEG) compositional complexity of the sequence.

        This is the Shannon-style compositional complexity used by the classic
        SEG algorithm; higher values indicate more compositionally diverse
        sequences. Calculated on first access and cached.

        Returns
        -------
        float
            Compositional complexity of the sequence (>= 0).
        """
        if "complexity" not in self.__results:
            self.__results["complexity"] = float(composition.seg_complexity(self.__counts())[0])

        return utilities.copy_of(self.__results["complexity"])

    # .................................................................
    #
    def compute_residue_fractions(self, residue_selector):
        """
        Compute the total fraction of specified residue types in the protein sequence.

        Parameters
        ----------
        residue_selector : list
            A list of one or more residue types (amino acid codes) to query
            in the sequence, in either case. Anything that is not one of the 20
            standard amino acids is ignored.

        Returns
        -------
        float
            The sum of fractions for all specified residue types. Returns 0.0
            if none of the specified residues are found in the sequence.

        Raises
        ------
        sparrow.sparrow_exceptions.SparrowException
            If the sequence contains a non-standard residue.

        Examples
        --------
        >>> protein.compute_residue_fractions(['A', 'G'])
        0.15
        >>> protein.compute_residue_fractions(['X', 'Z'])
        0.0
        """

        # upper-cased to match the sequence; residues that are not standard amino
        # acids are ignored rather than rejected, as this method has always done
        selected = [residue.upper() for residue in residue_selector]
        residues = [residue for residue in selected if residue in encoding.RESIDUES]

        key = utilities.cache_key("compute_residue_fractions", residues)
        if key not in self.__results:
            self.__results[key] = float(composition.fraction_in_set(self.__counts(), residues)[0])

        return utilities.copy_of(self.__results[key])

    # .................................................................
    #
    def compute_kappa_x(self, group1, group2=None, window_size=6, flatten=True):
        """
        User-facing high-performance implementation for generic calculation of
        kappa_x. We use this for calculating real kappa (where group1 and
        group2 are ['E','D'] and ['R','K'], respectively but the function can
        be used to calculate arbitrary kappa-based patterning.

        NB1: kappa will return as -1 if

        1. the sequence is shorter than the window size
        2. group1 has no residues in the sequence, or group2 has none

        The function will raise an exception if the windowsize is < 2

        NB2: kappa is defined as comparing the ratio of delta with deltamax,
        where *in this implementation* deltamax refers to the delta associated
        with the most segregated sequence; e.g::

            (AAA)n-(XXX)m-(BBB)p

        Sometimes, when the charge asymmetry is VERY highly skewed, this most
        highly segregated sequence does not give the highest delta value, such
        that we can get a kappa greater than 1. This only occurs in situations
        where kappa is probably not a useful metric anyway (i.e 100x excess of
        one group residue vs. another). We recommend setting the 'flatten'
        keyword to True, which means kappa values over 1 will be flattened to 1.

        NB3: this implementation differs very slightly from the canonical
        kappa reference implementation; it adds non-contributing 'wings' of
        the windowsize onto the N- and C-termini of the sequence. This
        means residue clusters at the end contribute to the overall sequence
        patterning as much as those in the middle, and also ensures we can
        analytically determine the deltamax sequence for arbitrary
        windowsizes.

        This both addresses a (subtle) limitation of the reference
        implementation, in localCIDER, and is ~100x faster than it. As a final
        note, I (Alex) wrote that implementation, so feel comfortable
        criticising its flaws!

        NB4: If no residues are provided in group2 then the function assumes
        all residues not defined in group1 are in group2 and the function
        becomes a binary patterning function instead of a ternary patterning
        function.

        Parameters
        ----------
        group1 : str or list
            One or more valid amino acid one-letter codes defining the first
            residue set that patterning is computed for. If ``group2`` is not
            provided, patterning is computed for group1 vs. all other residues.

        group2 : str or list, optional
            If provided, defines the SECOND residue set, so patterning is
            computed for group1 vs. group2 against the background of all other
            residues. Default is None.

        window_size : int, optional
            Window size over which local sequence patterning is calculated.
            Default is 6.

        flatten : bool, optional
            If True, kappa values above 1 are flattened to 1. Default is True.

        Returns
        -------
        float
            The generalized kappa value. If ``flatten`` is True this is
            guaranteed to be between 0 and 1, or -1 if the sequence is shorter
            than the window or is missing a group. If
            ``flatten`` is False values above 1 are possible but indicate kappa
            is not a useful metric for the sequence.
        """

        for i in group1:
            if i not in amino_acids.VALID_AMINO_ACIDS:
                raise sparrow_exceptions.ProteinException(f"Amino acid {i} (in group 1) is not a standard amino acid")

        if len(group1) == 0:
            raise sparrow_exceptions.ProteinException("group1 must contain one or more amino acids")

        # make sure order is always consistent (done AFTER the loop above so an
        # empty group1 cannot leave this as a list and break the cache key below)
        group1 = "".join(sorted(group1))

        # now deal with group 2
        if group2 is None:
            group2 = ""
        else:
            for i in group2:
                if i not in amino_acids.VALID_AMINO_ACIDS:
                    raise sparrow_exceptions.ProteinException(
                        f"Amino acid {i} (in group 2) is not a standard amino acid"
                    )

            # make sure order is always consistent
            group2 = "".join(sorted(group2))

        if flatten:
            kappa_x_name = group1 + "-" + group2 + str(window_size) + "flat"
        else:
            kappa_x_name = group1 + "-" + group2 + str(window_size)

        # after set up, calculate kappa_x
        key = ("compute_kappa_x", kappa_x_name)
        if key not in self.__results:
            value = patterning.kappa_x(
                self.__encoded_sequence(), list(group1), list(group2), window_size, bool(flatten)
            )
            self.__results[key] = float(value[0])

        return utilities.copy_of(self.__results[key])

    # .................................................................
    #
    def compute_iwd(self, target_residues):
        """
        Returns the inverse weighted distance (IWD), a metric for
        residue clustering

        Parameters
        -------------
        target_residues : str or list
            One or more valid amino acid one-letter residue codes that define
            the target set for IWD clustering. This can be passed either as a
            joined string (for example ``"ILVAM"``) or as an iterable of
            residues (for example ``["I", "L", "V", "A", "M"]``).

        Returns
        --------
        float
            The IWD, which is 0 or more. It is 0 if the sequence has fewer than
            two of the target residues.

        """
        residues = encoding.normalize_residue_selector(
            target_residues,
            selector_name="target_residues",
            exception_cls=sparrow_exceptions.ProteinException,
            uppercase=True,
            require_nonempty=False,
            unique=False,
            sort_unique=False,
            return_type="list",
        )

        key = utilities.cache_key("compute_iwd", residues)
        if key not in self.__results:
            self.__results[key] = float(patterning.iwd(self.__encoded_sequence(), residues)[0])

        return utilities.copy_of(self.__results[key])

    # .................................................................
    #
    def compute_patch_fraction(
        self,
        residue_selector,
        interruption=2,
        min_target_count=4,
        adjacent_pair_pattern=None,
        min_adjacent_pair_count=0,
    ):
        """
        Returns the sequence fraction covered by residue patches.

        Parameters
        ----------
        residue_selector : str or list
            One or more amino acid one-letter residue codes defining patch hits.
        interruption : int, optional
            Maximum number of non-target residues bridged inside a candidate
            patch. Default is 2.
        min_target_count : int or None, optional
            Minimum number of target residues required for a bridged region to
            count as a patch. Default is 4. If set to ``None`` this filter is
            disabled.
        adjacent_pair_pattern : str or list, optional
            Optional adjacent residue motif that must occur in a bridged region
            (for example ``"RG"``). Default is None.
        min_adjacent_pair_count : int, optional
            Minimum number of occurrences of ``adjacent_pair_pattern`` required
            for a bridged region to count. Default is 0.

        Returns
        -------
        float
            Fraction of sequence positions covered by valid patch spans.
        """
        key = utilities.cache_key(
            "compute_patch_fraction",
            residue_selector,
            interruption,
            min_target_count,
            adjacent_pair_pattern,
            min_adjacent_pair_count,
        )
        if key not in self.__results:
            fraction = patches.patch_fraction(
                self.__encoded_sequence(),
                residue_selector=residue_selector,
                interruption=interruption,
                min_target_count=min_target_count,
                adjacent_pair_pattern=adjacent_pair_pattern,
                min_adjacent_pair_count=min_adjacent_pair_count,
            )
            self.__results[key] = float(fraction[0])

        return utilities.copy_of(self.__results[key])

    # .................................................................
    #
    def compute_SCD_x(self, group1, group2):
        """
        Function that computes the sequence charge decoration (SCD)
        parameter of Sawle and Ghosh. This is an alternative sequence
        patterning parameter which we provide here generalized such
        that it determines the patterning between any two groups of
        residues.

        Parameters
        --------------

        group1 : str or list
            Collection of amino acids to be used for defining "negatively
            charged" residues.

        group2 : str or list
            Collection of amino acids to be used for defining "positively
            charged" residues.

        Returns
        -------
        float
            The custom sequence charge decoration.

        See Also
        --------
        SCD : SCD computed with the default charge groups (E/D vs R/K).

        References
        ----------
        Sawle, L. & Ghosh, K. A theoretical method to compute sequence-dependent
        configurational properties in charged polymers and proteins. J. Chem.
        Phys. 143, 085101 (2015).
        """

        key = utilities.cache_key("compute_SCD_x", group1, group2)
        if key not in self.__results:
            self.__results[key] = float(patterning.scd(self.__encoded_sequence(), group1=group1, group2=group2)[0])

        return utilities.copy_of(self.__results[key])

    # .................................................................
    #
    def compute_SHD_custom(self, hydro_dict):
        """
        Sequence Hydropathy Decoration (SHD) using a custom hydrophobicity scale.

        SHD quantifies the patterning of hydrophobic residues along the
        sequence, as defined by Zheng et al. (2020). The hydrophobicity values
        are supplied by the caller via ``hydro_dict``.

        Parameters
        ----------
        hydro_dict : dict
            Dictionary mapping each amino acid one-letter code to a
            hydrophobicity score. Every residue present in the sequence must be
            a key in this dictionary or an exception is raised.

        Returns
        -------
        float
            The custom sequence hydropathy decoration.

        See Also
        --------
        SHD : SHD computed with the default (HPS hydropathy) scale.

        References
        ----------
        Zheng, W. et al. Hydropathy Patterning Complements Charge Patterning to
        Describe Conformational Preferences of Disordered Proteins. J. Phys.
        Chem. Lett. 11, 3408-3415 (2020).
        """

        key = utilities.cache_key("compute_SHD_custom", hydro_dict)
        if key not in self.__results:
            self.__results[key] = float(patterning.shd(self.__seq, hydropathy=hydro_dict)[0])

        return utilities.copy_of(self.__results[key])

    # .................................................................
    #
    def compute_iwd_charged_weighted(self, charge):
        """
        Charge-weighted inverse weighted distance (IWD) for one charge sign.

        Quantifies the clustering of either the positive or the negative
        residues, with each residue's contribution weighted by the local net
        charge per residue (NCPR, computed over a window of 8 with extended
        ends).

        Parameters
        ----------
        charge : {'-', '+'}
            Pass ``'-'`` to quantify clustering of negative residues, or
            ``'+'`` to quantify clustering of positive residues.

        Returns
        -------
        float
            A non-negative clustering value.

        Raises
        ------
        sparrow.sparrow_exceptions.ProteinException
            If ``charge`` is not ``'-'`` or ``'+'``.
        sparrow.sparrow_exceptions.SparrowException
            If the sequence is shorter than the window of 8 residues.
        """

        # ensure valid charge is passed
        if charge not in ["-", "+"]:
            raise sparrow_exceptions.ProteinException(
                f'Passed charge {charge} is not a valid option. Pass "-" for negative residues and "+" for positive residues.'
            )

        key = utilities.cache_key("compute_iwd_charged_weighted", charge)
        if key not in self.__results:
            self.__results[key] = float(patterning.iwd_charged_weighted(self.__encoded_sequence(), charge)[0])

        return utilities.copy_of(self.__results[key])

    # .................................................................
    #
    def compute_bivariate_iwd_charged_weighted(self):
        """
        Charge-weighted bivariate inverse weighted distance (IWD).

        Quantifies how close together blocks of opposite charge lie. The
        difference in local net charge per residue (NCPR, computed over a window
        of 8 with extended ends) between the two residues of each
        positive/negative pair is divided by their separation, and the sum over
        every pair is divided by the number of negative residues. A residue whose
        local NCPR does not have its own sign counts as 0 in the difference.

        High values mean blocks of opposite charge lying close together. The
        value is near 0 when the charges are well mixed, because the local net
        charge then cancels.

        Returns
        -------
        float
            A non-negative value; 0.0 if the sequence lacks either charge.

        Raises
        ------
        sparrow.sparrow_exceptions.SparrowException
            If the sequence is shorter than the window of 8 residues.
        """

        if "compute_bivariate_iwd_charged_weighted" not in self.__results:
            self.__results["compute_bivariate_iwd_charged_weighted"] = float(
                patterning.bivariate_iwd_charged_weighted(self.__encoded_sequence())[0]
            )

        return utilities.copy_of(self.__results["compute_bivariate_iwd_charged_weighted"])

    ## .................................................................
    ##
    def generate_phosphoisoforms(
        self, mode="all", phospho_rate=1, phosphosites=None, max_memory_GB=phospho_isoforms.DEFAULT_MAX_MEMORY_GB
    ):
        """
        Generate possible phosphoisoform sequences for the protein.

        Each candidate phosphosite is replaced with the phosphomimetic ``'E'``,
        enabling approximate calculation of charge-based sequence features in the
        presence of phosphorylated residues. See the
        :mod:`sparrow.sequence_analysis.phospho_isoforms` module for details.

        Parameters
        ----------
        mode : str, optional
            How candidate phosphosites are determined. Default is ``"all"``.

            * ``'all'`` : Treats all S/T/Y residues as potential phosphosites.
            * ``'predict'`` : Uses the PARROT-trained phosphorylation predictors
              to predict phosphosites from sequence.
            * ``'custom'`` : Uses the ``phosphosites`` argument as the phosphosite
              indices.

        phospho_rate : float, optional
            Value between 0 and 1 setting the maximum fraction of phosphosites
            that may be phosphorylated in each generated isoform. Default is 1
            (all sites may be phosphorylated).

        phosphosites : list, optional
            Custom list of phosphosite indices, used only when ``mode='custom'``.
            Default is None.

        max_memory_GB : float, optional
            The most memory the isoforms may need, in GB. The number of isoforms
            doubles with each phosphosite, so this is worked out before any are
            made, and a request for more is refused. In :func:`sparrow.batch` the
            limit is on the whole batch together. Default is 2, which is every
            combination of 22 sites for a sequence of 100 residues.

        Returns
        -------
        list
            List of phosphoisoform sequences for the selected mode, with
            phosphorylated residues replaced by ``'E'``.
        """
        # the memory limit does not change the isoforms, so it is not part of the key
        key = utilities.cache_key("generate_phosphoisoforms", mode, phospho_rate, phosphosites)
        if key not in self.__results:
            self.__results[key] = phospho_isoforms.phosphoisoforms(
                self,
                mode=mode,
                phospho_rate=phospho_rate,
                phosphosites=phosphosites,
                max_memory_GB=max_memory_GB,
            )

        return utilities.copy_of(self.__results[key])

    # .................................................................
    #
    def linear_sequence_profile(self, mode, window_size=8, end_mode="extend-ends", smooth=None):
        """
        Function that returns a vectorized representation of local composition/sequence properties, as defined
        by the passed 'mode', which acts as a selector toggle for a large set of pre-defined analyses types.

        Parameters
        ----------
        mode : str
            Selector for the type of analysis to perform:

            * ``'FCR'`` : Fraction of charged residues
            * ``'NCPR'`` : Net charge per residue
            * ``'aromatic'`` : Fraction of aromatic residues
            * ``'aliphatic'`` : Fraction of aliphatic residues
            * ``'polar'`` : Fraction of polar residues
            * ``'proline'`` : Fraction of proline residues
            * ``'positive'`` : Fraction of positive residues
            * ``'negative'`` : Fraction of negative residues
            * ``'hydrophobicity'`` : Linear hydrophobicity (Kyte-Doolittle, shifted by +4.5 to run from 0 to 9)
            * ``'seg-complexity'`` : Linear complexity
            * ``'kappa'`` : Linear charge patterning. A window with no positive or no negative residue
              has no kappa and is given as -1, as is every window if ``window_size`` is below 6.

        window_size : int
            Number of residues over which local sequence properties are calculated. A window stepsize of 1
            is always used.

        end_mode : str
            Selector that defines how ends are dealt with. Default is ``'extend-ends'``.

            * ``'extend-ends'`` : The leading/lagging track values are copied from the first and last values.
            * ``''`` : Empty string means they're ignored.
            * ``'zero-ends'`` : Leading/lagging track values are set to zero.

        smooth : int or None
            Selector which allows you to smooth the data over a windowsize. Note window
            should be an odd number of at least 5, and no larger than the number of values
            (applies a savgol_filter with a 3rd order polynomial). A ``'kappa'`` profile with any undefined (-1)
            window cannot be smoothed.

        Returns
        -------
        numpy.ndarray
            Per-position track values corresponding to the requested mode.

        Raises
        ------
        sparrow.sparrow_exceptions.SparrowException
            If an argument is not valid, the sequence is shorter than ``window_size``,
            or ``smooth`` is given for a ``'kappa'`` profile with undefined windows.
        """

        utilities.validate_keyword_option(mode, list(_LINEAR_PROFILE_MODES), "mode")

        # validated here (rather than only inside sparrow.properties.profiles) so
        # the error names the offending keyword, matching
        # linear_composition_profile / linear_property_profile
        utilities.validate_keyword_option(end_mode, list(profiles.END_MODES), "end_mode")

        # checked before the cache is read, where 8.0 and 8 are the same key
        profiles._check_arguments(window_size, end_mode, smooth)

        key = utilities.cache_key("linear_sequence_profile", mode, window_size, end_mode, smooth)
        if key not in self.__results:
            self.__results[key] = profiles.window_profile(
                self.__encoded_sequence(),
                _LINEAR_PROFILE_MODES[mode],
                window_size=window_size,
                end_mode=end_mode,
                smooth=smooth,
            )[0]

        return utilities.copy_of(self.__results[key])

    # .................................................................
    #
    def linear_composition_profile(self, composition_list, window_size=8, end_mode="extend-ends", smooth=None):
        """
        Function that returns a vectorized representation of local composition/sequence properties, as defined
        by the set of one or more residues passed in composition_list.

        Parameters
        ------------

        composition_list : list
            List where each element should be a valid amino acid, in either case.
            Anything that is not one of the 20 standard amino acids is ignored.

        window_size : int
            Number of residues over which local sequence properties are calculated. A window stepsize of 1
            is always used

        end_mode : str
            Selector that defines how ends are dealt with. Default is
            ``'extend-ends'``. Both ``'extend-ends'`` and ``'zero-ends'`` make
            the track as long as the sequence.

            * ``'extend-ends'`` : The leading/lagging track values are copied from the first and last values.
            * ``''`` : Empty string means they're ignored.
            * ``'zero-ends'`` : Leading/lagging track values are set to zero.

        smooth : int or None
            Selector which allows you to smooth the data over a windowsize. Note window
            must be an odd number (applies a savgol_filter with a 3rd order polynomial
            which requires an odd number).


        Returns
        -------
        numpy.ndarray
            Per-position local density of the residues in ``composition_list``.
        """

        utilities.validate_keyword_option(end_mode, list(profiles.END_MODES), "end_mode")

        # we upper-case the composition list to match the sequence, and sort it to
        # unify how it is saved for memoization
        try:
            composition_list = list({residue.upper() for residue in composition_list})
            composition_list.sort()

        except AttributeError:
            raise sparrow_exceptions.ProteinException(
                "Unable to sort composition_list (%s) - this should be a list" % (str(composition_list))
            )

        # checked before the cache is read, where 8.0 and 8 are the same key
        profiles._check_arguments(window_size, end_mode, smooth)

        key = utilities.cache_key("linear_composition_profile", composition_list, window_size, end_mode, smooth)
        if key not in self.__results:
            # residues that are not standard amino acids are ignored rather than
            # rejected, as compute_residue_fractions does
            residues = [residue for residue in composition_list if residue in encoding.RESIDUE_INDEX]
            self.__results[key] = profiles.fraction_profile(
                self.__encoded_sequence(),
                residues,
                window_size=window_size,
                end_mode=end_mode,
                smooth=smooth,
            )[0]

        return utilities.copy_of(self.__results[key])

    # .................................................................
    #
    def linear_property_profile(self, mode, window_size=8, end_mode="extend-ends", smooth=None):
        """
        Returns a vectorized representation of a numerical amino-acid property
        averaged over a sliding window. Each residue is mapped to a value taken
        from the AAindex1 database (see :mod:`sparrow.data.aaindex`) and the
        track reports the mean value within each ``window_size`` window.

        This is the property-based analogue of :meth:`linear_sequence_profile`
        and takes the same arguments; only ``mode`` differs, selecting an AAindex
        property instead of a built-in analysis.

        Parameters
        ----------
        mode : str
            Identifier of the AAindex property to use. This is either a slug of
            the form ``<meaning>-<first-author>-<year>`` (for example
            ``'hydropathy-kyte-1982'``) or a raw AAindex accession (for example
            ``'KYTJ820101'``). Use
            :func:`sparrow.data.aaindex.list_property_indices` to enumerate the
            500+ available indices, and see the property index reference in the
            documentation for a description of each.

        window_size : int
            Number of residues over which the local mean is calculated. A window
            stepsize of 1 is always used. Default is 8.

        end_mode : str
            Selector that defines how ends are handled. Default is
            ``'extend-ends'``.

            * ``'extend-ends'`` : leading/lagging values copied from the first
              and last window values.
            * ``''`` : ends are ignored (track is shorter than the sequence).
            * ``'zero-ends'`` : leading/lagging values set to zero.

        smooth : int or None
            Optional smoothing window. Should be an odd number of at least 5, and
            no larger than the number of values (applies a savgol_filter with a
            3rd order polynomial). Default is None.

        Returns
        -------
        numpy.ndarray
            Per-position window-averaged property values.

        Raises
        ------
        sparrow.sparrow_exceptions.ProteinException
            If the selected index has no value for a residue present in the
            sequence.
        sparrow.sparrow_exceptions.SparrowException
            If ``mode`` matches no known property identifier or accession.

        Examples
        --------
        >>> p.linear_property_profile("hydropathy-kyte-1982", window_size=9)  # doctest: +SKIP
        array([...])
        """
        from sparrow.data import aaindex

        utilities.validate_keyword_option(end_mode, list(profiles.END_MODES), "end_mode")

        # resolve the requested index (raises SparrowException if unknown)
        metadata = aaindex.property_metadata(mode)
        value_map = aaindex.property_values(mode)

        # the index must provide a value for every residue in the sequence
        missing = sorted({r for r in self.__seq if value_map.get(r) is None})
        if missing:
            raise sparrow_exceptions.ProteinException(
                "Property index '%s' (%s) has no value for residue(s) %s; "
                "cannot build a profile for this sequence." % (metadata["identifier"], metadata["accession"], missing)
            )

        # checked before the cache is read, where 8.0 and 8 are the same key
        profiles._check_arguments(window_size, end_mode, smooth)

        # memoize using the canonical identifier so equivalent modes (slug or
        # accession) share a cache entry
        key = utilities.cache_key("linear_property_profile", metadata["identifier"], window_size, end_mode, smooth)
        if key not in self.__results:
            self.__results[key] = profiles.scale_profile(
                self.__encoded_sequence(),
                value_map,
                window_size=window_size,
                end_mode=end_mode,
                smooth=smooth,
            )[0]

        return utilities.copy_of(self.__results[key])

    # .................................................................
    #
    def low_complexity_domains(self, mode="holt", **kwargs):
        """Extract low complexity domains (LCDs) from the sequence.

        Parameters
        ----------
        mode : {'holt', 'holt-permissive'}
            Which regions can be domains (both follow Gutierrez et al.).
            ``'holt'`` splits the sequence at every run of more than
            ``max_interruption`` residues not in ``residue_selector``.
            ``'holt-permissive'`` has no such limit, so ``fractional_threshold``
            alone decides how far a domain extends.
            :meth:`low_complexity_mask` explains how the domains are found.
            Default is ``'holt'``.
        **kwargs
            Passed through to the underlying extractor
            (:func:`sparrow.sequence_analysis.sequence_complexity.low_complexity_domains_holt`
            or its ``_permissive`` variant):

            ``residue_selector`` : str
                Required. One or more one-letter amino acid codes (e.g. ``'Q'`` or ``'ED'``).
            ``minimum_length`` : int, default 15
                Minimum allowed LCD length.
            ``max_interruption`` : int, default 5
                ``'holt'`` only: maximum number of consecutive residues NOT in
                ``residue_selector`` permitted inside an LCD (Gutierrez et al.
                used 17). ``'holt-permissive'`` refuses it.
            ``fractional_threshold`` : float, default 0.25
                The fraction (0-1) of the LCD's length that residues from
                ``residue_selector`` must exceed.

        Returns
        -------
        list[list]
            Each LCD represented as ``[sequence, start, end]`` where ``start`` is 0-indexed
            and ``end`` is exclusive (``sequence[start:end]`` equals the LCD substring).

        See Also
        --------
        low_complexity_mask : The same domains, as a 1 or 0 for each residue.

        Examples
        --------
        >>> p.low_complexity_domains(mode='holt', residue_selector='Q', minimum_length=10)  # doctest: +SKIP
        [['QQQQQQQQQQ', 5, 15]]
        """
        utilities.validate_keyword_option(mode, ["holt", "holt-permissive"], "mode")

        key = utilities.cache_key("low_complexity_domains", mode, kwargs)
        if key not in self.__results:
            if mode == "holt":
                self.__results[key] = sequence_complexity.low_complexity_domains_holt(self.sequence, **kwargs)
            else:
                self.__results[key] = sequence_complexity.low_complexity_domains_holt_permissive(
                    self.sequence, **kwargs
                )

        return utilities.copy_of(self.__results[key])

    # .................................................................
    #
    def low_complexity_mask(self, mode="holt", **kwargs):
        """Mark each residue as inside a low-complexity domain (1) or not (0).

        The mask is :meth:`low_complexity_domains` as one value per residue:
        called with the same arguments, a residue is 1 if it lies inside one of
        the domains that method returns and 0 otherwise, so ``mask[start:end]``
        is all ones for each ``[subsequence, start, end]`` domain. Like the
        domains, it comes from the sequence's composition alone, with no
        network involved.

        A low-complexity domain (LCD) is a region rich in the residues in
        ``residue_selector``, the chosen residues. A region is a candidate if
        it starts and ends at a chosen residue, and it passes if it is at least
        ``minimum_length`` residues long and its chosen residues make up more
        than ``fractional_threshold`` of its length. The domains are found by
        a search:

        1. From the first chosen residue, the candidates are the regions from
           it to each later chosen residue.
        2. The longest candidate that passes is a domain, and the search starts
           again from the first chosen residue after it. If no candidate
           passes, the search starts again from the next chosen residue.

        The two modes, which follow Gutierrez et al. (from the Holt lab, hence
        the names), differ in where the search runs. ``'holt'`` splits the
        sequence into stretches at every run of more than ``max_interruption``
        other residues and searches each stretch on its own, so no domain
        holds such a run. ``'holt-permissive'`` searches the whole sequence at
        once, so a run of other residues of any length can sit inside a
        domain, and ``fractional_threshold`` alone decides how far a domain
        extends.

        Either way a domain starts and ends at a chosen residue and holds at
        least two of them, and the other residues inside it are marked 1 too.

        Parameters
        ----------
        mode : {'holt', 'holt-permissive'}
            ``'holt'`` ends a domain at every run of more than
            ``max_interruption`` other residues; ``'holt-permissive'`` has no
            such limit. Default is ``'holt'``.
        **kwargs
            What defines a domain, passed through to
            :func:`~sparrow.sequence_analysis.sequence_complexity.low_complexity_domains_holt`
            (or :func:`~sparrow.sequence_analysis.sequence_complexity.low_complexity_domains_holt_permissive`):

            ``residue_selector`` : str
                The chosen residues, as one-letter codes, such as ``'Q'`` or
                ``'ED'``. Required.
            ``minimum_length`` : int, default 15
                The shortest domain, in residues.
            ``max_interruption`` : int, default 5
                ``'holt'`` only: the longest run of other residues allowed
                inside a domain. Gutierrez et al. used 17. ``'holt-permissive'``
                refuses it.
            ``fractional_threshold`` : float, default 0.25
                The fraction of a domain's length that its chosen residues must
                exceed.

        Returns
        -------
        list of int
            One value per residue, in sequence order: 1 for a residue inside a
            low-complexity domain and 0 for one outside.

        Raises
        ------
        sparrow.sparrow_exceptions.SparrowException
            If ``mode`` is neither ``'holt'`` nor ``'holt-permissive'``, or if
            ``max_interruption`` is given in ``'holt-permissive'`` mode.

        See Also
        --------
        low_complexity_domains : The domains themselves, as ``[subsequence, start, end]``.

        References
        ----------
        Gutierrez JI, et al. SWI/SNF senses carbon starvation with a
        pH-sensitive low-complexity sequence. eLife. 2022;11:e70344.

        Examples
        --------
        The A between the Qs is inside the domain, so it is marked too:

        >>> from sparrow import Protein
        >>> Protein("SSQQAQQQSS").low_complexity_mask(residue_selector="Q", minimum_length=5)
        [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
        """
        key = utilities.cache_key("low_complexity_mask", mode, kwargs)
        if key not in self.__results:
            # low_complexity_domains checks the mode, and caches the domains
            domains = self.low_complexity_domains(mode=mode, **kwargs)

            mask = [0] * len(self.sequence)
            for _subsequence, start, end in domains:
                mask[start:end] = [1] * (end - start)
            self.__results[key] = mask

        return utilities.copy_of(self.__results[key])

    def plaac_prion_like_domains(self, simple=True, **kwargs):
        """Extract prion-like domains (PLDs) from the sequence using the PLAAC algorithm.

        NB: We have re-implemented the PLAAC algorithm in pure Python, and this function
        provides a convenient wrapper for running PLAAC on the sequence. PLEASE CITE the
        original PLAAC paper (Lancaster et al. 2014) if you use this function in your work.

        Parameters
        ----------
        simple : bool, default True
            If True, returns a simplified output format (list of [sequence, start, end] for each PLD).
            If False, returns the full PLAAC output including scores and other metadata for each PLD.

        **kwargs
            Passed through to
            :func:`sparrow.sequence_analysis.plaac.plaac.score_sequence`.
            Common options:

            alpha : float, default 1.0
                Mixing weight for S. cerevisiae vs. custom background frequencies.
                ``1.0`` uses pure S. cerevisiae background; ``0.0`` uses only the
                frequencies supplied via *bg_freqs*. NOTE: because the default is
                ``1.0``, supplying *bg_freqs* without also lowering ``alpha``
                raises a ``ValueError`` - the custom background would otherwise be
                silently ignored.

            core_length : int, default 60
                Minimum contiguous prion-like domain length. A shorter
                prion-like run is not returned.

            window_fi : int, default 41
                Window size for FoldIndex disorder smoothing.

            window_papa : int, default 41
                Window size for PAPA propensity smoothing.

            adjust_prolines : bool, default True
                Apply PAPA proline-adjustment (skip PP / PXP repeats).

            bg_freqs : dict[str, float], optional
                Background amino-acid frequency dictionary. Keys are one-letter
                amino acid codes (e.g. ``"A"``, ``"N"``, ``"Q"``), values are
                the corresponding frequencies.  Only the 20 standard residues
                (``A C D E F G H I K L M N P Q R S T V W Y``) should be
                provided. A missing residue counts as 0.0, which is allowed only
                with ``alpha`` above 0.

                Example::

                    bg_freqs={"A": 0.05, "N": 0.04, "Q": 0.04, ...}

                Defaults to S. cerevisiae proteome frequencies when ``None``.

            fg_freqs : dict[str, float], optional
                Foreground (prion-like) amino-acid frequency dictionary, same
                format as *bg_freqs*, but all 20 residues are needed, each above
                0. Defaults to the Alberti et al. 28-domain S. cerevisiae prion
                frequencies when ``None``.

        Returns
        -------
        list[list] or PLAAC result object
            If ``simple`` is True, a list where each PLD is ``[sequence, start, end]``
            with ``start`` 0-indexed and ``end`` exclusive (``sequence[start:end]``
            equals the PLD substring). If ``simple`` is False, the full PLAAC result
            object (scores and per-region metadata).

        Raises
        ------
        ValueError
            If the sequence is empty, or if ``bg_freqs`` is supplied while
            ``alpha`` is left at its default of 1.0 (see ``alpha`` above).
        sparrow.sparrow_exceptions.SparrowException
            If ``alpha`` is outside 0 to 1, a length or window is not a whole
            number from 1, or the frequencies cannot be used to score every
            residue.

        Examples
        --------
        >>> [[start, end] for _, start, end in Protein("MFKSGNQNN" * 20).plaac_prion_like_domains()]
        [[0, 180]]

        >>> # a custom background requires alpha < 1.0
        >>> p.plaac_prion_like_domains(alpha=0.0, bg_freqs=my_freqs)  # doctest: +SKIP
        """
        # the full result is cached, so the simple and full forms share one PLAAC run
        key = utilities.cache_key("plaac_prion_like_domains", kwargs)
        if key not in self.__results:
            self.__results[key] = plaac_score_sequence(self.sequence, **kwargs)
        result = self.__results[key]

        if simple:
            return [[r.prd_seq, r.prd_start - 1, r.prd_end] for r in result.prd_regions]

        return utilities.copy_of(result)

    def show_sequence(
        self,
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

        blocksize : int
            Defines how big blocks of residues are. Default=10. If set to -1 uses length of the sequence (i.e. no spaces
            are inserted). A line always holds at least one block, so a newline smaller than blocksize gives lines of
            blocksize residues.

        newline : int
            Defines how many residues are shown before a newline is printed. Default is 50. If set to -1 uses the length of
            the sequence (i.e. everything is rendered on one line).

        fontsize : int
            Fontsize used. Default is 14

        font_family : str
            Which font family (from HTML fonts) is used. Using a non-monospace font makes no sense as columns will be
            unaligned. Default is Courier.

        colors : dict, optional
            Dictionary that allows overiding of default color scheme. Should be of format key-value as 'residue'-'color' where
            residue is a residue in the string and color is a valid HTML color (which can be a Hexcode, standard HTML color name).
            Note that this also lets you define colors for non-standard amino acids should these be useful. Default is None
            (no overrides). Note also that the standard amino acid colorings are defined at sparrow.data.amino_acids.AA_COLOR

        header : str
            If provided, a string giving a FASTA-style header (include the leading caret yourself). It is written as it
            is, so it cannot hold HTML of its own. Default None.

        bold_positions : list, optional
            List of positions (indexing from 1 onwards) which will be bolded. Useful for highlighting specific regions. Note that this
            defines individual residues so (for example) to bold residues 10 to 15 would require bold_positions=[10,11,12,13,14,15].
            Default is None (nothing bolded by position).

        bold_residues : list, optional
            List of residue types that can be bolded. Useful for highlighting specific residue groups. Default is None
            (nothing bolded by residue type).

        opaque_positions : list, optional
            List of positions (indexing from 1 onwards) which will be greyed out. Useful for de-emphasizing specific regions.
            Note that this defines individual residues so (for example) to grey out residues 10 to 15 would require
            opaque_positions=[10,11,12,13,14,15]. Default is None (nothing greyed out).

        return_raw_string : bool
            If set to true, the function returns the actual raw HTML string, as opposed to an in-notebook rendering.
            Default is False

        warnings : bool
            If set to True, will print warnings if an invalid amino acid is encountered, or if bold_positions or
            opaque_positions has any that are not in the sequence. Default is True.

        Returns
        ----------
        None or str
            If return_raw_string is set to True then an HTML-compatible string is returned.

        Raises
        -------
        sparrow.sparrow_exceptions.SparrowException
            Raises a sparrow exception if invalid input is provided (within reason).

        """

        r_val = sequence_visuals.show_sequence(
            self.sequence,
            blocksize=blocksize,
            newline=newline,
            fontsize=fontsize,
            font_family=font_family,
            colors=colors,
            header=header,
            bold_positions=bold_positions,
            bold_residues=bold_residues,
            opaque_positions=opaque_positions,
            return_raw_string=return_raw_string,
            warnings=warnings,
        )

        if return_raw_string:
            return r_val

    @property
    def plugin(self):
        """
        Access to sparrow's sequence-analysis plugins.

        The manager is created on first access and cached.

        Returns
        -------
        sparrow.sequence_analysis.plugins.PluginManager
            Object providing programmatic access to the plugins implemented in
            sparrow.
        """
        if self.__plugin_object is None:
            from sparrow.sequence_analysis.plugins import PluginManager  # local import

            self.__plugin_object = PluginManager(self)
        return self.__plugin_object

    @property
    def nardini(self):
        """
        Access to NARDINI / NARDINI+ analysis for this sequence.

        NARDINI asks whether the residues in an IDR are arranged non-randomly, by
        comparing the sequence with every way its own residues could be shuffled.
        NARDINI+ adds a block of compositional features scored against a reference set of IDRs, and the
        GIN resource groups the human IDRome into 30 clusters of shared molecular
        grammar that a sequence can be matched to.

        The accessor is created on first access and cached, and each result is
        memoized per unique set of options.

        ``vector()``, ``patterning()`` and ``composition()`` return labelled NumPy
        containers (:class:`~sparrow.nardini.table.FeatureVector`), not pandas
        objects. ``gin_cluster()`` returns a dict and ``gin_report()`` a string.

        Returns
        -------
        sparrow.nardini.protein_interface.ProteinNardini
            Object providing ``vector()``, ``patterning()``, ``composition()``,
            ``gin_cluster()`` and ``gin_report()``.

        Examples
        --------
        >>> p = Protein("MENDPRVRKFASDGAQWAIKWQKK")     # doctest: +SKIP
        >>> p.nardini.vector()["Frac K+R"]              # doctest: +SKIP
        >>> p.nardini.patterning()["pol-neg"]           # doctest: +SKIP
        >>> p.nardini.gin_cluster()                     # doctest: +SKIP

        Notes
        -----
        Compositional z-scores need a reference IDR set; these methods default to
        the published human IDRome background bundled with sparrow. The patterning
        features never use it. See :mod:`sparrow.nardini` for the full API and
        :mod:`sparrow.nardini.gin` for when a GIN label should not be trusted.
        """
        if self.__nardini_object is None:
            from sparrow.nardini.protein_interface import ProteinNardini

            self.__nardini_object = ProteinNardini(self)
        return self.__nardini_object

    @property
    def visualize(self):
        """
        Plots of this protein along its length, drawn from its own analyses.

        Name any of the protein's per-residue analyses - as :func:`sparrow.batch`
        names them, such as ``'predictor.disorder'`` or
        ``{'linear_sequence_profile': {'mode': 'NCPR'}}`` - and give values,
        sites and domains of your own, and ``show_protein`` draws each as a
        track along the protein, residue 1 on the left, while
        ``save_protein`` draws and saves the figure. The accessor is created
        on first access and cached, and each analysis is computed and cached
        by the protein, as when you call it yourself.

        Returns
        -------
        sparrow.visualize.protein_visualizer.ProteinVisualizer
            Object providing ``show_protein()``, ``save_protein()``,
            ``visual_protein()`` and ``available_analyses()``.

        Examples
        --------
        >>> p = Protein("MENDPRVRKFASDGAQWAIKWQKK")                        # doctest: +SKIP
        >>> figure, axes = p.visualize.show_protein(                       # doctest: +SKIP
        ...     ["predictor.disorder", {"linear_sequence_profile": {"mode": "NCPR"}}],
        ...     sites={"Phosphosites": [12]},
        ...     domains={"Motif": [(5, 10, "M1")]},
        ... )
        >>> p.visualize.save_protein("protein.pdf", ["predictor.disorder"])  # doctest: +SKIP
        """
        if self.__visualizer_object is None:
            from sparrow.visualize.protein_visualizer import ProteinVisualizer

            self.__visualizer_object = ProteinVisualizer(self)
        return self.__visualizer_object

    @property
    def predictor(self):
        """
        Access to sparrow's sequence-based (PARROT/ALBATROSS) predictors.

        The predictor object is created on first access and cached, and each
        underlying network is loaded lazily on its first use.

        Currently available predictors include:

            * disorder, disorder_domains, binary_disorder : per-residue disorder, and the IDRs
            * pLDDT, pLDDT2 : per-residue AlphaFold2 confidence (metapredict's, sparrow's own)
            * dssp_helicity, dssp_extended, dssp_coil : per-residue secondary structure
            * serine_phosphorylation, threonine_phosphorylation, tyrosine_phosphorylation
            * nuclear_export_signal, nuclear_import_signal
            * transactivation_domains
            * transmembrane_regions
            * mitochondrial_targeting_sequence
            * pscore : phase-separation propensity
            * radius_of_gyration, end_to_end_distance, asphericity, prefactor,
              scaling_exponent : polymer dimensions, from the ALBATROSS networks

        Returns
        -------
        sparrow.predictors.Predictor
            Object providing programmatic access to the predictors.
        """
        if self.__predictor_object is None:
            from sparrow.predictors import Predictor  # local import

            self.__predictor_object = Predictor(self)
        return self.__predictor_object

    @property
    def polymeric(self):
        """
        Access to predicted polymer properties for the sequence.

        Many of these properties are only meaningful if the sequence behaves as
        an intrinsically disordered or unfolded polypeptide. The object is
        created on first access and cached.

        Returns
        -------
        sparrow.polymer.Polymeric
            Object providing programmatic access to the predicted polymer
            properties.
        """
        if self.__polymeric_object is None:
            from sparrow.polymer import Polymeric  # local import

            self.__polymeric_object = Polymeric(self)
        return self.__polymeric_object

    @property
    def elms(self):
        """Eukaryotic Linear Motif (ELM) annotations found in the sequence.

        Each hit records the regex that matched, the ELM identifier and
        functional-site name, the description and probability from the ELM
        database, the start/end positions (0-indexed, end exclusive), and the
        matched subsequence. Calculated on first access and cached.

        Note this returns a **set**, so the annotations are unordered. Set
        operations on the results of two proteins are how
        :func:`sparrow.sequence_analysis.elm.compute_lost_elms` and friends
        determine which motifs a mutation destroys or creates.

        Returns
        -------
        set of sparrow.sequence_analysis.elm.ELM
            All ELM annotations detected in the sequence.

        """
        if "elms" not in self.__results:
            self.__results["elms"] = elm.find_all_elms(self.sequence)
        return utilities.copy_of(self.__results["elms"])

    @property
    def sequence(self):
        """Returns a string representation of the protein sequence.

        Returns
        -------
        str
            The protein sequence.
        """
        return self.__seq

    def __len__(self):
        """Returns the length of the protein sequence.

        Returns
        -------
        int
            The length of the protein sequence.
        """
        return len(self.__seq)

    def __repr__(self):
        """Return a concise developer representation showing length and prefix.

        Returns
        -------
        str
            A short string of the form ``Protein|L = <length>|<first 5 residues>...``.
        """
        s = self.__seq[0:5]
        if len(s) < 5:
            s = s + "." * (5 - len(s))
        return f"Protein|L = {len(self)}|{s}..."
