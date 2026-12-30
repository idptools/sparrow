# Changelog

All notable changes to SPARROW are documented here.

## Unreleased

### Fixed — bugs found in a review of the whole codebase

The review covered every module, with most of the attention on the null models, which had been tested the least. Each fix to the code has a test that fails without it.

**Results that change**

* **DSSP: a region of exactly the minimum length now counts, as documented.** It used to need one residue more. This changes the default classes, `dssp_extended()` most of all: over 290 yeast proteins, residues called extended go from 4,110 to 5,980, helical from 45,055 to 45,770 and coil from 54,941 to 55,626. `dssp_coil()` no longer drops coils of a single residue. The probabilities are unchanged.
* **Phosphosites: the window around each S, T or Y is now the full ±4 residues.** The last residue of the window was left out, so a site was missed if only that residue was over the threshold. Over the same 290 proteins, serine sites go from 275 to 292, threonine from 1,658 to 1,679 and tyrosine from 1,348 to 1,424, and p53 gains S366. `generate_phosphoisoforms` can return more isoforms as a result. The raw values are unchanged.
* **Molecular weight: leucine was 1 Da too light** (130.2 rather than 131.2 g/mol), so weights rise by 1 Da for every leucine in the sequence.
* **`patterning_percentile` counted too few ties.** A shuffle with exactly the sequence's asymmetry should count as no blockier than it, but could come out a hair above it from rounding and be missed. The percentile could be far too low for a group with only a few residues in the sequence.
* **PLAAC: only runs of at least `core_length` residues are prion-like domains**, as in PLAAC itself. `plaac_prion_like_domains()` and `prd_regions` used to return shorter runs too, so MOT3 gave a second domain that PLAAC does not. A core can also move by a few residues where two windows score almost the same.
* **`BlockShuffle` keeps every pair of neighbours together equally often, whatever the length and block sizes.** When the blocks were not all the same size, some pairs were cut apart more often than others: with 31 residues and `k=10`, pairs 1-2, 11-12 and 21-22 were kept in 67% of nulls and every other pair in 90%. Every pair is now kept in 87%. The nulls a seed gives have changed, for every `k`.
* **`MarkovBackground` gives the same nulls every time for the same seed.** The eigenvectors it needs were found from a random start, so with a small background, or a very short sequence, the same seed could give different nulls. They now always come from the same start. The nulls from the yeast proteome are the same as before for every sequence tested. Finding the chain is up to twice as quick at order 2, and at order 3 takes from about the same to 1.5 times as long.
* **Block sizes are always split as evenly as they can be.** With several sizes, `plan_blocks` could miss the most even mix, and it took a very long time with many sizes.
* **NARDINI:** a background feature whose standard deviation is only rounding error is treated as constant, with a z-score of 0, rather than giving a z-score of around 1e15. `backend="iwd"`, which has no window, no longer refuses sequences shorter than `blob_size`.
* **AAindex:** 115 descriptions and journal references no longer end in a stray letter from the next field.

**Things that failed, or gave the wrong thing without saying so**

* `build_background` skips the sequences in a FASTA file that have non-standard residues, as documented, rather than refusing the whole file.
* `nardini_proteins` returns a dict with your own keys rather than turning them into strings, so `1` and `"1"` stay apart. With `on_error="skip"` it only ever skips sequences: a mistaken option used to skip every one of them, and now raises.
* `Protein.nardini.vector`, `load_gin_reference` and `load_reference_background` return copies, so changing one no longer changes later results.
* GIN assignment and `compare_gin_references` refuse vectors and centroids made with a different `typeset`, `blob_size` or `min_fraction`. Results and references now record these as `settings`. Plain arrays, and references saved before this, do not have them, so they are not checked. `assign_gin_clusters` also refuses vectors that contain NaN, and now accepts clusters built from patterning features alone.
* A `Protein` can be pickled and deep-copied after its `.plugin` has been used, which used to recurse for ever. If a package that the plugins need is not installed, the error names it, rather than saying there are no plugins.
* A `SequenceTrack` added to several proteins writes each protein's own sequence, rather than the last one's under all of them.
* `phosphoisoforms` with a `phospho_rate` below 1 makes only the isoforms it returns, rather than all 2^n first, which never finished for a protein with many sites. 100 sites at a rate of 0.29 now allows 29 at once, not 28.
* `show_sequence` greys out the non-standard residues in `opaque_positions` too, and `display_msa(html=True)` no longer warns about every gap.
* `compute_residue_fractions` and `linear_composition_profile` accept residues in lower case, which used to count as 0.
* The warning from `KmerBackground` that blocks were split counts each block once. It could say that 35 of 15 blocks were.
* `sparrow.batch` no longer slows down with the square of the number of sequences when it makes predictions.

**Clearer errors**

* The networks refuse an empty or non-standard sequence before running, and name it: `sparrow.batch` and `batch_predict` by its key, or its position in a list. The error, `InvalidSequenceException`, is a `SparrowException` and also a `ValueError`, which some of them used to be. `batch_predict` also refuses a mix of `Protein` objects and strings for every network.
* `sparrow.batch` checks the options of `low_complexity_domains`, `low_complexity_mask` and `plaac_prion_like_domains` before it computes anything, and `compute_iwd_charged_weighted` needs its `charge`.
* PLAAC checks its settings and frequencies. An `alpha` outside 0 to 1 used to become 1 without a word.
* `charge_at_pH` refuses anything but a single pH, `patterning_percentile` a `count` that is not a whole number of at least 1, and the linear profiles a window that is not a whole number, even if that profile is already cached. Smoothing a kappa profile raises if any window has no kappa, since the -1 that marks it used to be averaged in. `compute_residue_fractions` always raises for a sequence with a non-standard residue.
* A null model given a `Protein`, or something that is not a set of sequences, as its background says so. `MarkovBackground` explains when a background is too small to have any chain that a sequence could be drawn from.

**Docs**

* `compute_bivariate_iwd_charged_weighted` was described the wrong way round. It is high when blocks of opposite charge lie close together, and near 0 when the charges are well mixed. The values are unchanged.
* The mean hydrophobicity is on the Kyte-Doolittle scale shifted by +4.5, SHD depends on where along the sequence residues are, and the isoelectric point is where the charge is within 0.02 of zero. The docs now say so.
* The raw PScore can be negative. `batch_predict`'s `"rg"` and `"re"` are not the networks that `Protein.predictor` uses by default; `"scaled_rg"` and `"scaled_re"` are.
* The NARDINI guide says when scrambles and the exact null differ: for sequences of about 15 residues or fewer, and ones made almost entirely of one or two residues.
* The null model docs give the size of a small error in short sequences: runs of one residue are too rare, by 7-20% in sequences of about 20 residues with `KmerBackground(k=3)`, and 1-4% with `MarkovBackground`. Their recipe for a percentile now allows for ties that rounding would hide.
* The null models notebook and the walk-through notebook were re-run.

### Fixed — differences between one protein and a batch

A second review compared every value computed for one protein and for a batch. The values already agreed. These fixes are to how a batch repeats work, checks what it is given and reports errors.

**Results that change**

* **`sparrow.properties.kappa_x` now caps values at 1 by default**, as `Protein.compute_kappa_x` always has. Values above 1 come only from very skewed compositions. Use `flatten=False` for the uncapped values.
* A NARDINI result that a `Protein` already has is kept by `sparrow.batch` and `nardini_proteins`, as predictions are. It used to be computed again, so with scrambles and no seed a value you had already read could change.

**Work that was repeated**

* `sparrow.batch` scrambles each sequence once when asked for `nardini.vector` or `nardini.gin_cluster` along with `nardini.patterning`, rather than twice.
* `generate_phosphoisoforms` with `mode="predict"` makes its three predictions for the whole batch at once, rather than loading three networks for every protein.

**Checks and errors**

* **`generate_phosphoisoforms` no longer runs the computer out of memory.** The number of isoforms doubles with each site, so a sequence with 36 S, T and Y residues has 69 billion. The memory they need is now worked out before any are made, and more than `max_memory_GB` (2 by default, about 22 sites in 100 residues) is an error that says what to do instead. In `sparrow.batch` the limit is on the whole batch together. This means a full set for 23 sites or more now has to be asked for with a higher limit.
* `sparrow.batch` checks the values of the DSSP, phosphorylation and NARDINI arguments before it computes anything. A mistake such as `mode="clas"` used to be found only when the value was read. Everything cheap is now computed before the networks and scrambles run, so a mistake there does not cost the time they take.
* Phosphosites need at least 9 residues, so `sparrow.batch` now refuses them for a batch with a shorter sequence, and names it. It used to fail only when they were read. The raw values have no such limit.
* An error from `sparrow.batch` always names the sequence by its key, or its position in a list. It used to give only a position for the scalar properties, and nothing for values computed one protein at a time.
* A prediction for one protein raises `InvalidSequenceException` for an empty or non-standard sequence, as a batch does, so `except SparrowException` catches both. It is still a `ValueError`.
* `sparrow.batch` takes any `batch_size` from 1 up. metapredict takes only powers of two from 32 up, so 16 used to fail after the networks had run; it is now given the next size up that it takes. sparrow now needs metapredict 3.1.1 or newer, the first version whose batch functions take a batch size.
* `batch_predict` gives each copy of a repeated sequence its own array, so changing one no longer changes the other.

### Fixed — problems found in a review of the plots and sequence displays

Each fix has a test that fails without it.

**Plots that showed the wrong thing, or left something out**

* **Large and small values are labelled in full.** The y-axis of a track of values such as 2,000,000 or 0.00002 was labelled 2, because the power of ten matplotlib writes beside the axis was cut off.
* **A kappa profile has a gap where kappa is undefined.** A window without both charges was drawn as a kappa of -1. The axis now always runs from 0 to 1.
* **A value with NaN either side of it is drawn as a dot.** A line needs two points, so it used to be left out.
* **Values outside `y_limits` are warned of**, with how many there are. They used to be cut off without a word.
* **Heatmaps show every residue of a long protein.** Where residues were narrower than the dots of a PNG, some were not drawn at all: about 60% of them for 5,000 residues. Each dot is now an average of the residues it covers, whatever resolution the figure is saved at.
* **Highlights are pale in EPS and PostScript files too.** Neither can hold anything partly transparent, so highlights came out in their full color, solid red by default. `save_figure` now draws them in the color they look on white.
* **The same analysis drawn twice says which is which.** Two NCPR profiles with different windows were both labelled NCPR. The arguments that differ are now written under the label.

**Labels and lines**

* **The labels of nearby sites go on rows** rather than being written over one another, and no label is cut off at the edge of the figure or runs into the next track. A track is drawn taller than it was made if its labels need it, so some figures are slightly taller than before.
* The names of a heatmap's rows no longer overlap in larger fonts, and residue numbers no longer run together in narrow figures.
* Lines at the very edge of a track, such as a disorder of 1 or the end of a domain at the last residue, are drawn at their full width rather than half of it.
* **A figure looks the same whatever your own matplotlib settings.** With `dark_background`, for example, it was black lines on black.

**Sequences and alignments**

* `display_msa` lines the sequences up however long their names are, where a name over 10 characters used to push its sequence along. `html=True` shows an alignment, with names and 50 columns to a line, rather than one sequence after another.
* `show_sequence` counts its blocks from the start of each line, so they line up when `newline` is not a multiple of `blocksize`. It warns of positions that are not in the sequence, and a header such as `>P1 <human>` is shown in full.

**Smaller things**

* A track keeps its own copy of the values it is given, so changing the track no longer changes your array.
* Several wrong inputs, such as a number where a list is needed, gave whatever error Python happened to raise. They now give a `SparrowException` that says what was expected.

### Fixed — PLAAC, checked against the original program

The port was run against the original Java program (https://github.com/whitehead/plaac, just after version 1.1.0) on 5,880 yeast proteins, short fragments, and other settings. Every score and every prion-like domain is the same, apart from rounding in the last decimal. *Differences from the original PLAAC*, in the power-user guide to annotations, lists everything that differs on purpose. Each fix has a test, and a table from the original program is now one of the tests.

**Bugs in the original that the port had copied**

* **The mean charge had the wrong sign.** `fi_mean_charge`, and `mean_charge` and `charge` in `disorder`, counted D and E as +1 and K and R as -1. They now have the usual signs. FoldIndex is unchanged, since it uses the size of the charge.
* **FoldIndex never found disorder in a protein of 40 residues or fewer with an even number of residues.** `fi_num_disordered` and `fi_max_run` were always 0 for them.
* **Where several windows have the same highest score, the first is used.** Rounding error used to decide, so `llr_start` and `core_start` could differ between computers. No scores change.
* A protein with no prion-like domain has a `prd_score` of NaN rather than 0, and one with no PAPA window has a `papa_seq` of `"-"` rather than its first 20 residues.
* `prd_start_seq` and `prd_end_seq` no longer run past the ends of a domain shorter than 15 residues.
* `highest_scoring_subseq`, which could miss the best stretch when the shortest and longest lengths differed, is replaced by `highest_scoring_window`, for one length. PLAAC only ever uses one.

**The command line**

* The `PRDcount`, `PRDall` and `PRDothers` columns were missing.
* A protein with no Q or N has an `MW` of 0, where it said NaN. Missing values are written `NaN`, as the original writes them, not `nan`.
* A sequence name with tabs in it takes up one column, and can be used in the list for `-p`. An entry with no sequence is left out with `-p` too, rather than stopping the program.

### Added — demo notebooks for all of sparrow

`demos/` now has a notebook for each part of sparrow, and `demos/README.md` lists them. `sparrow_tour.ipynb` covers a little of everything, and new notebooks go through the sequence parameters, the predictors, the polymer models, domains and motifs, and working with whole proteomes. `demo.ipynb` and `demo2.ipynb` in `demos/protein_visualization/`, which no longer ran, are rewritten: the first makes every kind of track by hand, and the second goes from a sequence to its IDRs to a figure. `protein_viz_1.ipynb` and `protein_viz_2.ipynb` are run again with the fixes to the plots above.

### Documentation — the docs describe sparrow as it is

The docs no longer cover earlier versions of sparrow: what functions used to be called, the modules and Cython code that were removed, or how to move from them. This changelog is the one place that does, so it is no longer a page of the docs.

### Fixed — problems found while checking the docs

* `window_profile` can profile SHD. `sparrow.properties.patterning.shd` now takes an encoded batch, as every other property does. The values are unchanged.
* `gin_report` and `ranked_clusters` refuse a number of clusters that is negative or not a whole number. `n_alternatives=-3` used to list 27.
* **`generate_phosphoisoforms(mode="predict")` checks its options before it runs the networks**, and `sparrow.batch` checks them before it computes anything. A `max_memory_GB` that is not a number above 0 is refused; NaN used to turn the limit off.
* **An error in `sparrow.batch` always names the sequence.** It used to do so only for a `SparrowException`, and PLAAC, for one, raises a `ValueError`. The error keeps its type, so a value fails in a batch as it does for one protein.
* `nardini_vectors` suggests `null_method` for a misspelling of it.
* `torch`, `packaging` and `urllib3` are listed as dependencies, since sparrow imports them itself. Its other dependencies already brought them, so nothing more is installed.

### Documentation — every page read through and checked

Every page, README and docstring was read against the code, many of the numbers in them were measured again, and every Python example was run.

* **The NARDINI guide is now four pages**, since one had grown too long to find anything in: [scoring a set of sequences](https://idptools-sparrow.readthedocs.io/en/latest/power_user/nardini.html), how patterning is scored (`backend` and `null_method`), GIN clusters, and what each of the 90 features is. The README's NARDINI section is shorter, and points to them.
* **Speeds are as measured on an eight-core desktop computer**, and several old claims were too generous. The exact NARDINI null takes about 6 ms per IDR, so a 25,000-IDR proteome takes three minutes on one core, or thirty seconds on eight. With scrambles, sparrow is tens of times faster than the original `nardini`. How much the networks gain from a batch depends a lot on the computer and the sequences: on that desktop's CPU, about three times for 1,000 human IDRs, and little for full-length proteins.
* **The phosphorylation methods call every S, T or Y within four residues of a position with a probability of at least 0.6**, so a site can be called although its own probability is lower. The docs did not say so.
* **Errors:** the docs said that every error sparrow raises is a `SparrowException`. Nearly all are, but a few functions, PLAAC's among them, raise Python's own `ValueError`, `KeyError` or `TypeError`.
* The small errors in the null models' short sequences, and how much Q and N each part of a null has, were measured again, and the figures updated.
* `Protein.polymeric.empirical_nu` and `empirical_radius_of_gyration` are computed each time, not cached, as the docs said every value was.
* Installation says how to get PARROT 2, which only `predictor.pLDDT2()` needs, and that a dependency of sparrow's, metapredict, has a C extension, although sparrow itself does not.
* Several citations are corrected or completed, including GIN's, which is Ruff et al., *Cell* 189, 323-342.e17 (2026).

### Added — a check for another package called `sparrow`

An old copy of sparrow, installed under its old name, and the unrelated `sparrow` on PyPI both use the same folder as `idptools-sparrow`, so with two installed Python could run the wrong one without saying so.

* Installing sparrow from source or GitHub with `pip` stops before anything is installed if it finds either of them, and says how to remove it.
* `import sparrow` gives a `SparrowWarning` if either of them is installed. This is what covers `uv`, which builds packages without access to the environment they are for, so cannot check first. An editable install with `uv` over an old sparrow is not caught, because the old one is still what gets imported.
* The test suite fails if the installed sparrow is a different version from the one being tested.

### Analytical permutation moments for NARDINI and ordinary IWD

The `nardini` and `iwd` backends can now z-score a sequence against the exact mean and variance over every arrangement of its residues, rather than a gamma distribution fitted to random scrambles. The raw values are unchanged. The exact method needs no scrambles and no seed, takes a few milliseconds per IDR, and is the new default, so **default patterning z-scores change slightly**: against 10,000 scrambles, by 0.016 (RMS) over 240 human IDRs, one of which changed GIN cluster.

* `null_method` selects between them, in `nardini_vectors`, `nardini_proteins` and every `Protein.nardini` method that uses the patterning half: `"analytical"` (the default) or `"scramble"`.
* **To reproduce earlier numbers, add `null_method="scramble"`.** Scrambles have to be asked for by name, so `num_scrambles` without it is now an error rather than a silent change of method. A call that passes only a `seed` still runs, but now returns the exact z-scores, which do not use it.
* There is a set of GIN centroids for each method, named after it: `analytical`, which is new, and `scramble`. GIN assignment uses the one that matches the vectors unless told otherwise. `compare_gin_references` chooses in the same way. Assigning vectors to the other method's centroids raises an error that names the right one.
* The NARDINI guide, the `Protein.nardini` page, the README and the docstrings now explain `backend` and `null_method` together: what each one chooses, which combinations work with GIN, and that a pair feature such as `pos-neg` means something different with `'iwd'`, which pools the two types.
* A plain array of z-scores does not record how it was computed, so `assign_gin_clusters` warns if it is given one without a `reference`, and assumes the analytical null.
* `sparrow.properties.iwd_zscore()` gives the exact IWD z-score for any set of target residues.
* The two NARDINI example notebooks, `nardini_from_protein_objects` and `nardini_module`, were re-run with the exact null, and their text describes it. No GIN call in them changed.
* The descriptions `build_gin_reference` generates now break ties in feature order. Many features can tie at the ±3 clip in very extreme clusters, and which of them were named was arbitrary, so it could differ between machines. The clusters themselves are unaffected.

### Removed — the `'kappa'` backend of `sparrow.nardini`

`backend` now takes `'nardini'` (the default) or `'iwd'`; `backend="kappa"` raises an error. kappa is delta, which `'nardini'` z-scores, divided by `delta_max`, and that divisor is the same for every arrangement of a sequence, so it cancels out of the z-score. What was left was a difference in how the ends of the sequence are treated: `kappa_x` pads them, and `'nardini'` uses only the complete windows. Over 200 human IDRs of 40–300 residues, the two sets of z-scores correlated at 0.98–0.99 and typically differed by 0.1, and the `'kappa'` backend had no exact null and could not be used with the bundled GIN centroids.

* `Protein.kappa`, `Protein.compute_kappa_x` and `sparrow.properties.patterning.kappa_x` are unchanged. `compute_kappa_x(group1, group2, window_size=5)` gives the raw values the backend did.
* The z-scores of the old `sequence_analysis.grammar` module's `'kappa_cython'` backend can no longer be reproduced exactly; `'nardini'` is the closest replacement. The migration notes in the NARDINI guide say so.

### Added — `Protein.predictor.pLDDT2()`, sparrow's own pLDDT network

`pLDDT2()` predicts the pLDDT AlphaFold2 would give each residue, on AlphaFold's 0-100 scale, as `pLDDT()` does with metapredict's network. The network (`sparrow/data/networks/plddt2/plddt2_network_v1.pt`) is a two-layer bidirectional LSTM with hidden size 64 (143,489 parameters), trained with PARROT 2 on the per-residue pLDDT of 1.86 million AlphaFold2 structures from the AlphaFold Protein Structure Database, split into training, validation and test sets by MMseqs2 and Foldseek clusters. On the 100,081 held-out test proteins its per-residue RMSE is 15.8 pLDDT and its Pearson R 0.76, against 20.2 and 0.58 for metapredict's network. It predicts the human proteome in 3.4 s on an NVIDIA RTX A4000 (metapredict 3.7 s), or about 2.5 min on one CPU thread (metapredict 46 s).

* It is the first network sparrow ships that was saved by PARROT 2, so loading it needs PARROT 2 installed; without it, `pLDDT2()` raises an error saying how to install it, and everything else in sparrow works with PARROT 1 as before. It runs in batches through `sparrow.batch(sequences, ["predictor.pLDDT2"])` and `batch_predict(sequences, network="plddt2")`, on the CPU or a GPU, and `PLDDT2Predictor` (`sparrow/predictors/plddt2/plddt2_predictor.py`) loads it directly. Predictions are clipped to 0-100 (0.06% of test-set residues are predicted just above 100).
* `sparrow/data/networks/plddt2/README.md` describes the network and how it was trained.
* The protein visualizer draws `predictor.pLDDT2` as a line from 0 to 100.
* The tests that run every network, or every prediction `sparrow.batch` makes, now run pLDDT2 too, and skip it, with the reason, where PARROT 2 is not installed (`sparrow/tests/parrot2_markers.py`); the device tests check a PARROT 2 network's predictions, since PARROT 2 gives no raw output. `sparrow/tests/test_predictor_plddt2.py` checks that the prediction is PARROT's times 100, clipped, and matches p53's prediction when the network was added.
* `pLDDT()`'s docstring said its values fall between 0 and 1; they fall between 0 and 100 (metapredict's `normalized=True` clips them to that range), and the docstring now says so.

### Added — `sparrow.null`, null models of a sequence

A null model makes sequences that match a natural sequence in what you choose to keep, and are random in everything else, so a feature of the sequence can be compared with the same feature of its nulls. Every null model derives from one parent class, `sparrow.null.NullModel`: make it with its options, give it a background with `fit(background)` if it needs one - a FASTA file, a dict or a list of sequences - and ask for nulls with `generate(sequence, count=, seed=)`, which returns a list of sequences, each with exactly the length and composition of the sequence. With a seed, the nulls depend on the seed and the sequence alone, so one seed gives each of many sequences nulls of its own, and the same ones however they are batched.

* **`BlockShuffle(k)`** cuts the sequence into blocks of `k` residues and shuffles the blocks; `k=1` is a plain shuffle, and `k=[2, 3]` cuts it into blocks of 2 and 3 with about half the residues in each, with a shorter block only if no mix of the sizes adds up to the length. The cuts start at a random point, so every pair of neighbours is kept together as often as any other - with `k=2`, about half the time - rather than always the same pairs.
* **`KletShuffle(k)`** shuffles the sequence keeping the count of every run of `k` residues, as the dinucleotide shuffle of Altschul & Erickson (1985) does for DNA: a random Eulerian trail through the graph of the sequence's (k-1)-mers, with the tree of last exits drawn by Wilson's algorithm (Kandel et al. 1996; Jiang et al. 2008, uShuffle). The first and last `k - 1` residues stay put, and a test checks that every sequence with the same k-lets and ends comes up equally often.
* **`KmerBackground(k)`** counts every k-mer, up to 4-mers, in a background, and builds each null from blocks of `k` drawn from them, so the null has the background's local grammar in place of the sequence's own. **`MarkovBackground(order)`** learns the background's Markov chain, up to order 3, and draws each null a residue at a time. Fitting the yeast proteome, 2.9 million residues, takes 0.1 s.
* **Both background models draw from the background given the sequence's exact composition.** Drawn from the background alone, a null would follow the background's composition until the residues it favours ran out: over 200 nulls of Med15 from the yeast proteome, an order-3 chain weighted only by the composition put Q and N in 33% of the first quarter of each null and 21% of the last. Instead, by the conditional limit theorem, each residue is weighted by a factor the same wherever it is, found for each sequence by L-BFGS (`sparrow.null.tilt`) so that the weighted background has the sequence's composition, and the Markov chain is the one conditioned on that composition, through the Perron eigenvectors of the weighted chain (Csiszár, Cover & Choi 1987). A correction from the residues still to place makes each null's composition exact. With no grammar in the background both reduce to a plain shuffle, which a test checks for each. Over 2,000 nulls of Med15, the conditioned chain puts 26-27% Q and N in every quarter. For a chain that runs a residue together a great deal, some remains: at order 3, the first quarter of each null of Sup35's first 254 residues holds 6% fewer Qs and Ns than the rest, and at order 2, 1%.
* With the yeast proteome as the background, a null of a 254-residue sequence takes about 3 ms from 3-mers and 6 ms from 4-mers with `KmerBackground`; `MarkovBackground` draws all the nulls of a sequence together, at well under a millisecond each, after about 0.05 s (order 2) or 0.2 to 1 s (order 3) to condition the chain on the sequence.
* The models warn, with the new `NullModelWarning`, when a background has non-standard residues (they are not counted, nor any k-mer that spans one), when it has fewer than 10 of each possible k-mer on average, when a block or residue has to be drawn from a shorter k-mer than asked for, and when a background cannot be weighted to the sequence's composition. They refuse a sequence with a residue the background never has.
* The docs have a new top-level section, *Null Models* (`docs/null/`): how to choose a null model, what every model shares (seeds, comparing a sequence with its nulls, scoring nulls with the rest of sparrow), a page for each of the four models with its options, how it works, what it keeps, when it refuses or warns and how fast it is, a page on backgrounds and how large they need to be, a page on how the background models match the composition exactly and how well that works, and how to write a null model of your own. `docs/api/null.rst` documents the package, and `sparrow/tests/test_null.py` tests it.

### Changed — sequence properties are calculated in one place, in batches (`sparrow.properties`)

`Protein` and `sparrow.nardini` used to reach the same quantities through several modules, one sequence at a time. Those calculations now live in one new package, `sparrow.properties`, where every function takes a batch of sequences and returns an array; `Protein` calls the same functions with a batch of one, and `sparrow.nardini` with the whole batch. A sequence gets the same value, to the last bit, alone or in a batch of any size, and `sparrow/tests/test_properties_batch.py` checks that for every function. The new guide page, *Sequence Properties in Batches*, covers the package.

* **`sparrow.properties.compute(sequences, names)`** gives any of the 20 scalar `Protein` properties for a whole batch, by their `Protein` names, as a dictionary of arrays — `compute(sequences, ["FCR", "kappa", "SCD"])`, or `compute(sequences)` for all of them. Each value equals the `Protein` property exactly, and a test checks every name against it. All 20 properties of the 24,508 human IDRs take 0.28 s, against 7.3 s with one `Protein` per IDR. Every batch function can also be imported from `sparrow.properties` itself.
* `sparrow.properties.encoding` validates and encodes sequences, with one error message for a non-standard residue (non-ASCII characters included). The validators in `sparrow.tools.general_tools` moved here.
* `sparrow.properties.composition` and `sparrow.properties.charge` compute every composition property — the amino acid and grouped fractions, FCR, NCPR, the R/K and E/D ratios, mean hydrophobicity and PPII propensity, molecular weight and SEG complexity — plus the pH-dependent charge and the isoelectric point. A batch is counted once into an `(n, 20)` matrix and every property read off it; the isoelectric point bisects every sequence in step. Over the 24,508 human IDRs, counting takes 13 ms and every pI 16 ms.
* `sparrow.properties.patches` computes the patch fractions behind `Protein.compute_patch_fraction` and the NARDINI+ patch features. Every candidate patch in every sequence of a batch is found in one pass along the batch laid end to end, with sequence boundaries as breaks. The values are exact, and identical to before on all 24,508 human IDRs; the 20 NARDINI+ patch features for the IDRome take 0.66 s rather than 12.4 s.
* `sparrow.properties.patterning` holds the windowed compositional asymmetry of Das & Pappu once, and everything built on it: `sigma`, `delta`, `kappa_x`, the charge `kappa` behind `Protein.kappa`, `binary_asymmetry`, `patterning_percentile`, and NARDINI's omega and pair features, which `sparrow.nardini.patterning` now computes with the same `asymmetry` and `window_delta` functions. These were three separate implementations (NARDINI's own, `calculate_delta`, and the one inside `kappa_x` and `patterning_percentile`); a test now asserts that NARDINI's omega equals the patterning-percentile statistic and its pair features equal `delta`, exactly. Window counts come from `sparrow.properties.windows`. Sequences of the same length are scored together as one array — not padded, which would change how a row is summed — so a value is the same alone or in any batch. The charge kappa of all 24,508 human IDRs takes 0.17 s as a batch, against 2.1 s one sequence at a time, and kappa profiles score every window at once.
* kappa, sigma, delta, the patterning percentile and the `'kappa'` / `'iwd'` NARDINI backends are unchanged to the last bit. NARDINI's own omega and pair values move by at most 2.2e-16, because they are now computed from counts rather than fractions. **Their z-scores move further, by up to 5e-4** (median 2e-13, 99th percentile 2e-5, over 300 human IDRs at 10,000 scrambles), because the three-parameter gamma fit converges only to its optimizer's tolerance and so amplifies any change in its input. No GIN call changed on that sample, and a different seed moves z-scores by about 0.01.
* The other patterning metrics moved there too: `iwd`, `iwd_charged_weighted` and `bivariate_iwd_charged_weighted`, `scd` and `shd`, with `iwd_from_masks` for stacks of equal-length masks (NARDINI's `'iwd'` backend uses it). `Protein`'s IWD, SCD and SHD methods and the Zheng et al. scaling-exponent estimate in `sparrow.polymer` call them. Against the previous code over the 24,508 human IDRs, SHD and the charge-weighted IWDs are unchanged to the last bit, IWD moves by at most 2.7e-15 and SCD by at most 5.7e-14. Each IWD and SCD row is now summed on its own rather than as a matrix product, whose summation order BLAS chooses by the number of rows; as a result the same IWD used to differ in its last bits between a sequence scored alone and the same sequence in a stack. That also moves NARDINI's `'iwd'` raw values by up to 2.7e-15 and, through the gamma fit, its z-scores by up to 2e-5.
* `shd` looks its scale up character by character, so it works for any alphabet the scale covers (the SHD paper's own checks use `'0'`/`'1'` sequences), and when a character has no value it names all of them, sorted - it used to name one, chosen by set iteration order and so different from run to run. It now raises `SparrowException` rather than `ValueError`.
* The linear profiles moved to `sparrow.properties.profiles`. `window_profile` profiles any batch property — every window of every sequence goes to the property function as one batch — and `fraction_profile`, `net_charge_profile` and `scale_profile` cover the common cases, the first two straight from window sums. Each returns a list with one profile per sequence. `Protein.linear_sequence_profile`, `linear_composition_profile` and `linear_property_profile` call them, and the charge-weighted IWDs take their local NCPR from `net_charge_profile`. Every profile is unchanged to the last bit: all eleven `linear_sequence_profile` modes, three composition profiles, a hydropathy profile and the charge-weighted IWDs over the 24,508 human IDRs, and every tenth IDR at window sizes 5 and 15 in each end mode, smoothed and not, and against 20 further AAindex scales. Through `Protein`, a 1,000-residue profile takes 0.09 ms (FCR) to 0.9 ms (kappa); as one batch, the FCR profiles of the whole IDRome take 0.17 s, against 0.71 s one `Protein` at a time.
* **SEG complexity no longer depends on the batch.** Selecting the count matrix's columns returned them laid out column by column whenever a batch held more than one sequence, and NumPy then summed each sequence's terms in a different order than for a sequence on its own: `seg_complexity` of the 24,508 human IDRs as one batch differed from each IDR alone in 11,773 of them, by up to 4.4e-16. Now none do. `Protein.complexity`, a batch of one, is unchanged; the batch values and the `'seg-complexity'` linear profile, which scores its windows as a batch, move to match it — the profile by at most 3 ULP (3.3e-16), or 1.6e-15 once smoothed. `ResidueCounts` now always holds its counts row-major, because a weighted sum over counts laid out the other way would differ in the same way. Nothing NARDINI computes uses SEG complexity, and its composition matrix is unchanged.
* `sparrow.nardini.composition_matrix`, `nardini_vectors` and `build_background` compute the composition block a batch at a time (`build_background` in chunks of 2,048, with the same row-by-row Welford update, so memory stays flat).

**The numbers.** A fraction is now one integer count divided by the length, rather than a sum of per-residue fractions, so it no longer depends on the order a residue set is written in — and `Protein` properties and their NARDINI+ features are now identical to the last bit, where the test used to allow 2 ULP. Against the previous code, over the 24,508 human IDRs: fractions move by at most 1 ULP and the mean scales by at most 5 ULP; NCPR of a charge-balanced sequence is now exactly 0 rather than ±1.1e-16; molecular weight moves by up to 3.4e-8 Da, because it used to be summed residue by residue; the isoelectric point, SEG complexity and the ratios are unchanged. The compositional z-scores move by at most 8e-15, and every GIN cluster call is unchanged against both bundled references.

**Behaviour changes**

* An empty sequence now has every fraction, its SEG complexity and its molecular weight equal to 0.0, and its mean hydrophobicity and PPII propensity NaN. `amino_acid_fractions`, `fraction_proline` and `complexity` used to raise `ZeroDivisionError`.
* A `Protein` created with `validate=False` whose sequence contains a non-standard residue now raises `SparrowException`, naming the residue, from every composition property. Some of these used to return a number that counted the residue in the length but in no set (`FCR`, `NCPR`, the fractions, `isoelectric_point`); others raised `KeyError`. `Protein(seq, validate=True)` converts the common non-standard residues.
* `Protein.compute_residue_fractions` counts a residue listed twice only once.
* `delta` returns NaN for a sequence shorter than its window, rather than an arbitrary number from dividing by a non-positive window count. `kappa_x` and `patterning_percentile` raise for a window below 2 before looking at the sequences.
* The patch functions, and `Protein.compute_patch_fraction`, report a non-standard residue in the sequence as a `SparrowException` with the shared wording; it used to be a `CalculationException`, a subclass. Invalid arguments are still `CalculationException`.
* `sparrow.nardini`'s non-standard-residue error uses the shared wording.
* The linear profiles check their arguments before computing anything. `window_size` must be a whole number of at least 1 — 0 or a negative window used to give a profile of meaningless values — and `smooth` must be a whole number or None: a float such as 5.7 used to be truncated to 5, and is now an error. A smoothing window the filter cannot use is still a `SparrowException`, now with the filter's reason, and in a batch a sequence shorter than the window is named.
* The SHD default scale is now named for what it is: `sparrow.data.amino_acids.AA_hydro_HPS`, the HPS model's hydropathy (Dignon et al. 2018). It had been described as a normalized Kyte-Doolittle scale, which it is not — compare `AA_hydro_KD_normalized`. The values are unchanged.

**Removed**, without the old import paths being kept. If you update a checkout from before this, delete the `sparrow/patterning` directory, so that a leftover compiled `.so` there cannot be imported in place of the removed module.

* `sparrow.patterning` - `vectorized`, `kappa`, `iwd`, `scd` and `patterning`. Everything is in `sparrow.properties.patterning`, where the functions take batches and some are renamed: `calculate_sigma` → `sigma`, `calculate_delta` → `delta`, `kappa_x_batch` → `kappa_x`, `kappa_from_ternary_batch` → `kappa_from_ternary`, `calculate_average_inverse_distance_from_sequence` → `iwd`, `calculate_average_inverse_distance_charge` → `iwd_charged_weighted`, `calculate_average_bivariate_inverse_distance_charge` → `bivariate_iwd_charged_weighted`, `compute_scd_x` → `scd`, `compute_shd` → `shd`, `iwd_batch` → `iwd_from_masks`. The weighted single-mask `iwd_from_binary_mask`, which nothing used, has no replacement.
* `sparrow.sequence_analysis.patching` - use `sparrow.properties.patches`.
* `sparrow.tools.track_tools` - use `sparrow.properties.profiles`: `linear_track_composition` → `fraction_profile`, `linear_track_property` → `scale_profile`, and `predefined_linear_track` and `build_track` → `window_profile`, whose property function scores a batch of windows rather than one window string at a time. Like everything in `sparrow.properties`, it needs standard amino acids, where `build_track` took any characters. The mode names (`'FCR'`, `'kappa'`, ...) belong to `Protein.linear_sequence_profile`.
* `sparrow.calculate_parameters` and `sparrow.sequence_analysis.physical_properties` - use `sparrow.properties.composition` and `sparrow.properties.charge`; `calculate_linear_hydrophobicity` becomes `sparrow.properties.encoding.scale_values`.
* `validate_protein_sequence`, `is_valid_protein_sequence` and `normalize_residue_selector` from `sparrow.tools.general_tools` - now in `sparrow.properties.encoding`.
* The `charge_at_pH` and `isoelectric_point` re-exports in `sparrow.nardini.composition`.
* `Protein.compute_rg_patch_fraction` and `sparrow.properties.patches.rg_patch_fraction` (with `DEFAULT_MIN_ADJACENT_RG_PAIRS`) - shortcuts that filled in four arguments of the general patch fraction to give NARDINI+'s `'RG Frac'`, the only patch feature with one. Use `compute_patch_fraction("RG", min_target_count=None, adjacent_pair_pattern="RG", min_adjacent_pair_count=2)`, or `patch_fraction` with the same arguments for a batch. The definition now lives with the other NARDINI+ patch settings, as `RG_PATCH_RESIDUES`, `RG_MOTIF` and `RG_MIN_ADJACENT_PAIRS` in `sparrow.nardini.composition`, and `'RG Frac'` is unchanged to the last bit over the 24,508 human IDRs. The general call accepts `min_adjacent_pair_count=0`, which the shortcuts refused, and which gives a plain fraction in R/G runs with no motif requirement.

### Added — `Protein.visualize`, plots of a protein drawn from its own analyses

* **`protein.visualize.show_protein(analyses, signals=, sites=, domains=, sequence=, highlights=)`** draws the protein along its length with `sparrow.visualize.proteinvis`, and returns the figure and the axes of each track. The analyses are named as `sparrow.batch` names them - `"predictor.disorder"`, `{"linear_sequence_profile": {"mode": "NCPR", "window_size": 9}}` - and each is computed and cached by the protein, as when you call it yourself. `save_protein(path, ...)` draws, saves with the text editable and closes the figure, and `visual_protein(...)` builds the tracks without drawing them, to change them or to plot the protein beside others.
* **How an analysis is drawn follows from what it returns:** a value for each residue is a line on its own y-axis (0 to 1 for a probability, 0 to 100 for pLDDT); a 1 or 0 for each residue is a box over each run of 1s, apart from the phosphorylation predictors', whose 1s are marked as sites; and regions are boxes, converted from the 0-indexed, end-exclusive regions metapredict and the low-complexity analyses return. `available_analyses()` lists the 23 sparrow knows how to label; any other that gives a value for each residue is drawn with its name. An analysis that gives one value for the whole protein, the wrong number of values, or something else is refused, saying which.
* **Your own data goes in by the label of its track:** `signals` are values, one for each residue; `sites` are residues, as positions, labelled positions or `Site`s; and `domains` are `(start, end)`, `(start, end, label)` or `Domain`s, with overlapping domains on as few rows as they fit on. `sequence` and `highlights` take `"idrs"` for the predicted IDRs, or a list of regions; `tracks` takes tracks made by hand; and `order` sets the order the kinds of track are drawn in.
* **`proteinvis.SiteTrack`** is new: single residues, each a stem up to a dot above the line for the chain, with a label and color of its own. As the bottom track, the residue axis is drawn a little below it, so the line for the chain does not sit right on the axis.
* `sparrow.batch` does not take `"visualize"` as a value, and importing sparrow still does not import matplotlib; the accessor imports it when first used. `docs/protein/visualization.rst` documents the accessor, with a table of every analysis it labels, the docs coverage check covers its methods, and `sparrow/tests/test_protein_visualizer.py` tests it.
* `demos/protein_visualization/protein_viz_2.ipynb` walks through `Protein.visualize`, from one analysis to Med15 with everything on it and several proteins in one figure, using Med15, hnRNPA1, Sup35, Pab1 and the SARS-CoV-2 N protein.

### Changed — protein plots run left to right, and `sparrow.visualize.proteinvis` is rewritten

* **Residue 1 is on the left, and each track is a row**, stacked top to bottom on one residue axis that every protein in the figure shares, where before residue 1 was at the top and the tracks stood side by side. Each track is drawn on axes of its own, so a `LinearTrack` has a y-axis of its values, where before its values were rescaled to the width of the track with no axis to read them from. The figure is as tall as its tracks, each the height it was made with, in inches, and the space for the labels is measured, so every label fits and the track labels line up in one column.
* **Importing the module no longer changes matplotlib's settings for the whole session.** It set Arial and TrueType fonts globally when imported. Its style - Arial, black lines, no grid - now applies only while `plot_proteins` draws and `save_figure` saves, and `save_figure` saves the text as text, so it can be edited in Illustrator; matplotlib decides how to save text when it saves, so `figure.savefig` does so only if your own settings say to.
* **The API is new.** `plot_protein_structure(proteins, horizontal_bands, **kwargs)` is `plot_proteins(proteins, figure_width_in, font_size_pt, dpi)`, which returns the figure and each protein's axes, one for each track. `VisualDomain` is `Domain`, and `track_width` is `height_in` (`row_height_in` for each row of a `GridTrack`). A `GridTrack` takes its values as `(rows, residues)`, which a list of profiles is, and `limits` and `row_names` for its `v_limits` and `column_names`. A domain's `horizontal_band_*` and the plot's `horizontal_bands` are `VisualProtein.add_highlight`, a band behind all of a protein's tracks. A `SequenceTrack` writes the sequence of the `VisualProtein` it is added to, and takes regions with `add_region(start, end)`. `demos/protein_visualization/protein_viz_1.ipynb` is rewritten for it and re-run.
* **A `SequenceTrack` writes each region's sequence within the region**, in blocks of ten, wrapping onto as many lines as it needs to stay within it and centered across it, so the sequence lies within a highlight over the same residues; a region too narrow for one block holds as many residues on a line as fit, and the track grows taller to take the lines. Only a region narrower than one letter cannot hold its sequence, and `plot_proteins` warns (`SparrowWarning`) of it.
* **Fixed along the way:** every box and line was half a residue short at each end, so a domain of one residue was drawn with no width; residue `i` now spans `i - 0.5` to `i + 0.5`. A domain added to a track after the track was added to its protein was never checked against the protein's length. A `GridTrack` is drawn as one image rather than a bar for each residue of each row, so a PDF holds it exactly; each cell is a block of identical pixels, at least 600 to the inch, because Preview smooths any image it enlarges, whatever the PDF asks, and blurred cells of a pixel each into one another. The Med15 demo's PDF is 113 KB, from 176 KB. Every check raises a `SparrowException`, and a color or colormap is checked when it is given rather than failing when it is drawn.
* **`sparrow.visualize.proteinvis` and `sparrow.visualize.protein_visualizer` are packages**, each split into private modules by what they do, and are imported as before: every public name, the defaults included, is imported from the package. `proteinvis` holds the look of a figure (`_style`), the checks of its arguments (`_checks`), the features and tracks it is made of (`_features`, `_tracks`, `_visual_protein`), drawing each track (`_draw_tracks`), laying out and writing the sequence (`_sequence_layout`), and laying out the whole figure (`_figure`). `protein_visualizer` holds the class (`_visualizer`), reading what it is given (`_inputs`), and turning sparrow's analyses into tracks (`_analyses`). A test checks that every public name of each module is imported from its package.
* `plot_proteins` closes its figure if anything fails once the figure is made, where before it did so only when the figure was too narrow for its labels. In a notebook, a figure left open is shown at the end of the cell, so one that failed was shown half drawn under the error.
* `matplotlib>=3.8` is a dependency in its own right, since the module imports it; it came only through metapredict and PARROT. The module has a guide (`docs/power_user/plotting.rst`) and its API reference, which the docs coverage check no longer leaves out, and `sparrow/tests/test_proteinvis.py` tests it.

### Changed — the documentation is reorganized into sections

* **Five sections, each a page with subpages:** an overview (what sparrow is, a new page on how it is organized inside, and installation); the `Protein` object, with a page for each kind of thing it gives - composition, charge, hydrophobicity, conformational propensity, complexity and clustering, profiles, domains and motifs, predictions, polymer models, molecular grammar, visualization and plugins; `sparrow.batch`; the power-user functions underneath; and the API reference. The worked examples, the guides to adding a predictor and writing a plugin, a new page on what to cite, and the changelog are pages of their own beside them. Each `Protein` page explains its values, shows them in use and documents each property and method in full, so the one long page they replace is gone.
* **Every analysis `sparrow.batch` accepts has an entry**, with its arguments, their types and defaults (or that an argument is required), what it returns, how to read it back, and whether `batch` computes it for the whole batch at once. The entries are written from sparrow on every build (`docs/_ext/batch_analyses.py`), by the code `batch` uses to check a name, so they list exactly the 83 names it accepts.
* **The API reference documents every public module**, 74 of them, including those no page covered before: `sparrow.batching`, the predictor class of each network, `predict_many`, `load_network_predictor` and the predictor registries, `sparrow.tools`, `KMerCompressor`, `sparrow.data.properties`, `sparrow.data.configs` and `sparrow.visualize.proteinvis`. A check run on every build (`docs/_ext/docs_coverage.py`) fails the strict build if a public property or method of `Protein` or its accessors, or a public module, is documented nowhere.
* **New pages** cover the polymer models as functions, the annotation functions, alignment, the bundled data, and reading and comparing sequences.
* **The old addresses still work.** Each page that moved has a page at its old address that sends the reader on (`docs/_ext/redirects.py`), and the links in the README, the notebooks and the data READMEs point at the new pages.
* **The strict build (`-n -W`) passes**, where it reported three broken links before. The changelog page needed Markdown, and `conf.py` never enabled `myst_parser`: its loop over the optional extensions only ever removed them. It now adds `sphinx_copybutton` and `sphinxcontrib.bibtex` where they are installed.
* **Docstrings that were wrong:** `Predictor.disorder` said it used metapredict's V2 network, which it does only before metapredict 3; `SequenceAlignment` said it took a list of `Protein` objects, which raises, and documented two of its nine arguments (it now documents them all, and its error says what it does take); `Predictor`'s own docstring was a note to developers. The typos in the `Predictor` docstrings are fixed, as are those whose layout did not render (`binary_disorder`'s Returns, `linear_composition_profile`'s `end_mode`). Four constants in `sparrow.data.amino_acids` are documented, and `AA_ONE_TO_THREE` is built without leaving its loop variable, `x`, in the module.
* Every Python example in the docs runs, except the NARDINI+ guide's sketches, which use placeholder sequences.

### Changed — pyFAMSA is installed only with the `alignment` extra

* **`pyfamsa` is no longer installed with sparrow**, but only with its new `alignment` extra: `pip install "idptools-sparrow[alignment] @ git+https://github.com/idptools/sparrow.git"`, or `pip install -e ".[alignment]"` in a clone. Only `sparrow.sequence_analysis.alignment` (`SequenceAlignment`) uses it, and `import sparrow` never loaded it. Without it, importing that module raises a `ModuleNotFoundError` saying how to install it.
* The `test` extra includes `alignment`, and CI installs it, so `test_alignment.py` still runs there; anywhere pyfamsa is missing, it is skipped with the reason.

### Added — every batch function takes a `device`, and sparrow's networks run in full float32 precision on an NVIDIA GPU

* **`batch_predict`, `sparrow.batch`, `prepare_model` and `predict_many` take a `device`**, the same choice PARROT's `Predictor` takes: `'auto'`, `'cpu'`, `'cuda'` or `'mps'`, or a device as torch names it, such as `'cuda:1'`, with `gpuid` choosing which NVIDIA GPU, as PARROT's `gpu_id` does. The predictor classes (`load_network_predictor`, `BaseNetworkPredictor(device=...)`) take the same choices, and still default to the CPU. `sparrow.predictors.devices.resolve_device` turns a choice into a `torch.device`; it replaces `batch_predictor.device_for` and `DEFAULT_GPU_ID`, which were added earlier in this release cycle.
* `'auto'`, the batch functions' default, runs on an NVIDIA GPU where there is one and on the CPU otherwise, as `gpuid` did before. Unlike PARROT's `'auto'`, it never chooses an Apple-silicon GPU: sparrow's networks run 4.5 to 7 times slower on MPS than on the CPU (rg, dssp and transmembrane, on 500 sequences of 30 to 600 residues), as metapredict found for its small networks. `device='mps'` runs on one, where all 17 networks are within 2.3e-5 of the CPU. With `'auto'`, `gpuid` is used only where CUDA is available, so a call that gave `gpuid=0` still runs on a laptop; `gpuid` now defaults to None, the current GPU, rather than 0. A device the machine does not have, a `gpuid` with `'cpu'` or `'mps'`, or a GPU that does not exist raises a `SparrowException` before anything is computed.
* `sparrow.batch` passes the device to metapredict too, for `disorder`, `disorder_domains`, `binary_disorder` and `pLDDT`: `'auto'` with no `gpuid` leaves metapredict to choose for itself, as before, and any other device is used by both.
* **On an NVIDIA GPU, sparrow runs its networks in full float32 precision** (`sparrow.predictors.devices.full_float32_precision`), as PARROT 2 runs its own. PyTorch otherwise lets cuDNN compute an LSTM in TF32 on Ampere and newer GPUs, which PARROT measured moving BRNN predictions up to ~1e-2 from the CPU's, against ~1e-4 in full precision, at no cost in speed. Every shipped network was saved by PARROT 1, and is now computed on a GPU as a network saved by PARROT 2 is. `prepare_model` returns the bare network, so run it inside `full_float32_precision()` to do the same.
* `sparrow/tests/test_devices.py` runs every shipped network, and `batch_predict`, `prepare_model` and `sparrow.batch`, on each device the machine has - the CPU, MPS and CUDA - and checks each against the CPU; `test_predictors_parrot2.py` does the same for networks saved by PARROT 2, which must also match PARROT's own `Predictor` on the same device to the last bit. A test that needs a device the machine lacks is skipped, with the reason (`sparrow/tests/device_markers.py`). How a choice of device is resolved, and that every network runs in full precision, is tested on any machine.
* The PARROT 2 tests build PARROT's reference `Predictor` on the CPU, now that PARROT's `Predictor` defaults to `'auto'`, which chooses a GPU: on different devices the two differed by float32 rounding, and 12 tests failed.
* `sparrow.predictors.devices` and `batch_predictor` leave their annotations unevaluated (`from __future__ import annotations`). Read the Docs builds the docs with torch mocked, and an annotation such as `str | torch.device` cannot be evaluated with a mock, so every module that imports them - every predictor - failed to import there, and its documentation came out empty.

### Changed — low-complexity domains are searched for along each stretch, and `'holt-permissive'` has no `max_interruption`

* **`'holt'` searches the whole of each stretch.** `low_complexity_domains_holt`, the default mode of `Protein.low_complexity_domains` and `Protein.low_complexity_mask`, splits the sequence into stretches at every run of more than `max_interruption` other residues, and looked for a domain in each stretch only from its first chosen residue. A stretch gave at most one domain: if nothing from that residue passed, or once a domain was found, the rest of the stretch was never searched. So at a threshold of 0.8 a lone Q five residues before a run of six Qs hid the run, and in `QQQQQQ AAAAA Q AAAAA QQQQQQ` the second run was missed. Each stretch is now searched along its length: the longest candidate that passes is a domain, and the search starts again from the first chosen residue after it, or from the next one if none passes. The first domain of every stretch is the one found before, so the change only adds domains. Over the 6,067 yeast proteins, for Q, N, S, G, E/D and K/R with `minimum_length=15` and `max_interruption=5`, the residues newly found in low-complexity domains are between 0.5% (Q) and 1.7% (G) of all those in them at the default threshold of 0.25, and between 5% (Q) and 32% (K/R) at 0.5; SLA2's Q-rich region, 370-401, is 52% Q, but nothing from the first Q of its stretch passes 0.5, so `'holt'` found no Q domain in SLA2 at all. A negative `max_interruption` now raises a `SparrowException`.
* **`'holt-permissive'` has no `max_interruption`, and applies `fractional_threshold`.** `low_complexity_domains_holt_permissive` counted the interruptions towards a domain's fraction as well as the chosen residues, so every domain's fraction was 1 and `fractional_threshold` had no effect below 1. It now does what its 2023 docstring said it should: it has no `max_interruption`, and runs the same search over the whole sequence at once, so a run of other residues of any length can sit inside a domain, and `fractional_threshold`, applied to the chosen residues alone as in `'holt'`, decides how far a domain extends. Eight As between two runs of eight Qs split them in `'holt'`; in `'holt-permissive'` they are one domain at the default threshold of 0.25, since the whole region is 67% Q, and two at 0.7. Giving `max_interruption` in this mode now raises a `SparrowException`. The argument keeps its place, so a call that gave it by position fails, rather than having the value taken as `fractional_threshold`.
* Both modes now run one search, which replaces `'holt'`'s character-by-character loop. The module's docstrings, the two `Protein` methods and the *Motifs, Domains and Phosphoisoforms* guide say how the search runs in each mode. The new `'holt'` follows its docstring, written out as plainly as possible, in 96,000 calls on random sequences and 72,804 on the yeast proteome, and keeps every domain the old one found; `sparrow/tests/test_sequence_complexity.py` checks each rule.

### Changed — `Protein.predictor.low_complexity_domains` is now `Protein.low_complexity_mask`

* The per-residue low-complexity mask moved from the `predictor` accessor, which is for predictions, to `Protein`, beside the `low_complexity_domains` whose domains it marks: `p.low_complexity_mask(residue_selector="Q")` gives 1 for each residue inside a domain `p.low_complexity_domains(residue_selector="Q")` finds, and 0 elsewhere. It takes the same arguments as `low_complexity_domains`, so it has the `'holt-permissive'` mode too, and its docstring sets out how the domains are found. The move changes no mask: 57,600 of them, over 300 random sequences, four residue selections and 48 settings, matched the old method's exactly. `p.predictor.low_complexity_domains(...)` still works, with its old arguments and a `DeprecationWarning` naming the new method, and will be removed in a future release; it is no longer listed among the predictions, and `sparrow.batch` takes `low_complexity_mask` instead.

### Removed — `sparrow.data.configs.DISORDER_THRESHOLD`

* `DISORDER_THRESHOLD` (0.7) was not read anywhere in sparrow, so it is gone. `binary_disorder` takes its threshold as `disorder_threshold` (0.5 by default), as before.

### Added — every directory in `sparrow/data` has a README

* Each of the 19 directories under `sparrow/data` now has a `README.md` saying what its files hold, where they come from, and how sparrow uses them. Each of the 15 network directories lists its weights files by version, with the default, the network's architecture and size, the predictor that loads it, and the `Protein.predictor`, `sparrow.batch` and `batch_predict` calls that run it; `networks/README.md` indexes them and explains how sparrow finds and loads a network.
* The cookiecutter's sample `sparrow/data/README.md` and `look_and_say.dat` are gone, and so are the plain `README` files in seven network directories, which said networks sparrow ships were "To Be Trained". The two facts in them that still hold - why the `re` networks' predictor module is called `e2e`, and that `scaling_exponent` version 1.5 was never validated - are in the new READMEs.

### Added — every deep-learning predictor runs in batches

* **One batch harness runs every network sparrow ships**, not just the seven ALBATROSS polymer-dimension networks. `sparrow.predictors.batch_predictor.run_network` runs a network saved by PARROT 1 - many-to-one, with one value per sequence, or many-to-many, with one per residue - over a list of sequences, padded and packed (`'pad-n-pack'`, the default) or grouped by length (`'size-collect'`), and returns each sequence's raw output in the shape the network gives it alone. Each predictor's new `_from_raw` turns that output into its prediction, and its `predict(seq)` and `predict_many(sequences)` both call it, so a prediction is made the same way alone or in a batch.
* **`batch_predict` runs any of the 17 networks**: the ALBATROSS ones and `dssp`, `transmembrane`, `mitochondrial_targeting`, `nes`, `nls`, `tad`, `pscore` and the three phosphorylation networks, each giving the prediction its predictor makes for one sequence (the DSSP class probabilities, the per-residue probabilities, classes or PScore). `version` now defaults to each network's own default. Its ALBATROSS predictions are unchanged to the last bit: all 56 combinations of network, batch algorithm, `safe` and return format for four sequences.
* **`sparrow.batch` predicts all 21 deep-learning `Protein.predictor` methods for the whole batch at once**: the networks with the harness, and metapredict's `disorder`, `disorder_domains`, `binary_disorder` and `pLDDT` with metapredict's own batch functions, once for each set of options.
* **Each `Protein.predictor` method makes its result from its network's cached prediction**, so a network runs once for a protein whatever its methods are asked: the three DSSP methods, with any mode, threshold or minimum length, share one DSSP prediction, and the phosphorylation methods' masks, sites and raw values, and `pscore`'s two scales, share theirs. They used to run the network again for each combination. Every value is unchanged to the last bit and in type: all 164 calls of 22 methods with their options, on sequences of 21 to 400 residues.
* **A prediction made in a batch can differ from one made alone at the networks' 32-bit precision**, because a batch is summed in a different order. Over the 300 yeast proteins (114,436 residues): the ALBATROSS values by at most 3.3e-7 relative, the DSSP probabilities by 4.5e-6 and the PScore by 8.8e-6, the transmembrane and mitochondrial-targeting classes not at all, and the signal, domain and phosphorylation probabilities, rounded to 5 places, by one rounded place in at most 501 residues. The largest difference, 9e-5 in one 632-residue protein, is in a prediction the network makes only to about 1e-4 in 32-bit arithmetic: alone, it is 9.4e-5 from the same network run in 64-bit arithmetic.
* A loaded network is put in evaluation mode and on its device, so a predictor can load onto a GPU (`BaseNetworkPredictor(device=...)`); every shipped network has a dropout probability of 0, so evaluation mode changes no prediction.
* **A network saved by PARROT 2 runs in batches too**, through PARROT's own `Predictor.predict_batch`, behind the same `predict_many`, so `batch_predict`, `sparrow.batch` and `Protein.predictor` use it exactly as they use a network saved by PARROT 1, and nobody using a predictor needs to know which PARROT trained it. Its batched predictions are PARROT's, to the last bit, and equal those made one sequence at a time to 32-bit precision (at most 1.2e-6 apart for the test networks); for PARROT 2's default per-residue BRNN, 300 sequences of 20 to 800 residues predict 4 times faster than one at a time. The predictor template now reduces PARROT's prediction in `_from_raw`, so a predictor built from it runs in batches once it is registered. The developer guide says how: register the network in `NETWORK_PREDICTORS`, read it in the method with `self._prediction(name)`, and list the method in `METHOD_NETWORKS`. `sparrow/tests/test_predictors_parrot2.py` registers a PARROT 2 network that way and runs it through all three.
* Loading a network saved by PARROT 2 needs a PARROT 2 with `Predictor.predict_batch` and `Predictor`'s `gpu_id` argument; with an earlier development version, sparrow raises a `SparrowException` saying how to update it. A CUDA device's index is passed on to PARROT as `gpu_id`, so a network saved by PARROT 2 runs on the GPU `gpuid` names, as a network saved by PARROT 1 does; before, any device index was refused, including `cuda:0`, which `batch_predict` and `sparrow.batch` use by default on a machine with CUDA.
* `prepare_model` returns a network saved by PARROT 2 as the torch module PARROT saved, which is called on one-hot encoded sequences and returns its raw output just as a PARROT 1 BRNN does, rather than PARROT's `Predictor`. A network trained with PARROT 2 on another encoding cannot be run that way, so `prepare_model` refuses it, pointing to `batch_predict` and `predict_many`.
* The DSSP classification is a function, `sparrow.predictors.dssp.dssp_predictor.classes_from_probability`, and the phosphorylation masks and sites come from `phospho_predictor_utils.phosphorylation_result`, so both can be made from stored probabilities. An out-of-range DSSP threshold or minimum length now raises `SparrowException`, a subclass of the `Exception` it raised before, and the message no longer says "myst".

### Changed — `sparrow.predictors.batch_predict` is now `sparrow.predictors.batch_predictor`

* The module that runs the ALBATROSS networks over many sequences at once is renamed `batch_predictor`. The function in it is still `batch_predict`: `from sparrow.predictors.batch_predictor import batch_predict`. The old module still works, with a `DeprecationWarning` naming the new path, and will be removed in a future release; that includes `from sparrow.predictors import batch_predict` followed by `batch_predict.batch_predict(...)`, as the README used to show. `sparrow/tests/test_renamed.py` checks it.

### Fixed — changing a result in place no longer changes the next one

* **Every cached result is now handed back as a copy.** `Protein`, its `predictor`, `polymeric` and `nardini` accessors, and the plugins cache each result, and handed back the cached object itself, so changing it in place changed every later call: after `profile = p.linear_sequence_profile("FCR")` and `profile[0] = 99.0`, each later call returned 99.0 there, and appending to what `p.low_complexity_domains()` or `p.predictor.disorder()` returned changed them for good. `p.nardini.patterning()` was a view of the cached scrambled result, so changing its values could change what later `vector` and `gin_cluster` calls returned. Each call now gets its own copy (`sparrow.tools.utilities.copy_of`), and a number or a string, which cannot be changed in place, is handed back as it is. `sparrow/tests/test_result_cache.py` changes 17 kinds of result in place, and a plugin's, and checks the next call against a fresh `Protein`; 16 of them, and the plugin's, failed before.
* A copy costs microseconds for most results - 1.2 µs to read a 424-residue profile, 69 µs for a 424-residue disorder prediction, which is a list, and 0.86 ms for a full PLAAC result. An ELM match is frozen, so it is its own copy, and reading `elms` copies only the set: 48 µs for 140 matches, rather than 0.67 ms for copying every match.

### Added — `sparrow.batch`: many sequences in, `Protein` objects out

* **`sparrow.batch(sequences, names)` makes a `Protein` for every sequence, with the values you name already computed**, so reading them back costs nothing; any other value is computed on demand, as for any `Protein`. A name is the path the value is read back by — `"FCR"`, `"charge_at_pH"`, `"predictor.disorder"`, `"nardini.gin_cluster"` — and every property and method of `Protein`, `Protein.predictor`, `Protein.polymeric` and `Protein.nardini` that computes something can be named, 83 in all. A name on its own uses its method's defaults, and a dict pairs a name with its arguments; `names` can be a list that mixes the two, `["FCR", {"charge_at_pH": {"pH": 6.0}}]`, or one dict, in which a name mapped to None uses its defaults, `{"FCR": None, "charge_at_pH": {"pH": 6.0}}`. It takes a dict or a list of sequences or `Protein` objects, or the path to a FASTA file, and returns the same shape (a dict keyed by header, for a file); a `Protein` passed in is filled in, not copied. Every name and its arguments are checked before anything is computed, and an unknown name is refused with the closest names that exist. The new guide page, *Many Sequences*, covers it, and the README and the docs lead with it for more than one sequence.
* Where sparrow has a batch function, `batch` uses it: `sparrow.properties.compute` for the 20 scalar properties; `batch_predict` for the five ALBATROSS polymer dimensions and the `polymeric.predicted_*` values that read them; and `nardini_proteins`, in `n_processes` processes, for the scrambles behind `nardini.vector`, `patterning`, `gin_cluster` and `gin_report`, scrambled once for each set of options, so GIN shares the default vector's. Every other name is computed one protein at a time, by its own method. On the 6,067 yeast proteins, the 20 scalar properties take 0.46 s rather than 2.8 s one `Protein` at a time, and the five polymer dimensions of 2,000 of them 28 s rather than 227 s, on a CPU.
* The scalar properties and the NARDINI values are each `Protein`'s own, to the last bit. **An ALBATROSS prediction made in a batch can differ from one made for the sequence alone by about 1e-7 relative**, because the networks compute in 32-bit arithmetic and a batch is summed in a different order; a prediction a `Protein` has already made is therefore kept, so a value already read does not change. The batch prediction guide said `batch_predict` returns the values `Protein.predictor` does, and that they do not depend on the batch size; neither holds to the last bit, and it now says so. Over 60 sequences of 10 to 400 residues, 19 to 35 of the 60 predictions of each network were bit-identical to `Protein.predictor`'s with the default algorithm, and 53 or 54 of 60 between batch sizes 8 and 64, all within 4.3e-7.
* The five ALBATROSS methods check their cache before loading their network, so reading a prediction `batch` stored loads nothing, and the asphericity prediction is cached under its network's name, `"asphericity"`, rather than `"asph"`, as the other four are. `Protein._store`, `Predictor._store` and `Predictor._network`, and `ProteinNardini._result_options`, are how `batch` puts each value where its method looks; `sparrow/tests/test_batch.py` checks every name `batch` accepts against a fresh `Protein`.

### Changed — every `Protein` result is cached

* **Every value a `Protein` computes is now cached**, under the method's name and the arguments it was called with, so a second call with the same arguments returns the first result instead of computing it again. Fifteen methods used to recompute on every call: `charge_at_pH`, `compute_residue_fractions`, `compute_iwd`, `compute_patch_fraction`, `compute_SCD_x`, `compute_SHD_custom`, `compute_iwd_charged_weighted`, `compute_bivariate_iwd_charged_weighted`, `generate_phosphoisoforms`, `low_complexity_domains` and `plaac_prion_like_domains` on `Protein`; `dssp_helicity`, `dssp_coil` and `dssp_extended` on `Protein.predictor`, each of which ran the DSSP network again on every call; and `Protein.nardini.composition`. `plaac_prion_like_domains` keeps the full PLAAC result, so its simple and full forms share one run.
* An argument that is a list, dict, set or array is keyed by its contents (`sparrow.tools.utilities.cache_key`), so two calls share a result only if their arguments are equal. No value changes: `sparrow/tests/test_result_cache.py` checks every method against a fresh `Protein`, for two different sets of arguments.
* The properties and methods that were already cached keep their values in the same dictionary, keyed the same way, instead of in twenty-odd private attributes.

### Changed — no function's name starts with `get_`

* The last functions named `get_...` lost the prefix: `sparrow.get_data` is now `sparrow.data_path` (`sparrow.data` is the data package), `sparrow.data.aaindex.get_property_values` and `get_property_metadata` are `property_values` and `property_metadata`, `sparrow.sequence_analysis.phospho_isoforms.get_phosphoisoforms` is `phosphoisoforms`, and `sparrow.nardini.get_typeset` (also in `sparrow.nardini.groups`) is `resolve_typeset`, since `typeset` is the argument it is called with. Each old name still works, as an attribute or in an import, with a `DeprecationWarning` naming the new one, and will be removed in a future release; `sparrow/tests/test_renamed.py` checks every one.

### Changed — each polymer model has its own module

* **`sparrow.polymer` has one module per model**, each a set of plain functions that take a sequence: `analytical_frc` (the Analytical Flory Random Coil), `saw` (the self-avoiding walk), `nudep_saw` (the self-avoiding walk with a free scaling exponent) and `zheng2020` (the empirical estimates of Zheng et al. 2020, which were in `scaling_parameters`). `Polymeric`, reached as `Protein.polymeric`, moved to `sparrow.polymer.polymeric` - `from sparrow.polymer import Polymeric` still works - and calls them, caching each result under the function and every argument it was called with. Every value is unchanged to the last bit: all 14 polymer-model methods, for three sequences at two bin widths.
* `Polymeric`'s methods lost their `get_` prefix: `get_afrc_end_to_end_distribution` is now `afrc_end_to_end_distribution`, `get_mean_nudep_saw_radius_of_gyration` is `mean_nudep_saw_radius_of_gyration`, and so on for all twelve. `scaling_parameters.compute_nu_zheng2020` and `compute_rg_zheng2020` are `zheng2020.scaling_exponent` and `zheng2020.radius_of_gyration`. The old names still work, with a `DeprecationWarning` naming the new one, and will be removed in a future release.
* The docstrings say what the methods return: `predicted_re` described itself as a radius of gyration, the internal scaling profile is an `(N - 1, 2)` array rather than `[2 x n]`, and the SAW radii of gyration are root-mean-square. Unused attributes and a commented-out SAW radius of gyration distribution are gone.

### Fixed — the AFRC distributions use a 0.05 Å grid

* **`Protein.polymeric`'s AFRC distributions are now on afrc's fixed 0.05 Å grid**, as documented. sparrow passed its bin width as `AnalyticalFRC`'s second argument, which is `adaptable_P_res`, so the grid was 3.7N/500 Å instead - 0.3 Å at 40 residues and 7.4 Å at 1,000, where the radius of gyration distribution had 26 points (now 3,795). That grid is too coarse for the distances between nearby residues of a long sequence: in `'distribution'` mode the internal scaling profile put adjacent residues of a 1,000-residue sequence 7.46 Å apart, against 5.81 Å now and 5.82 Å from the scaling law. The profile's largest change is 0.2% at 400 residues, 1.5% at 600 and 28% at 1,000, always at the shortest separations, and the finer grid makes it about three times slower (28 s rather than 8.8 s at 1,000 residues). The `'distribution'` mean radius of gyration and end-to-end distance move by at most 2.5e-5 relative between 40 and 1,000 residues, the distributions themselves still take 0.2 ms or less, and everything in `'scaling law'` mode, the default for the internal scaling profile, is unchanged. `p_of_r_resolution` still sets the SAW and nu-dependent SAW grids only, because `AnalyticalFRC` does not take a bin width; its docstring now says so.

### Fixed — ELM matches, HGVS substitutions and PLAAC batch scoring

* **ELM matches that overlap another match of the same class are now found.** Each class's pattern was searched with `re.finditer`, which reports only non-overlapping matches, so a match starting inside an earlier one was never seen - and when a substitution removed the earlier one, `compute_gained_elms` reported the hidden match as *gained* although the wild type has it too (`MKKRPKSPSGSPTSRRPLL`, `p.S7A`: three such motifs, now none). Each pattern is now tried at every start position. `Protein.elms` therefore finds more matches - 11,514 rather than 9,247 over 300 human IDRs, always including every match found before - and every motif lost or gained covers the substituted residue. It takes 0.8 ms per IDR rather than 0.5.
* `ELM` equality now agrees with its hash: two matches are the same motif when they have the same regular expression, functional site and start. Equality used to mean "same pattern and overlapping", which the hash contradicted. Set operations, and so `compute_lost_elms` and its relatives, gave the same results either way.
* **`parse_hgvs` reads three-letter codes** (`p.Ser7Ala`) and the parenthesised form HGVS uses for a predicted change (`p.(Ser7Ala)`). It used to take the last character as the mutant residue, so `p.Ser7Val` became `(6, 'L')`. Notation it cannot read, a stop codon, `=` or a non-standard residue now raises `SparrowException` (a missing position used to raise `ValueError`).
* `compute_lost_elms`, `compute_gained_elms` and `compute_retained_elms` check the substitution before using it: an HGVS substitution's wild-type residue must be the one in the sequence (`p.K7A` raises where position 7 is S), and a `(position, residue)` pair must name a position inside the sequence and a standard residue. Out-of-range positions used to produce a mutant of the wrong length without complaint.
* **PLAAC's `score_sequences` no longer drops empty sequences silently.** It raises, naming every sequence that is empty once stop codons are stripped, and it refuses `bg_freqs` with `alpha=1.0`, both as `score_sequence` does. Neither entry point had tests; `sparrow/tests/test_plaac.py` now checks that they agree.

### Added — predictors can use networks trained with PARROT 2

* **`load_parrot_network` recognises a network saved by PARROT 2**, which records its architecture, task and encoding, and loads it with PARROT 2's own `Predictor`, so any PARROT 2 architecture and encoding works, including the default attention-pooling sequence head that a PARROT 1 BRNN cannot hold. Predictors built on one call `BaseNetworkPredictor._predict`, which returns PARROT's prediction. Every shipped network was saved by PARROT 1 and is loaded exactly as before, its predictions unchanged to the last bit. sparrow still requires only PARROT 1; loading a PARROT 2 network needs PARROT 2, and without it raises a `SparrowException` saying how to install it (`PARROT2_INSTALL_COMMAND`).
* **A new predictor template, `sparrow/predictors/predictor_template.py`,** replaces `predictor_template.pyXX`: one `BaseNetworkPredictor` subclass declaring only its weights path and default version, for a network trained with PARROT 2. It is valid Python, and `sparrow/tests/test_predictors_parrot2.py` runs it on per-residue and per-sequence PARROT 2 networks. The predictor guide walks through training with PARROT 2, filling in the template and wiring it into `Protein.predictor`.

### Fixed — the licence is stated as MIT everywhere

* `pyproject.toml` declared the licence as `CC-NC-ND`, contradicting `LICENSE`, the README and the badge, which all say MIT. It now says MIT too, so an installed copy's metadata agrees with the licence it ships with.
* Two bundled components are MIT-licensed by their own authors and now ship their licence notices beside them, as MIT requires and as neither did before: the PLAAC port (`sparrow/sequence_analysis/plaac/LICENSE.TXT`) and the NARDINI+ / GIN reference data (`sparrow/data/nardini/LICENSE-GIN`).
* The copyright line in `LICENSE` names the sparrow authors, 2020-2026, rather than a single author and year.
* The GIN authors have confirmed that their MIT licence also covers the NARDINI+ Colab notebook and the Google Sheets it reads, which the bundled tables come from and the test oracles in `test_nardini.py` and `test_nardini_gin.py` are transcribed from. `sparrow/data/nardini/SOURCES.md` records this.

### Fixed — the documentation builds in full on Read the Docs, and every example runs

* **Most of the API reference was empty on Read the Docs.** Read the Docs installs only `docs/requirements.txt`, and there `import sparrow` failed because `sparrow/__init__.py` needs `versioningit`, which was not on that list; `docs/conf.py` also mocked sparrow's own `sparrow.properties` modules, which blanks them. Every `sparrow.nardini` page, `Predictor`, `Polymeric`, `batch_predict`, the alignment module and the `sparrow.properties` module references came out empty, and the AAindex property table was silently dropped. `versioningit` is now a docs requirement, only third-party packages are mocked (`torch`, `tqdm` and `parrot` added), and the AAindex table is built under the same mocks and warns if it cannot be. A build in an environment with only the docs requirements now documents everything, with no warnings.
* Every code block in the guides and the README was run against the current code, and the shown outputs checked. Fixed: a `Protein` guide example that rebound `p` to a six-residue sequence, so later blocks failed; a NARDINI guide example that overwrote `reference`, breaking the next section; outputs and timings that no longer matched (the backend comparison, now with a fixed seed, the backend timings and per-proteome cost, the clustering examples, a `batch_predict` value); and `sparrow.predictor` for `sparrow.predictors` throughout the predictor guide.
* Cross-references to `sparrow.properties.patterning`, `sparrow.properties.windows`, `sparrow.data.aaindex`, the plugin classes and the `sparrow.nardini` modules now resolve; several were documented with `:no-index:`. New reference entries cover `sparrow.sparrow_exceptions`, the residue sets and scales in `sparrow.data.amino_acids`, the shared predictor machinery and the NARDINI constants.
* The development install is `pip install -e ".[test]"`; plain `pip install -e .` leaves out `localcider`, without which the test suite cannot be collected.
* The docs gave their version as 0.0.0, because `conf.py` asked for a distribution called `sparrow` rather than `idptools-sparrow`. They now take it from the git tags through versioningit, as `sparrow.__version__` does, and Read the Docs fetches the tags it needs. The README and the installation guide no longer state a version by hand; the README shows a badge for the latest tag.
* The strict docs build (`sphinx -n -W`) could not report a broken link, because `conf.py` suppressed every reference warning. It now ignores only the type words of numpy-style docstrings and a few third-party types, and fails on anything else.
* A new guide page, *Motifs, Domains and Phosphoisoforms*, documents the ELM, PLAAC, low-complexity-domain and phosphoisoform modules that `Protein.elms`, `plaac_prion_like_domains`, `low_complexity_domains` and `generate_phosphoisoforms` use, which had no API docs. Their docstrings were corrected along the way: the ELM lost/gained/retained functions documented a parameter that does not exist, the phosphoisoform workflow passed a sequence where a `Protein` is needed, and PLAAC's examples could not run.
* The example notebooks were re-run against the current code (`nardini_module`, `nardini_from_protein_objects`, `sparrow_walk_through`, the yeast GIN construction, and `demo2`). Most changes follow from the corrected GIN centroids being the default. The yeast clustering changed more, because its vectors now use the complete windows: SUP35 moves from the Q-patch grammar to a polar/acidic-block one, and the yeast clusters no longer coincide with the human ones by the notebook's own criterion. Its README and `yeast_gin_clusters.npz` are updated to match.
* `AA_PKA` was described as the EMBOSS values, but its lysine pKa is 10.0, as in localCIDER, where EMBOSS uses 10.8. The values are unchanged - the bundled NARDINI+ backgrounds and GIN centroids were built with them - and every description now says so.

### Fixed — NARDINI scores the complete windows only, and the GIN centroids are refit to match

**The omega/kappa patterning statistics now average over the `n - b + 1` complete windows of `b` residues**, as Das & Pappu's kappa and the NARDINI+ notebooks do. Earlier in this cycle sparrow had switched to the `nardini` package's `n - b + 2` windows (`core.py`, v1.1.1), which add one window holding only the last `b - 1` residues but still divide its counts by `b`. That window is an off-by-one — its fractions are understated by construction — so sparrow no longer reproduces it. `test_windows_are_the_complete_windows_only` pins the convention with a hand-worked example, and the transcribed-notebook oracle in `test_nardini.py` uses the complete windows again.

**This matters for GIN, because the published GIN vectors were computed with the extra window**: they agree with an `n - b + 2` recomputation to within Monte Carlo noise (RMS difference 0.013, against a noise floor of 0.012) and not with `n - b + 1` (RMS 0.085). Ruff et al.'s own NARDINI+ Colab notebook therefore assigns complete-window vectors to centroids fit to the other convention. sparrow now bundles **corrected centroids** instead of the published ones:

* The published centroids can no longer be loaded, because they do not match any vector sparrow computes. They are kept, unchanged, in `docs/gin_centroids`, a new page of the documentation that explains the difference and compares them with sparrow's cluster by cluster.
* `GIN_REFERENCES` lists the bundled references, and every function that takes a `reference` — `assign_gin_clusters`, `NardiniResult.gin_clusters`, `Protein.nardini.gin_cluster` / `gin_report`, `gin_cluster_definitions`, `compare_gin_references` — accepts a name in place of a `GINReference`.
* The corrected centroids were made by `devtools/scripts/build_corrected_gin_reference.py`: corrected vectors for the 4,529 human IDRs of 100–300 residues at 100,000 scrambles, then k-means started from the published centroids and run to convergence (4 iterations). Starting from the published centroids keeps every cluster's number and description. A fresh clustering would not: rerunning the published k-means call on the published vectors gives partitions within 0.2% of the published inertia that agree with it at an adjusted Rand index of only 0.37–0.51.
* No centroid moves by more than 0.12% of the published centroid spacing. 47 of the 4,529 clustering IDRs (1.0%) and 679 of all 24,508 human IDRs (2.8%) change cluster; every cluster keeps at least 94% of its IDRs; and the movers sat on a boundary to begin with — median published separation 0.31, against 5.0 for all IDRs, and 92% of them move to their published runner-up. `num_idrs` is recounted over the same 24,508 IDRs.

**Any NARDINI patterning z-score computed with this cycle's earlier `n - b + 2` code will change** — typically by a few hundredths, by more for short IDRs, where one window is a larger share of the total.

### Removed — `sparrow.sequence_analysis.grammar`

Deprecated earlier in this cycle in favour of `sparrow.nardini`, and now gone: `sparrow/sequence_analysis/grammar.py`, `Protein.extract_feature_vector()`, `sparrow.build_grammar_background_from_fasta()` and the grammar module's own bundled human background (`human_idrs_new_grammar_composition_background_f32.npz`). The `'iwd'` backend of `sparrow.nardini` gives the old IWD patterning values to ~1e-15 (the `'kappa'` one has since been removed, as described above), and the migration table in the NARDINI guide maps every old entry point onto its replacement. The legacy backend names `'kappa_cython'` and `'iwd_combined'` existed only for that migration and are no longer accepted.

### Changed — `sparrow.nardini` does each thing once

* **One scoring path for every backend.** `patterning_zscores` used to validate, encode and gate each sequence twice (once itself, once through `patterning_values`), and the `'kappa'` / `'iwd'` backends scored the observed sequence with the single-sequence functions but its scrambles with the batch ones. A single `_score_arrangements` now scores a block of arrangements, and the observed sequence is a block of one, so a value and its null distribution always come from the same code; the scramble loop is shared by all three backends. The random stream is unchanged, so `'kappa'` results are bit-identical to before and `'iwd'` ones move by ~1e-15 (the batch IWD sums by FFT where the single-sequence one loops over pairs).
* `Protein.nardini.gin_cluster()` and `gin_report()` share one assignment helper. `gin_report()` now accepts `reference=` — it previously ignored any reference and always used the default — and raises the same clear error as `gin_cluster()` for `background=None`.
* Dropped `ProteinNardini._resolve_background`, a one-line wrapper over `resolve_background`.

### Documentation — NARDINI claims checked against measurement

* The k-means hyperparameters behind GIN are documented upstream after all (`KMeans(init="random", n_clusters=30, n_init=10, random_state=1)` on the 4,529 IDRs of 100–300 residues, 100,000 scrambles); the clustering docs said otherwise, and now say what they are and why they still do not reproduce the published clusters.
* `'nardini'` and `'kappa'` were described as measuring "the same thing", with z-scores correlating at 0.97–1.00 and differing by at most ~0.2. Re-measured over 63 IDR-like sequences at 4,000 scrambles, the per-feature correlation is 0.88–1.00 (median 0.99), the typical difference 0.07 and the largest about 1. The guide, README and `PATTERNING_BACKENDS` now call them close relatives.
* "Where the reference fit is sound, sparrow's z-scores match it bit for bit" now says what is actually true: identical given the same scrambles, Monte Carlo precision otherwise.
* The example numbers in the NARDINI guide (backend comparison, GIN assignments, cluster sizes) were regenerated with the corrected windows and centroids.

### Added — ruff, ty and a pinned CI environment

* **`ruff check` and `ruff format` gate commits** via pre-commit, and `ty` is available as a manual-stage hook (`pre-commit run ty --hook-stage manual`). Library code is type-clean. Configuration is in `pyproject.toml`; the superseded `[flake8]` and `[yapf]` sections are gone from `setup.cfg`. The tree was reformatted in a single commit, recorded in `.git-blame-ignore-revs`.
* **A new `lint` CI job** runs both, against the dependency set pinned in `devtools/ci-constraints-py312.txt`. That is a pip *constraints* file, so it pins CI without constraining anyone installing sparrow; the `test` matrix stays unpinned and the nightly schedule keeps running it.
* **`localcider` is now declared in the `test` extra.** Two modules import it, one at module scope, so without it `pytest sparrow/tests` failed during collection and no tests ran. A new `dev` extra installs the test dependencies plus pre-commit.

### Changed — dependencies and supported Python versions

* **sparrow now requires Python 3.10 and pins `afrc>=0.4.2`.** These are one decision. afrc 0.4.2 corrected the SAW P(r) grid; earlier releases sized it from chain length alone, truncating the tail of the distribution and biasing the mean end-to-end distance low by an amount that grows with the prefactor — on a 40-mer, prefactor 8.0 moves 67.589 → 68.166 Å. afrc 0.4.2 requires Python 3.10, and the newest 3.9-compatible release still carries the old grid, so supporting 3.9 would have meant shipping knowingly biased SAW numbers. **Any SAW value recorded against afrc < 0.4.2 carries that bias.** The CI matrix drops its 3.9 leg.
* **The distribution is renamed `sparrow` -> `idptools-sparrow`.** Plain `sparrow` on PyPI belongs to an unrelated project, so the old metadata could never have been published. **The import name is unchanged** — `pip install idptools-sparrow`, then `import sparrow`, matching `idptools-parrot`. Nothing in sparrow resolves itself by distribution name and the version still comes from `sparrow/_version.py`, so this affects packaging only.
* **PARROT now comes from PyPI** as `idptools-parrot>=1.7.7`, rather than a bare git URL that resolved to a different commit on every install. The pieces sparrow uses are unchanged between the two. 1.7.5 was marked as not for Python 3.12 and newer, so `pip` refused to install it there; 1.7.7 has no such limit.
* **`build_background()` accepts either `protfasta` return shape.** It assumed the name-to-sequence mapping and failed with an opaque `AttributeError` if a caller forwarded `return_list=True`; it now iterates either, matching `sparrow.read_fasta`.

### Fixed — crashes in public API

* **Two `Polymeric` SAW accessors raised `AttributeError` for every input.** `get_saw_end_to_end_distribution()` and `get_nudep_saw_end_to_end_distribution()` called `end_to_end_distribution` on the afrc model objects, which expose `get_end_to_end_distribution`. The sibling call in the same module already used the correct name, so this was a typo rather than an afrc API change; all eleven afrc calls have now been checked.
* **`SequenceAlignment(...)` raised `ValueError` on construction with default arguments**, so the class was unusable. sparrow defaulted `medoid_threshold` to `0`, overriding pyFAMSA's own default of 2000 — and `0` means "always use medoid seeding", not "off", which pyFAMSA rejects for any threshold below its `medoid_seeds` (100). It now defaults to `None` and is only forwarded when set, leaving pyFAMSA's default in place rather than restating a number that can drift upstream.
* **`SequenceAlignment.construct_msa()` and `.alignment` were annotated `-> Aligner`** but return a `pyfamsa.Alignment`, which the docstring already said; iterating the result — as `save_msa()` and `display_msa()` both do — contradicted the annotation. `tree_heuristic` is now annotated `Literal["medoid", "parttree"]`; pyFAMSA's own stub declares `"part"`, which its runtime rejects.
* **The Codecov upload had silently stopped working.** The workflow pinned `codecov/codecov-action@v1`, which uses the uploader Codecov has retired, and passed `file:` — an input removed in v4. It is now `@v7` with `files:` and `use_oidc: true`, which also works for fork PRs, since those cannot read repository secrets. `actions/checkout` moved from v1 to v4.

### Fixed — missing and fragile tests

* **`test_polymeric.py` was a zero-byte file**, which is why two crash-on-every-input bugs in public API went unnoticed. It now pins both, asserting real distributions rather than merely that the call does not raise, and that `prefactor` and `nu` participate in the memoization key.
* **`sparrow/tests/test_alignment.py` is new.** `SequenceAlignment` had no tests at all, which is why a constructor that raised for every caller shipped. It covers construction with defaults, gap padding with sequences preserved, caching, FASTA round-trip, and that the `guide_tree` / `tree_heuristic` annotations match what pyFAMSA accepts at runtime.
* Two `test_polymeric.py` cache-key assertions compared probability arrays with `np.allclose`, which assumes both calls return the same grid length. Under afrc 0.4.2 the grid depends on the prefactor, so the lengths differ and `np.allclose` raises instead of reporting a difference. They now compare the probability-weighted mean, which is grid-independent.
* `test_regressions.py::test_protein_property_matches_nardini_feature` demanded bit-equality between `Protein` properties and their NARDINI+ counterparts. `physical_properties.fraction_in_set` sums per-residue fractions to preserve the exact floats the bundled backgrounds and centroids were built against, and floating-point addition is not associative — so residue-set *order* changes the last bit. `amino_acids.ARO` is `['Y', 'W', 'F']` where NARDINI+ uses `tuple("FWY")`, putting "Frac Aromatic" 1 ULP apart. Agreement is now asserted within 2 ULP, which still rejects any relative error above ~5e-16.

### Added — `sparrow.patterning.vectorized`

Pure-NumPy reimplementations of the compiled patterning routines, as a step towards dropping the Cython extensions. Every public Cython entry point except `patterning_percentile` now has a signature-compatible twin:

| Cython | NumPy |
|---|---|
| `kappa.calculate_sigma` / `calculate_delta` / `kappa_x` | same names in `vectorized` |
| `iwd.calculate_average_inverse_distance_from_sequence` | same name |
| `iwd.calculate_average_inverse_distance_charge` | same name |
| `iwd.calculate_average_bivariate_inverse_distance_charge` | same name |
| `scd.compute_scd_x` / `compute_shd` | same names |
| `patterning.patterning_percentile` | same name — but see the seed note below |

Plus batch entry points with no Cython equivalent — `kappa_x_batch`, `kappa_from_ternary_batch`, `iwd_batch`, `ternarize_winged_batch` — which score a whole stack of sequences per call.

**Faster, mostly through better algorithms rather than vectorization alone.** IWD's pairwise `1/|i-j|` sum is the autocorrelation of the occupancy mask (one FFT instead of an explicit pairwise loop); SCD reduces to a `sqrt(d)`-weighted autocorrelation of the charge sequence, `O(n log n)` instead of `O(n²)`; SHD has a sum rather than a product in its numerator, so it collapses to prefix sums, `O(n)` instead of `O(n²)`. Measured against the extensions: `compute_shd` at L=5000 is **1779x** faster (393 ms → 0.22 ms), `compute_scd_x` 53x, single-call `kappa_x` 3x, and batched scramble scoring 18–28x at L=1000.

**Accuracy.** IWD, SCD and SHD are double precision on both sides and agree to ~1e-13. The kappa routines carry their intermediates in C `float` in the Cython code and `float64` here, so they agree to ~1e-6 — and the NumPy value is the more accurate one. `test_patterning_vectorized.py` (36 tests) pins this, including a test that replays the Cython arithmetic in single precision to demonstrate the residual gap is the compiled code's precision, not an error in the port.

**`patterning_percentile` and its seed.** The compiled version draws shuffles from C's `rand()`, whose algorithm the C standard leaves implementation-defined — so its seed-to-result mapping was never portable across platforms or libc versions to begin with. The NumPy version uses NumPy's generator, so the same `seed` gives a different, statistically equivalent set of shuffles. The *statistic* is unchanged: on identical arrangements the two agree to 1.6e-6 (the compiled code's precision), and percentiles from the two agree to within Monte Carlo sampling error. Verified by a paired test on identical arrangements plus a KS comparison of the two null distributions — the latter only agrees once both are snapped to the true discrete lattice, because the compiled version accumulates in float32 and splits genuinely-tied values into slightly different floats. It is also ~5x faster.

### Changed — `Protein` and `scaling_parameters` now use the NumPy patterning metrics

`sparrow.protein.Protein` and `sparrow.polymer.scaling_parameters` now call `sparrow.patterning.vectorized` instead of the compiled extensions. Measured effect on user-facing values:

| value | shift | speed (L=3000) |
|---|---|---|
| `Protein.kappa`, `compute_kappa_x` | ≤ 6e-06 | 3.33 ms → 0.23 ms (15x) |
| `Protein.SCD` | ≤ 5e-14 | 2.82 ms → 0.08 ms (34x) |
| `Protein.SHD` | ≤ 2e-14 | 138.85 ms → 0.14 ms (**967x**) |
| `compute_iwd` and the charge-weighted IWD variants | ≤ 7e-16 | — |

The kappa shift is single-precision arithmetic being replaced by double, so the new values are the more accurate ones; expect agreement with previously-stored kappa values to about six significant figures rather than exactly. All existing stored-reference tests (`test_kappa.py`, `test_iwd.py`, `test_scd.py`, `test_scd_shd_formula.py`, `test_protein_api.py`, `test_sparrow_vs_localcider.py`, `test_polymeric.py`) pass unchanged at their existing tolerances.

### Removed — the Cython extensions; sparrow is now pure Python

The four `.pyx` extension modules are gone. `sparrow.patterning.kappa`, `iwd`, `scd` and `patterning` are now thin pure-Python modules re-exporting from `sparrow.patterning.vectorized`, so **every existing import keeps working unchanged**.

Consequences:

* **No compiler needed.** `pyproject.toml` no longer requires `cython` (at build time or runtime) or build-time `numpy`, and `setup.py` is reduced to a stub. The build now produces a `py3-none-any` wheel instead of a platform-specific one.
* **Upgrading an existing checkout requires deleting stale artifacts**: `rm -f sparrow/patterning/*.so sparrow/patterning/*.c`. Python resolves extension modules before source modules, so a leftover `kappa.cpython-*.so` would shadow the new `kappa.py` and silently keep running the old compiled code. Noted in the README and install guide.
* Editor autosave files (`#file#`, `.#file`, `*~`) are now excluded from the distributions via `[tool.setuptools.exclude-package-data]` — MANIFEST.in cannot express this, since `#` starts a comment there.

**Validation was preserved rather than dropped.** The cross-checks in `test_patterning_vectorized.py` compared against the extensions, which would have become self-comparisons once the shims were in place. Before deleting, the original `.pyx` sources were rebuilt in isolation and used to capture 400 randomly-generated golden cases — every metric, both kappa flatten modes, the charge-weighted IWD variants, custom SCD groups, and the deterministic half of `patterning_percentile` — into `sparrow/tests/test_data/cython_patterning_golden_v1.npz` (86 KB). The tests now assert against that fixture, so the agreement with the compiled implementation stays pinned permanently and independently of whether it exists.

### Added — `Protein.nardini`, and NARDINI results are NumPy by default

**`Protein.nardini`** is a first-class accessor for single-sequence NARDINI work, cached and memoized per option set:

```python
p.nardini.vector(seed=42)        # 90-feature NARDINI+ vector
p.nardini.patterning(seed=42)    # just the 36 patterning z-scores
p.nardini.composition()          # just the 54 compositional z-scores
p.nardini.gin_cluster(seed=42)   # nearest published human GIN grammar
print(p.nardini.gin_report(seed=42))
```

Compositional z-scores need a reference IDR set and there is nothing to build one from for a single protein, so these default to the bundled published human IDRome background — which is also the space the GIN centroids live in. Override with a species key, an `.npz` path, or a `NardiniBackground`. The patterning half never uses it.

**Nothing returns a DataFrame by default any more.** Results are plain NumPy arrays, optionally wrapped in one of two deliberately thin containers — `FeatureVector` (one sequence) and `FeatureTable` (several) — whose only job is to let you address a feature by name rather than by index: `v["Frac K+R"]`, `table["pol-neg"]`, `table.row("IDR1")["Frac K+R"]`, plus `.values`, `.names`/`.column_names`, `.to_numpy()` and `.to_dict()`. Filtering, sorting, reshaping and export are left to NumPy and pandas rather than reimplemented.

* `NardiniResult.to_table()` / `.vector(name)` replace `.to_dataframe()` as the default view.
* `GINAssignment.records()` returns plain dicts and replaces `.to_dataframe()` as the default.
* `gin_cluster_definitions()` now returns a list of dicts; pass `as_dataframe=True` for the old behaviour.

`.to_dataframe()` still exists everywhere for anyone who would rather have pandas — it is opt-in rather than gone.

**Fixed: pandas was an undeclared dependency.** `sparrow.sequence_analysis.elm` imported it at module level, so `import sparrow` required pandas despite it never appearing in `pyproject.toml` — sparrow only worked because pandas happened to be installed. It is now declared in `dependencies`, and imported lazily at the few points that actually build a DataFrame rather than at import time. The ELM class table is parsed with the standard library instead (new `read_elm_table()`, which returns a header and a list of rows); `generate_elm_df()` is unchanged for callers who want the DataFrame.

### Added — GIN typicality diagnostics

Nearest-centroid assignment never abstains, so every sequence gets a label including ones that look nothing like a human IDR. `GINAssignment` now reports:

* **`composition_rms_z`** — the direct answer to "is this anything like a human IDR?". The 54 compositional features are standardized against the reference IDRome, so a member of that population has z ~ N(0,1) per feature and an RMS near 1. Measured: real and simulated IDRs 0.6–0.9, uniformly random sequence 1.6, homopolymers and other extremes 3–13. Computed before clipping so it is not capped.
* **`n_saturated`** — how many of the 90 features were pinned at the ±3 clip. A clipped feature contributes identically to every centroid distance, so it cannot discriminate between clusters; all 30 centroids lie within −2.32 to 2.99.
* **`is_typical`** — a coarse triage screen combining the two, plus a prose explanation from `Protein.nardini.gin_report()`.

Note that *distance to the nearest centroid is not usable as an absolute measure of typicality*, and an earlier draft of this that used it was wrong: in 90 dimensions even a perfectly ordinary z-vector sits about five times further from its nearest centroid than the centroids sit from each other, because centroids are cluster means rather than members. Distances remain meaningful compared between sequences, and `GINReference.separation_scale` documents the pitfall.

### Added — `sparrow.nardini`

A new module implementing the [NARDINI](https://www.sciencedirect.com/science/article/pii/S0022283621006100) and NARDINI+ analyses natively in sparrow, reproducing the analysis performed by the NARDINI+ Colab notebook. Three entry points:

* `build_background(source, ...)` estimates the mean and standard deviation of the 54 NARDINI+ compositional features over a reference set of IDRs, supplied as a FASTA file, a dict, or any iterable of sequences / `Protein` objects. Statistics accumulate online (Welford), so memory does not scale with the size of the IDRome. Backgrounds carry provenance `metadata` and save/load as `.npz` (`NardiniBackground.save` / `.load`). Alternatively, `load_reference_background(species)` returns a published per-species IDRome background bundled with sparrow (`human`, `mouse`, `rat`, `xenopus`, `fly`, `zebrafish`, `yeast`, `worm`, `arabidopsis`).
* `nardini_vectors(sequences, background=..., ...)` returns a `NardiniResult` holding the 90-feature NARDINI+ z-score vector per sequence: 36 patterning features z-scored against per-sequence scrambles, plus 54 compositional features z-scored against the background. `background` is optional — omit it for the 36 patterning features alone, which need no reference set. `NardiniResult` exposes `.zscores`, `.to_dataframe(raw=False)` and `.top_features(name, n)`.
* `assign_gin_clusters(result)` — also reachable as `result.gin_clusters()` — assigns each sequence to one of the 30 published human GIN clusters of shared molecular grammar (`'D/E-tracts'`, `'S patches'`, `'Well-mixed P and G'`, ...) by nearest centroid in ±3-clipped z-score space. Returns a `GINAssignment` with the cluster, its published description, the centroid distance, and the `separation` from the runner-up cluster as a confidence measure, plus `.ranked_clusters(name, n)` for the alternatives when that separation is small. `gin_cluster_definitions()` returns the 30 published descriptions and IDR counts.

Supporting public API: `patterning_zscores()`, `patterning_values()`, `composition_values()`, `composition_matrix()`, `load_gin_reference()`, `resolve_backend()`, the `TYPES_8` / `TYPES_9` residue groupings, and the feature-name helpers.

**Selectable patterning statistics.** The 36 patterning features can be computed three ways via `backend`:

* `'nardini'` (default) — the published NARDINI omega/kappa window asymmetry. Required for GIN cluster assignment.
* `'kappa'` — sparrow's generalized kappa (`kappa_x`), normalized against the maximally-segregated sequence and bounded 0–1. (Since removed, as described above.)
* `'iwd'` — sparrow's inverse-weighted distance, a clustering metric that ignores `blob_size`.

The latter two are ports of the `kappa_cython` and `iwd_combined` backends from `sparrow.sequence_analysis.grammar` and reproduce its values **exactly** (verified bit-for-bit across a range of sequences); the legacy names are accepted as aliases. Only the patterning block is affected — the compositional block is identical across backends. The choice is recorded as `result.backend`, and `assign_gin_clusters()` refuses anything but `'nardini'`, since the published centroids are defined in that statistic's space and another backend would yield plausible-looking but meaningless cluster labels.

All three backends are vectorized over scrambles and cost about the same: at L=1000 and 2,000 scrambles, 0.49 s / 0.43 s / 0.37 s for nardini / kappa / iwd. The `kappa` and `iwd` backends originally delegated to the Cython extensions and were 9–22x slower (11.05 s and 4.77 s respectively at L=1000); they now use `sparrow.patterning.vectorized`. As a consequence their values agree with `sparrow.sequence_analysis.grammar` to ~1e-6 rather than bit-for-bit, because grammar goes through the single-precision Cython path while these use double — the NumPy value being the more accurate of the two. The `test_ported_backends_match_grammar` assertion was relaxed from `array_equal` to a 1e-5 relative tolerance to match.

### Deprecated — `sparrow.sequence_analysis.grammar`

Superseded by `sparrow.nardini`, which computes a strict superset of its features. `grammar.compute_feature_vector()`, `grammar.compute_composition_background_stats()`, `Protein.extract_feature_vector()` and `sparrow.build_grammar_background_from_fasta()` now emit a `DeprecationWarning` and will be removed in a future release. They continue to work unchanged in the meantime.

Migration is documented in the NARDINI guide. Two notes: the `'kappa'` / `'iwd'` backends reproduce the old patterning values exactly so those numbers do not move, but the two modules bundle *different* human IDR backgrounds (mean `Hydrophobicity` 3.81 vs. the published 3.41, `FCR` 0.24 vs. 0.27), so compositional z-scores will shift unless you rebuild your own background with `build_background()`.

**Bundled reference data.** `sparrow/data/nardini/` now holds the GIN centroids (30 × 90; since refit, as described above), the human cluster definitions, and the nine per-species compositional backgrounds. These come from the [GIN resource](https://github.com/kierstenruff/RUFF_KING_Grammars_of_IDRs_using_NARDINI-) under its MIT licence and **must be cited** (Ruff et al. 2026) — see `sparrow/data/nardini/SOURCES.md` for full provenance. Bundling rather than downloading at runtime (as the notebook does) means analyses are reproducible offline and pinned to a known version. `devtools/scripts/build_nardini_reference_data.py` rebuilds them from the canonical sources, and verifies the upstream feature ordering still matches sparrow's own definitions before writing anything.

Notes on the implementation:

* **No new dependencies.** The four features the reference notebook takes from localCIDER (`Frac Chain Expanding`, `Disorder Promoting`, `Iso point`, `PPII`) are implemented directly and agree with localCIDER to floating-point noise. The Hilser PPII scale, side-chain pKa values (EMBOSS's, except lysine at 10.0 rather than 10.8, as in localCIDER), and the disorder-promoting and chain-expanding residue sets were added to `sparrow.data.amino_acids`.
* **Verified against the reference.** The patterning statistics are bit-identical to a direct transcription of the notebook algorithm across hand-picked and randomly-generated sequences; that transcription is kept in `sparrow/tests/test_nardini.py` as a permanent oracle.
* **20-40x faster patterning.** The asymmetry calculation is vectorized over scrambles by reducing each sequence to an integer type-label array (the groupings are exact partitions of the 20 amino acids) and deriving all window counts from one cumulative sum. A 1000-residue IDR at the published 100,000 scrambles takes ~15 s rather than ~9 min, so the notebook's limits of 20 sequences and 1000 residues are unnecessary.
* **More robust gamma fitting.** Each scramble distribution is summarized with a maximum-likelihood 3-parameter gamma fit, as in the reference. `scipy.stats.gamma.fit` is unreliable on these distributions: it raises `FitError` on some inputs (which aborts the reference implementation outright) and on others converges to a local optimum whose moments do not describe the data — a fitted mean 6x and variance 170x the sample values was observed, silently collapsing one z-score from ~12.6 to ~0.4. Fits are now sanity-checked against the sample moments and rejected when they disagree, which makes the z-scores stable across seeds and scramble counts. Where the reference fit is sound, results match it bit for bit.
* **GIN assignments match the reference exactly**, including all 30 centroid distances per sequence. The only deliberate difference is cosmetic: the notebook computes the runner-up gap using `100` as a sentinel value, so a true gap above 100 would be reported as exactly 100; sparrow reports the true gap. No clipped z-vector reaches a separation that large, so in practice the numbers are identical.
* Sanity check on the assignment: designed test sequences land in the semantically matching published clusters — a D/E tract in `'D/E-tracts'`, a poly-Q in `'Q-tracts'`, an S-rich sequence in `'S patches'`, a K-block sequence in `'K blocks'`.

### Added — example notebooks for NARDINI

Two executed notebooks in `examples/`, both worked through on a real human IDR (BARD1, whose disordered regions are located with sparrow's own disorder predictor rather than hard-coded):

* `nardini_from_protein_objects.ipynb` — the single-sequence interface via `Protein.nardini`: reading a `FeatureVector`, the residue typesets, why some patterning features are exactly zero, the compositional half and the choice of background, GIN assignment, and when a GIN label should not be believed.
* `nardini_module.ipynb` — the batch interface: building and saving your own compositional background, `nardini_vectors()` over a set, the `NardiniResult` and `FeatureTable` surfaces, GIN assignment across a dataset with the typicality diagnostics, and reading from FASTA.

Writing them surfaced three bugs, below. All three were cases where the documented behaviour was right and the implementation was not.

### Changed — nardini no longer computes anything twice

Following on from the four properties below, every remaining compositional quantity NARDINI+ computes now comes from the same code `Protein` uses. Audited feature by feature rather than by inspection: of the 50 features with a `Protein` counterpart, **49 are now bit-identical** and the 50th differs deliberately (below).

* The 20 amino acid fractions come from `calculate_parameters.calculate_aa_fractions`; the grouped fractions, FCR, NCPR, hydrophobicity and the R/K and E/D ratios from `sequence_analysis.physical_properties`; the 20 patch features already came from `sequence_analysis.patching`. `Protein.FCR`, `fraction_positive/negative/polar/aromatic/aliphatic` and `NCPR` now delegate to the same functions rather than re-summing inline.
* New `p.RK_ratio` and `p.ED_ratio` (`log10` with a +1 pseudo-count), which previously existed only as NARDINI features. They split residue pairs that share a formal charge but behave differently.
* On the patterning side there was never any duplication to remove: the `'kappa'` and `'iwd'` backends already call `sparrow.patterning.vectorized`, and the NARDINI omega/kappa window asymmetry is implemented once, in `sparrow.nardini.patterning`, because nothing else in sparrow computes it.

**`Protein` values shift by at most 5.6e-17**, and nardini's do not move at all. That asymmetry is deliberate: the bundled backgrounds and GIN centroids are defined against the NARDINI values, so those are the ones that had to be preserved bit for bit — verified against a 305-sequence snapshot taken before the refactor, compared with `array_equal`. The shift affects `FCR`, `fraction_aliphatic`, `fraction_aromatic` and `fraction_polar` on roughly a fifth of sequences.

The cause is worth recording, because it looks like a bug and is not: CPython 3.12 gave `sum()` compensated (Neumaier) summation for floats, while `Protein` accumulated in a manual `for` loop. Same residue sets, same order, same inputs — the loop was simply the less accurate of the two. Delegating adopts the better value.

**One feature deliberately still differs.** NARDINI+ counts cysteine as polar (`'Frac Polar'` = QNSTGCH); `Protein.fraction_polar` does not (GHNQST). The gap equals the cysteine fraction in 400/400 test sequences. Both conventions are in use, and the published reference data is defined against the NARDINI one, so the definitions are kept side by side and documented in both guides rather than silently reconciled — they share an implementation and differ only in the residue set. A test asserts the gap is exactly the cysteine content, so if either drifts for another reason it fails.

Two further tests guard the arrangement: one checks every shared feature against its `Protein` property, the other asserts `composition_values()` contains no residue-set arithmetic of its own, since the realistic regression is someone re-inlining a formula and the two quietly diverging.

### Changed — four compositional features are now `Protein` properties

`'Frac Chain Expanding'`, `'Disorder Promoting'`, `'Iso point'` and `'PPII'` were implemented inside `sparrow.nardini.composition`, which made them reachable only through a NARDINI+ vector even though they are ordinary sequence properties. There is now one implementation, in `sparrow.sequence_analysis.physical_properties`, read by both:

```python
p.fraction_chain_expanding      # 'Frac Chain Expanding'
p.fraction_disorder_promoting   # 'Disorder Promoting'
p.isoelectric_point             # 'Iso point'
p.PPII_propensity               # 'PPII'
p.charge_at_pH(5.5)             # the charge isoelectric_point bisects to zero
```

`charge_at_pH()` comes along for the ride, since it was the machinery behind the pI and is generally useful — note it differs from `NCPR`, which counts formal charges and assumes full ionization, whereas this applies Henderson-Hasselbalch with side-chain pKa values (EMBOSS's, except lysine at 10.0 rather than 10.8) and so also sees H, Y and C.

**The values are bit-identical, not merely close**, which was the constraint that shaped the refactor: the bundled per-species backgrounds and GIN centroids are defined against these exact numbers, so a shift in the last decimal place would silently move every compositional z-score and every centroid distance. Verified across 305 sequences before and after — the full 54-feature matrix compares equal under `array_equal`, not just `allclose`. That required care in one place: the fraction features sum per-residue fractions (`a/n + b/n`) rather than dividing a summed count (`(a+b)/n`), and those are not always the same float, so `fraction_in_set()` preserves the original summation order and says why.

`charge_at_pH` and `isoelectric_point` remain importable from `sparrow.nardini.composition` as re-exports, so nothing that used them breaks. New tests pin the Protein-property/NARDINI-feature equality per feature, and assert that nardini still delegates rather than carrying its own copy.

### Documentation

The NARDINI guide, the examples page, the README and the notebooks now cover everything above:

* The compositional feature list in the NARDINI guide now maps each feature onto its `Protein` equivalent, and `examples/nardini_from_protein_objects.ipynb` demonstrates the equality directly — including the deliberate `'Frac Polar'` / cysteine exception, shown numerically. Both make the point that what NARDINI+ adds over reading those properties one by one is the z-scoring.
* `sequence_analysis/physical_properties.py` gained a real module docstring. It had only `##` comments, which autodoc cannot render, so the rendered page jumped straight from the heading to the first function — unhelpful for what is now the shared home for these calculations.
* **The AAindex reference table now cites its sources.** The auto-generated table of all 569 shipped indices (regenerated from the bundled database on every build, so it cannot drift) used only 3 of the 7 metadata fields available. It gained a **Source** column carrying the journal citation and a PubMed link — 452 of the 569 resolve to a PMID; one entry records a literal `PMID:` with no number and falls back to the journal rather than emitting a broken link. The introduction now explains each column, notes that several near-identical descriptions cover scales derived quite differently (so the source is worth checking), and shows how to filter the list programmatically instead of scrolling 569 rows.
* A programmatic audit of `Protein`'s public surface against the guide: all 45 members are documented, as are all 16 `physical_properties` functions.
* **New `sparrow/nardini/architecture.md`** describing how the module's files interoperate and how they connect to `Protein` — the dependency layering, which module owns which half of a vector, why `composition.py` is an assembler rather than an implementation, and the four invariants that are not obvious from any single file (frozen compositional values, content-derived seeds, backends that must not be mixed, background-independent patterning). Every structural claim in it was verified against the actual imports rather than written from memory. Shipped in the wheel so the pointer from the package docstring resolves for an installed copy.
* **Module docstrings brought back in line with the code.** Several had drifted: the package docstring still showed `to_dataframe()` as the default view and did not mention parallel computation or clustering; `gin.py` said it "does not re-cluster anything" without pointing at the module that does; `composition.py` described features it no longer implements itself; `background.py` did not mention the quality warning it now emits; `protein_interface.py` omitted `gin_report()` and the memoization; `vectors.py` documented neither the seeding guarantee nor the backend recording, both of which other modules depend on.

* `docs/examples.rst` gained a worked proteome walkthrough — FASTA → parallel vectors → cached reads → GIN — plus pointers to the two executed notebooks, which it had never mentioned.
* `examples/nardini_module.ipynb` gained sections on parallel computation and on deriving your own grammars. The clustering demo plants four grammars (D/E tracts, poly-Q, S-rich, K blocks) and recovers all four 10/10; matching them against the published reference pairs them with `'D/E-tracts'`, `'Q-tracts'` and `'K blocks'` from centroid geometry alone. The distances are nonetheless far above the published centroid spacing, because designed sequences sit far from anything in the human IDRome — the guide and the notebook both now make that distinction explicit, since "recognisably analogous grammar" and "same coordinates" are not the same claim.
* The warning hierarchy (`SparrowWarning`, `BackgroundQualityWarning`, `ClusteringQualityWarning`) is documented as a reference section with the filtering recipe; `ClusteringQualityWarning` had not been named in the docs at all.
* The feature summaries in `README.md` and `docs/index.rst` described only the original NARDINI surface, with no mention of GIN clustering or parallel computation.

### Documentation — working with the contents of your own clusters

The "building your own clusters" section now covers what you actually do once you have a reference: read cluster sizes off `reference.num_idrs` (or `definitions()`), group an assignment's records by cluster to get the members, iterate clusters and then the IDRs within each, filter on the diagnostics while iterating, and get back to the sequences or `Protein` objects behind the names.

It also flags a distinction that is easy to trip over: `reference.num_idrs` records how many sequences *formed* each centroid, whereas assigning a set gives that set's distribution across the same centroids. They coincide only when you assign back exactly what you clustered — verified with an example where clustering 8 per cluster and then assigning a different 3 per cluster gives, correctly, different numbers.

### Fixed — `nardini_vectors()` silently swallowed unknown keyword arguments

It forwards `**read_fasta_kwargs` to `protfasta.read_fasta`, but only when `sequences` is a filename; with any other input those keywords vanished without a word. That is how `nardini_vectors(..., num_workers=16)` — the argument is `n_processes` — came to run at exactly the speed of `num_workers=1`, with nothing to indicate the request had been ignored. Measured: `num_workers` 1 vs 16 gave 7.01 s vs 7.02 s, where `n_processes` 1 vs 8 gives 7.11 s vs 1.11 s.

Unknown keywords now raise, with a suggestion where there is an obvious one (`n_procs` → "Did you mean 'n_processes'?"), an explicit pointer to `n_processes` for anything worker- or thread-shaped, and a note that FASTA options only apply when reading from a file. Genuine `protfasta` options still work when `sequences` is a filename. `nardini_proteins()` was never affected — it has no catch-all.

### Added — `nardini_vectors(n_processes=...)`

`nardini_vectors()` can now compute across processes, not just `nardini_proteins()`. Default is 1, so nothing spawns unless asked — which matters because `Protein.nardini` calls this for a single sequence. On 64 IDRs at 10,000 scrambles: 22.1 s serial, 11.5 s on two processes, 5.9 s on four, 3.3 s on eight (6.8x), and **bit-identical to serial at every process count and chunk size**, because a sequence's seed comes from its own text rather than its position in the batch.

The pool handling, chunking and per-sequence error isolation were extracted from `nardini_proteins()` into a shared `score_in_parallel()`, so there is one implementation rather than two that can drift. Results are reassembled in the caller's order, not the order workers finished in; parallel mode requires unique sequence names, since results are matched back up by name, and says so if they collide.

Use `nardini_proteins()` when you want `Protein` objects back or need `on_error='skip'`; use `nardini_vectors(n_processes=...)` when you just want the matrix.

### Documentation — `'nardini'` and `'kappa'` measure the same thing

Clarified in the guide, the `patterning` module docstring and the README, because the naming invites exactly the wrong conclusion. `'nardini'` z-scores **delta**, the unnormalized mean squared deviation of the per-window asymmetry from the whole-sequence asymmetry. `'kappa'` z-scores delta divided by `delta_max`, the delta of the most segregated arrangement of the same composition.

**Those are the same quantity once z-scored.** `delta_max` depends only on composition, scrambling preserves composition exactly, and so `delta_max` is the same constant for a sequence and for every member of its null distribution — verified: it takes exactly one distinct value across a sequence and 200 scrambles of it. A constant cancels out of a z-score.

They are close but not bit-identical, for reasons unrelated to the normalization: `kappa_x` scores a *winged* (end-padded) array, changing which windows exist, and caps values at 1. Measured across five sequence types at 4,000 scrambles, per-feature z-scores correlate at 0.97–1.00, differ by at most ~0.2, and agree in sign for 31 of 32 evaluated features.

So `'kappa'` is documented as being **for completeness** — reproducing results from the deprecated `sequence_analysis.grammar`, and offering the bounded form — not because it reports anything `'nardini'` does not.

### Changed — patterning is 2-3x faster

Profiling the scramble path found real waste rather than a need for cleverness. Measured at 10,000 scrambles, best of three interleaved runs:

| backend | L=200 | L=500 | L=1000 |
|---|---|---|---|
| `nardini` (default) | 2.13x | 2.44x | 2.75x |
| `kappa` | 1.22x | 1.20x | 1.21x |
| `iwd` | 1.12x | 1.18x | 1.13x |

The gain grows with sequence length, because the wasted work scaled with the number of windows.

* **Unevaluated features were being computed and then discarded.** A feature is only scored when its residue types clear `min_fraction`, and a typical IDR clears about 15 of 36 — but all 36 were computed and the rest zeroed afterwards. `_asymmetries_from_counts` now takes the mask. This was the single biggest saving, in the stage that was two thirds of the runtime.
* **Window counts covered all 8 residue types** when only the ~5 appearing in an evaluated feature are ever read. They are now restricted, computed one type at a time into a single reused buffer rather than allocating an `(n, 8, L)` cube, and accumulated in `int16` rather than `int32`.
* **Permutation by `argsort` of uniform randoms** — `O(n log n)` plus two large temporaries — replaced with `rng.permuted`, an `O(n)` Fisher-Yates shuffle into a preallocated buffer. This was the largest single stage once the above landed.
* In `sparrow.patterning.vectorized`, `_delta_from_ternary` counted the `+1`s and `-1`s separately, materializing two boolean masks and two `int64` count arrays. The ternary encoding gives both quantities the asymmetry actually needs — `a - b` is the window sum of the ternary array, `a + b` the window sum of its non-zero indicator — so it now takes two cumulative sums over narrow types instead. Worth about 1.15x on `kappa_from_ternary_batch`.

**The first two produce bit-identical output**, verified against a worktree of the previous commit with `array_equal`. The permutation change does not: it consumes randomness differently, so a given `seed` now yields a different — statistically equivalent — set of scrambles. Checked rather than asserted: across 40 seeds, mean `|z|` moves from 1.2257 to 1.2262, the largest per-feature mean shift is 0.30 seed-to-seed standard deviations, and no feature's two-sample KS test falls below p = 0.165. As with `patterning_percentile`, do not compare a stored z-score against a freshly computed one; recompute instead.

**Fixed along the way:** `rng.permuted` returns an F-contiguous array when handed a broadcast view, and pocketfft takes a different path on non-C-contiguous input — enough that identical rows in one call came out differing in the last bit. That turned an IWD null which should be an exact point mass into one with ~1e-16 of spread. Both scramble loops now permute into C-ordered buffers, and `iwd_batch` calls `ascontiguousarray` so its results no longer depend on the caller's memory layout at all.

### Added — `nardini_proteins()`, a whole proteome in parallel

`nardini_proteins()` takes sequences or `Protein` objects, computes every NARDINI+ vector across multiple processes, and returns Protein objects with the results already attached — so `p.nardini.vector(...)` afterwards is free rather than recomputed. Input and output shapes match: a dict returns a dict with the same keys, anything else a list in input order. Sequences become new Protein objects; Protein objects passed in are populated **in place** and handed back. Mixed input works.

Measured on 160 IDRs at 1,000 scrambles: 18.7 s serial → 9.8 s (2 processes) → 5.1 s (4) → **2.7 s (8), a 6.9x speed-up**.

**Parallelism does not change the numbers**, and that is not an accident — it rests on the seeding fix above. Because per-sequence seeds derive from the sequence rather than its batch position, results are independent of chunking, process count and completion order. The parallel result is bit-identical to the serial one and to what each Protein computes alone; the tests assert exactly that across process counts, chunk sizes and both start methods. Nothing about the calculation is reimplemented — the work is chunked through the ordinary `nardini_vectors`, so there is no second code path to drift.

`on_error='skip'` drops sequences NARDINI cannot score (non-standard residues, too short) and warns with a summary, rather than losing an hours-long run to one malformed entry. A failing chunk is retried one sequence at a time, so a bad sequence never costs more than itself.

**Start method.** sparrow defaults to `fork` where it exists (Linux, macOS) rather than the platform default. Under `spawn` every worker re-imports the calling `__main__`, so a script calling this at module level calls it again in each worker — recursively spawning, which is a fork bomb rather than an error message, and a Jupyter notebook has no `__main__` guard available at all. `fork` re-imports nothing. As a backstop on `spawn` platforms, sparrow detects that it is running inside a worker and computes serially instead of building a nested pool, so the worst case is wasted work rather than a runaway process.

### Fixed — `patterning()` recomputed work it already had

`ProteinNardini.patterning()` keys its cache on `background=None`, since the patterning half needs no background. But that made it miss whenever the cached result had been computed *with* a background — so it re-ran the scrambling, which is essentially the entire cost. Anyone calling `patterning()` after `vector()`, or after `nardini_proteins()` had populated a proteome, paid for it twice. The patterning block is genuinely background-independent (verified: identical against the human and yeast backgrounds and against `patterning()` alone), so any cached result with matching patterning options now satisfies the call.

### Added — build your own GIN-style clusters

`sparrow.nardini` could only *assign* sequences to the 30 published human grammars. `build_gin_reference()` now does the other half — it runs the same procedure (clip to ±3, then k-means) over your own vectors and returns a `GINReference` that `assign_gin_clusters()` accepts in place of the bundled one. That is what you want for a non-human proteome, a filtered sub-proteome, or a designed library, where forcing sequences onto human grammars is the wrong move.

* **Any backend works.** Centroids live in the space of whatever statistic produced them, so a reference records its backend and assignment refuses to mix spaces. `'kappa'` vectors against `'kappa'` centroids is now fine; `'kappa'` vectors against the published `'nardini'` centroids is still refused. Previously the guard hard-coded `'nardini'` and so blocked the legitimate case along with the dangerous one.
* **`GINReference.save()` / `.load()`**, because the vectors behind a real IDRome cost hours and re-clustering with a different seed gives different (equally valid) centroids.
* **Derived descriptions.** Clustering cannot regenerate the published human-authored labels, so each cluster gets one built from its centroid's most extreme features — `'blocky neg-neg, high Frac E, D patches'`. Pass `descriptions=` to override. Clusters are numbered largest-first, which makes the numbering stable within a run but still meaningless across runs.
* **`compare_gin_references()`** answers "did I recover GIN?". Cluster numbering is arbitrary, so it pairs centroids one-to-one by solving the optimal assignment (Hungarian algorithm) and reports per-cluster distances plus *both* references' `separation_scale`. Both matter: a clustering that found no structure leaves its centroids near the origin, which makes them close to everything and produces a flatteringly small match distance — the giveaway is your own separation scale sitting far below the published one.
* `build_gin_reference()` warns via `ClusteringQualityWarning` below `MIN_SEQUENCES_PER_CLUSTER` (10) sequences per cluster on average, since k-means returns k centroids whether or not the data supports that many and will happily assign every query to one of them. The published analysis had ~800 IDRs per cluster.

No new dependency — k-means comes from `scipy.cluster.vq.kmeans2` with k-means++ init, run with restarts (lowest inertia wins) and with empty-cluster or non-finite solutions discarded as failed restarts rather than silently accepted.

Validated by planting four deliberately different grammars (D/E tracts, poly-Q, S-rich, K-blocks) and checking the clustering puts them back into four groups: 48/48 sequences recovered, with the derived descriptions correctly naming each planted grammar.

**Fixed while building this:** `GINReference.separation_scale` returns a *squared* distance (matching the module's convention throughout, including the distances on `GINAssignment`) but its docstring described it as a distance. `compare_gin_references` initially used true Euclidean, which made its `mean_distance` silently incomparable to the `separation_scale` it is meant to be read against — a degenerate clustering looked like close agreement (6.8 against a scale of 17.8) when the correct comparison shows the opposite (47.1 against 17.8). Both now use squared Euclidean and the docstring says so.

### Added — `build_background` warns about a background you should not trust

A NARDINI+ compositional background fails quietly rather than loudly. If a feature never varies across your reference set there is no scale to divide by, so its z-score comes back as exactly `0.0` for every sequence you ever score — which reads as "perfectly average" but means "unmeasurable". `build_background()` now emits a `BackgroundQualityWarning` for the two ways this happens:

* **Fewer than 50 sequences** (`MIN_RECOMMENDED_SEQUENCES`). The relative standard error on an estimated standard deviation is about `1 / sqrt(2(n-1))`, so 50 puts the per-feature scale within ~10%; 13 sequences gives ~20%.
* **More than 10% of the 54 features constant** (`MAX_DEGENERATE_FRACTION`). Calibrated against real data: of the nine published IDRomes, seven have zero constant features and two have one, so a genuine reference set sits at 0–2%. Sixty random IDR-like sequences give about 8 of 54; one sequence gives all 54.

The count is recorded in `background.metadata["num_degenerate_features"]` regardless, and the background is still returned and still usable — this is advice, not an error. New `SparrowWarning` base class (mirroring `SparrowException`) so sparrow's advisory warnings can be filtered as a group; `BackgroundQualityWarning` derives from it. The bundled backgrounds are loaded rather than built, so they never warn.

### Fixed — NARDINI edge cases

* **A degenerate null distribution produced a confident-looking z-score of 2.0 instead of 0.** Some statistics genuinely cannot vary under scrambling for some sequences — IWD on a sequence whose target group covers every position, for instance, where the merged `{D,E,K,R}` group spans an E/K-only sequence. The null is then a point mass and `z = 0` is the correct report, which `_fit_gamma_moments` handled with an `if sample_var == 0` guard. But `np.var` over N identical values does not reliably return exactly zero — the mean subtraction rounds, and whether the result is `0.0` or `3e-30` depends on N, because NumPy blocks pairwise summation differently. At 500, 1000 and 2000 scrambles it returned `3e-30`, so the guard missed and the caller divided a ~1e-15 numerator by a ~1e-15 denominator, reporting `z = 2.0`. The guard now tests the spread directly. A test asserting exactly this behaviour already existed but only ran at 200 scrambles, which happens to land in a lucky bucket; it is now parametrized across both.
* **Per-sequence seeds were derived from batch position, so the documented batch-independence guarantee did not hold.** `nardini_vectors()` derived each sequence's seed as `seed + index`. That is reproducible for an identical set in an identical order and nothing more: re-scoring one sequence out of a batch, or inserting a sequence ahead of it, silently changed its patterning z-scores. Seeds are now derived from the master seed and the sequence itself (via `hashlib.blake2b` — Python salts `hash()` per process, so it is not reproducible across runs), which makes the guarantee true: a sequence gets the same scramble stream scored alone, in a set, or in a differently-ordered set, and `Protein.nardini` now agrees exactly with `nardini_vectors()` on the same sequence. Again, a test for the property existed but only ever compared index 0 — precisely where the old derivation happened to agree.
* **`Protein.nardini` memoized on `id(background)`, which could return another background's answer.** The cache stored only the key and held no reference to the background, so once the caller dropped theirs the object was collected and CPython was free to allocate the next background at the same address — at which point `vector()`, `gin_cluster()` and `gin_report()` silently returned the *previous* background's result. It reproduces within a handful of allocations (4 address reuses in 300 in one run) and was observed reporting a compositional z-score of **+19.8 where the correct answer was −4.7**. Backgrounds are now keyed by a hash of their feature names and mean/std arrays, which is both sound and lets two separately-built but identical backgrounds share a cache entry. Same bug class as the `Protein.polymeric` caching fixed above, just with object identity standing in for the missing parameters.
* **`pathlib.Path` was rejected wherever a path was accepted.** `build_background(Path(...))` and `nardini_vectors(Path(...))` fell through the `isinstance(source, str)` check to the "iterable of sequences" branch and failed with `'PosixPath' object is not iterable`. Every path argument now accepts `os.PathLike`, including the `background=` argument on both `nardini_vectors()` and the `Protein.nardini` methods.

Per-sequence seed derivation runs before residue validation, so it encodes as UTF-8 rather than ASCII — otherwise a non-standard character raised `UnicodeEncodeError` instead of sparrow's "no NARDINI type" message.

Also corrected: the README claimed the `'kappa'` and `'iwd'` backends run 9–22x slower than `'nardini'`. That was true before those statistics were vectorized and is not any more — all three cost about the same, as the NARDINI guide already said.

### Fixed / Documentation

The rest of this entry is a correctness and documentation pass. The headline items are a class of memoization bugs in which cached results were keyed on too little information and were therefore returned for calls made with *different* parameters, and a validation helper that silently did nothing when given a custom error message.

### Fixed — incorrect results

* **`Protein.polymeric`: cached polymer values ignored their parameters.** `get_mean_nudep_saw_end_to_end_distance()`, `get_mean_nudep_saw_radius_of_gyration()` and `get_nudep_saw_end_to_end_distribution()` cached on a fixed key that omitted `nu` and `prefactor`; `get_saw_end_to_end_distribution()`, `get_mean_saw_end_to_end_distance()` and `get_mean_saw_radius_of_gyration()` omitted `prefactor`; and `get_mean_afrc_end_to_end_distance()`, `get_mean_afrc_radius_of_gyration()` and `get_afrc_internal_scaling()` omitted `mode`. The second and all subsequent calls on the same `Protein` returned the *first* call's value regardless of the parameters passed. All of these now key their cache on every argument that affects the result.
* **`sparrow.tools.utilities.validate_keyword_option()` did nothing when passed a custom `error_message`.** The invalid-keyword branch only raised when `error_message` was `None`, so supplying one disabled the validation entirely. It now always raises, using the custom message when given.
* **`Predictor.binary_disorder()` ignored its own arguments after the first call.** It shared the plain `metapredict-disorder` cache key with `disorder()` and `disorder_domains()`, so a result computed with metapredict's defaults was reused even when non-default `disorder_threshold`, `minimum_IDR_size`, `minimum_folded_domain` or `gap_closure` values were requested. The cache key now includes those parameters, and the previous "we recommend `recompute=True`" caveat no longer applies.
* **`calculate_molecular_weight("")` returned 18.0 instead of 0.0.** The peptide-bond correction subtracted `18 * (len(seq) - 1)`, which *added* a water for an empty sequence. Also affected `Protein("").molecular_weight`.
* **`Polymeric.empirical_nu()` and `Polymeric.empirical_radius_of_gyration()` silently ignored `mode`.** Any value was accepted and the `zheng2020` parameterization used regardless. Unrecognized modes now raise.
* **`show_sequence(newline=-1)` did not do what it documented.** `-1` is documented to mean "use the sequence length", but the `-1` sentinel was only resolved for `blocksize`, so `newline=-1` was silently clamped up to `blocksize` and lines still broke every 10 residues. Both sentinels are now resolved before the block/line consistency check.
* `grammar.PATCH_FEATURES` now documents *why* `"W Patch"` is absent (it matches NARDINI+, which drops tryptophan because W patches essentially do not occur in the proteome) and derives the list from the amino-acid alphabet so the intent is explicit rather than looking like an off-by-one. The feature schema is unchanged.

### Fixed — errors and robustness

* **All sparrow exceptions now derive from `SparrowException`.** `ProteinException`, `PatterningException` and `CalculationException` previously inherited straight from `Exception`, so `except SparrowException` did not catch them despite the docstrings implying it would.
* `Protein.show_sequence()` used mutable default arguments (`colors={}`, `bold_positions=[]`, `bold_residues=[]`, `opaque_positions=[]`), which are shared across every call for the lifetime of the process. They now default to `None`.
* `Protein.compute_kappa_x()` performed its group-ordering normalization *inside* the residue-validation loop, so an empty `group1` skipped it entirely and produced a `TypeError` from the cache-key construction. Empty groups now raise a clear `ProteinException`.
* `Predictor.binary_disorder()`'s `override_folded_domain_minsize` argument has no effect — current versions of metapredict's `predict_disorder_domains()` do not accept it. Setting it now raises a `DeprecationWarning` instead of being silently dropped; the argument will be removed in a future release.
* `phospho_isoforms`: `phospho_rate` was unvalidated, so a value above 1 quietly returned the full isoform set and a negative value quietly returned an empty list. Out-of-range rates and out-of-range phosphosite indices now raise, and the bare `Exception`s raised for a bad `mode` are now `SparrowException`s.
* `elm.generate_elm_df()` raised `UnboundLocalError` on a class file with no recognizable header row; it now raises a `SparrowException` explaining what was expected.
* `elm.ELM.probability` is annotated `float` but held the raw string parsed from the TSV; it is now coerced to `float`.
* `elm.ELM.__eq__` raised `AttributeError` when compared against a non-`ELM` object instead of returning `NotImplemented`.
* The ELM class table is now parsed once and cached rather than re-read from disk on every `Protein.elms` access — the lost/gained/retained helpers build a second `Protein`, so they were paying for it twice per call.

### Fixed — tests

* **The test suite could not be collected from the repository root.** Four test modules resolved their reference data through `os.getcwd()`, so `pytest` only worked from inside `sparrow/tests`. Paths are now resolved from `__file__` via a new `sparrow.tests.reference_data_path()` helper, and `pytest sparrow/tests` works from anywhere.
* **`test_albatross.py` was intermittently failing.** Its ~30 batch-vs-single prediction assertions use `atol=1e-05` on sequences generated by `build_seq()`, which draws from numpy's *global* unseeded RNG — so each run tested different sequences. Padding and batching legitimately change the order of float32 accumulation in the LSTM, and roughly 2 in 360 comparisons land just over that tolerance (worst observed delta 1.34e-05), so the module failed a meaningful fraction of runs. An autouse fixture now seeds the RNG per test, keeping the coverage while making any failure reproducible instead of a coin flip.
* Added `sparrow/tests/test_regressions.py` pinning the behaviour of every fix above.

### Documentation

* `Predictor.radius_of_gyration()` and `Predictor.end_to_end_distance()`: the primary `use_scaled` option was entirely absent from the `Parameters` sections, and the automatic short-sequence fallback was documented as 25 residues when the actual threshold (`MIN_LENGTH_ALBATROSS_RE_RG`) is 35. Return units (Angstroms) are now stated.
* `Predictor.low_complexity_domains()` documented a `return domains : bool` parameter that does not exist and gave no return description; `Predictor.disorder_domains()` described `return_boundaries` only in passing.
* Corrected return types: `pLDDT()` and `pscore()` return arrays, not lists; `track_tools`' `predefined_linear_track()`, `linear_track_composition()` and `build_track()` return `np.ndarray`, not `list`; `Protein.elms` returns a `set` of `ELM` dataclasses, not a list of NamedTuples.
* `Predictor.transactivation_domains()` described its return value as a nuclear-export-signal score (copy-paste error).
* `sequence_complexity`: the `permissive` flag was documented as "max_interruption is ignored", which is not what it does — `max_interruption` applies in both modes; `permissive` controls whether bridged interruption residues count toward the domain's residue fraction.
* `Polymeric.get_mean_afrc_radius_of_gyration()` documented its default `mode` as `'scaling law'`; it is `'distribution'`. `recompute` is now documented on every method that accepts it, the AFRC/SAW distribution getters' return type is described as the tuple it actually is, and `Polymeric.__init__`'s truncated docstring is completed.
* `plaac_prion_like_domains()` / `plaac.score_sequence()`: supplying `bg_freqs` while leaving `alpha` at its default of `1.0` raises a `ValueError`. This constraint is now documented on both.
* `batch_predict`: list inputs map to 0-based keys (`0..n-1`), not `1..n`; `prepare_model`'s `gpuid` is now documented; the batch guide now covers `version`, `gpuid`, `return_seq2prediction`, `show_progress_bar`, the `pad-n-pack` PyTorch requirement, and the all-strings-or-all-`Protein` input constraint.
* `docs/predictors.rst` referred to a `dssp()` method that does not exist (it is `dssp_helicity()`) and gave the weights directory as a literal `sparrow/data/networks/predictor`. Added guidance on documenting options and on keying memoization correctly.
* `docs/api_guides/protein.rst`: added the previously-undocumented `Protein.plugin` accessor, `Predictor.low_complexity_domains`, and the full `Polymeric` surface (SAW / nu-dependent SAW / empirical methods) to the capability index.
* **Python requirement corrected to 3.9+.** `pyproject.toml`, the README and the install guide all claimed 3.7+, but `sparrow.data.properties.aaindex_loader` subscripts builtin generics (`dict[str, object]`) at runtime, which requires 3.9.
* The install guide advertised `pip install idptools-sparrow`, which does not match the `sparrow` distribution name in `pyproject.toml`; it now documents the GitHub install the README describes, plus a development-install section.
* The README's batch-prediction section claimed MPS acceleration; `batch_predict` selects between CUDA and CPU only.
* `docs/index.rst`'s feature list omitted prefactor prediction, SHD, molecular weight, the domain/motif tools and the plugin system.

## 1.0.0 — first major release

The first major (1.0) release. This release centers on a large correctness,
robustness, and usability pass: numerous bug fixes (several producing
incorrect numbers), a full overhaul of the predictor backend, a corrected and
much faster batch-prediction path, a new amino-acid-property profiling feature,
greatly expanded documentation, and roughly doubled test coverage. The
user-facing `Protein` API is unchanged except for additions and the fixes noted
below.

### Added
* **AAindex property profiles.** New `Protein.linear_property_profile(mode, window_size, end_mode, smooth)`
  maps a sequence onto any of the 500+ published AAindex1 amino-acid scales as a
  windowed per-residue profile. It takes the same arguments as
  `linear_sequence_profile`; `mode` selects an index by a readable
  `<meaning>-<first-author>-<year>[-N]` identifier (e.g. `hydropathy-kyte-1982`)
  or by raw AAindex accession (e.g. `KYTJ820101`).
* New `sparrow.data.aaindex` module exposing the property database:
  `list_property_indices()`, `resolve_identifier()`, `get_property_values()`,
  and `get_property_metadata()`.
* New `sparrow.tools.track_tools.linear_track_property()` helper.

### Changed / Refactored
* **Predictor backend overhaul.** All `.pt` network loading, hyper-parameter
  inference, and `BRNN` construction are centralized in a single shared loader
  (`sparrow.predictors.network_loader.load_parrot_network`) plus a
  `BaseNetworkPredictor` base class and reusable output helpers
  (`sparrow.predictors.outputs`). The 17 predictor classes are now thin
  subclasses that declare only what differs (weights path, default version,
  architecture, output post-processing). This removed roughly 3,000 lines of
  duplicated boilerplate. **Public API, import paths, instance attributes, and
  numerical outputs are unchanged** (verified byte-for-byte against a
  pre-refactor baseline).
* The shared loader strips the legacy `module.` state-dict prefix only when it
  is actually present, replacing the previous hand-toggled per-file blocks.
* **`batch_predict`: the `pad-n-pack` algorithm now works and is the default.**
  The previously non-functional `pad-n-pack` path (it decoded the wrong network
  head and was hard-disabled) was reimplemented correctly using
  `pack_padded_sequence`, faithfully replicating `BRNN_MtO.forward`. It batches
  mixed-length sequences and is **3.5–5.5× faster** than `size-collect` on
  length-diverse datasets (with identical values), and is selected by default on
  PyTorch ≥ 1.11. Inference now runs under `torch.no_grad()` in evaluation mode.
* `predict_transmebrane_regions()` was renamed to the correctly-spelled
  `predict_transmembrane_regions()`; the old name remains as a backward-compatible
  alias.

### Fixed
* **SCD_x was computed incorrectly.** `compute_scd_x` omitted every
  nearest-neighbor (|i−j| = 1) charge pair from the Sawle–Ghosh sum; it now sums
  over all pairs. The Cython extension was recompiled and the test fixture
  regenerated from an independent canonical reference.
* **`Protein.SHD` returned `None`.** The property had no body; it now computes
  the sequence hydropathy decoration.
* **`linear_sequence_profile(end_mode='zero-ends')`** returned a track shorter
  than the sequence; the C-terminus is now padded correctly.
* **`Protein.generate_phosphoisoforms`** raised `AttributeError` for every call
  (it passed a sequence string where a `Protein` object was expected); fixed for
  all modes.
* **`Protein.compute_iwd`** passed a `str` to a `list`-typed Cython function;
  it now passes a list.
* **`low_complexity_domains(mode='holt-permissive')`** silently ignored
  `fractional_threshold`; it is now forwarded, and the mode is reachable.
* **`show_sequence`** had a bare `raise` (raising `RuntimeError`), produced a
  malformed `<p>` tag, and used mutable default arguments — all fixed.
* **`elm.parse_hgvs`** used `assert ..., SparrowException(...)`, which never
  raised the intended exception (and is stripped entirely under `python -O`);
  replaced with a real `raise`.
* **`Alignment.display_msa`** was a `@property` that declared arguments (and so
  could never receive them) and printed the literal string `"None"`; it is now a
  regular method with correct output.
* **`io.uniprot_fetch`** parsed the HTTP response in a way that always produced
  an empty sequence; FASTA parsing was rewritten to decode and parse correctly.
* Numerous docstring and error-message corrections, including the predictor
  error messages (`raw_valus` → `raw_values` and correct residue names), the
  `fraction_polar` description, the `kappa` and `hydrophobicity` documentation,
  and `Protein.__repr__` formatting.

### Documentation
* The Sphinx documentation was reorganized and substantially expanded:
  a "What is sparrow" overview; a detailed installation guide (virtual
  environments with `pip` or `uv`, installing from PyPI or GitHub); worked,
  runnable examples (including plotting a linear NCPR profile); and a single,
  capability-organized **"The Protein Object"** reference that documents
  everything reachable from a `Protein` — direct members plus the `predictor`
  and `polymeric` accessors — in one place. An auto-generated reference table
  catalogues all AAindex property indices.

### Tests
* The test suite was roughly doubled to **288 tests**, adding 14 new modules
  covering previously-untested code (general tools, parameter calculations,
  track tools, sequence complexity, patching, physical properties, sequence
  compression, phosphoisoforms, grammar features, sequence visualization, the
  AAindex registry, predictor internals, and a comprehensive `Protein` API
  suite). Every fix above is guarded by a regression test.

---

## Earlier releases

#### June 2025 (version 0.2.3 release)
* Fixed an indexing bug in Sequence Hydropathy Decoration calculations
* Removed numpy < 2.0 requirement in main; numpy now requires `>1.14.0` only. We may move to force `>2.0` in the future but this will be homogenized across the HHL computational infrastructure should it happen.

#### November 2024 (version 0.2.3 release)
* Updated to using pyproject.toml for package data
* Fixed tests to work with metapredict V3

#### June 2024 (version 0.2.3 release)
* Cythonized SHD/SCD and IWD clustering sequence parameters

#### Sept 2023 (version 0.2.2 release)
* Updated low complexity domain identification code.
* Added ability to grey out sequences in `show_sequence()` [h/t Garrett!].

#### May 2023 (version 0.2.1 release)
* Update to ALBATROSS v2 networks (all networks use the `v2` by default both in individual predictors and batch predictions
* Re-wrote much of `batch_predict()` code. Changes here include
	* Implementation of the `size-collect` algorithm to ensure the passed batchsize does not impact the accuracy of predictions. Batch prediction can now use larger batch sizes, providing better performance on both GPUs and CPUs
	*  Set default batch size to 32
	*  Improved robustness of input types `batch_predict()` can accept. Can now take dictionaries and lists of sparrow.protein.Protein objects or dictionaries/lists of sequences.
	*  Changed order of input parameters for `batch_predict()`, such that now the only required options are [0] Input list/dictionary and [2] name of the network to be used.
	*  Updated return type for `batch_predict()` such that now the return type by default is a dictionary that maps input IDs (or list positions) to sequence and prediction. The original return behavior (a dictionary that maps sequence to prediction) can be obtained if the `return_seq2prediction` flag is set to True.
	*  Wrote much more extensive tests for all `batch_predict()` code
	*  Ensure `batch_predict()` guarantees the same return order as the input order if possible. The only exception is if return_seq2prediction=True and duplicate sequences are found in the input data, in which case only the first occurrence of a given sequence is included. Also order here refers to the order if the return dictionary had dict.values() called.
*  **Added scaled-network for small sequences**: In the course of testing the networks we noticed that in both V1 and V2, when sequences are short (<30-40 amino acids) the non-scaled Re and Rg predictors can return non-sensical results. In contrast, the `scaled_rg` and `scaled_re` networks show reasonable and reproducible polymeric behavior for these smaller sequences. To address this, in both single sequence predictions and batch predict, by default, even if an `rg` or `re` network is requested, if the sequence is less than 35 residues long, we force the `scaled_rg` or `scaled_re` networks. This can be over-ridden by setting the 'safe' keyword in either `batch_predict()` or the single sequence `radius_of_gyration()` or `end_to_end_distance()`
*  Technical change: the end-to-end distance predictor module found under sparrow/predictors was renamed from `re` to `e2e` to prevent clashing with Python's regular expression (`re`) package. This does not introduce any errors, but makes debugging predictors challenging. The actual network name is retained as `re`.
*  Default predictor for `Protein.predictor.radius_of_gyration()` and `Protein.predictor.end_to_end_distance()` use `use_scaled=True` as a default, based on accuracy of the V2 networks.

#### May 2023 (version 0.2 release)
* First major 'alpha' release to coincide with ALBATROSS preprint

#### Feb 2023
* Building early version of ALBATROSS

#### Nov 2022
* Major set of updates to fix errors in how kappa is calculated
* Added SCD and SHD functions
* Added some tests
* Moved `scd.py` into `sparrow.patterning`
* Updated IWD for bivariate charge clustering (h/t Garrett Ginell)
* Fixed some tests (h/t Jeff Lotthammer)
* Improved docstrings

#### July 2022
* Moved to idptools! If you had previously cloned sparrow, you can update your git remote location using:

		git remote set-url origin git@github.com:idptools/sparrow.git

* Updated requirement for Python 3.7 or 3.8
