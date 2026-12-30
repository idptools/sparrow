# SPARROW

**S**equence **PAR**ameters for **R**egi**O**ns in **W**indows — a lightweight, object-oriented toolkit for analyzing and predicting features of protein sequences, with a particular focus on intrinsically disordered regions (IDRs).

[![Latest release](https://img.shields.io/github/v/tag/idptools/sparrow?sort=semver&label=release)](https://github.com/idptools/sparrow/tags)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

### Full documentation

SPARROW'S [official documentation is here](https://idptools-sparrow.readthedocs.io/en/latest/), this readme provides a very quick intro.

### Brief overview

Everything in SPARROW hangs off a single `Protein` object: create one from a sequence, then read parameters, properties, and predictions directly off it. Calculations are lazy and cached, so a `Protein` is cheap to make and you only compute what you ask for.

```python
from sparrow import Protein

p = Protein("MEEEKKKKSSSTTTDDDQQQQNNNN")
p.FCR                            # fraction of charged residues
p.kappa                          # charge patterning
p.predictor.disorder()           # per-residue disorder prediction
p.predictor.radius_of_gyration() # ALBATROSS radius of gyration
```

SPARROW integrates direct sequence calculations with per-residue predictions from deep-learning models trained using [PARROT](https://elifesciences.org/articles/70576), and is designed to be easy to extend with new analyses.

---

## Features

- **Sequence parameters** — composition, charge (FCR, NCPR, κ, SCD, SHD, isoelectric point, charge at any pH), hydrophobicity, conformational propensity (chain-expanding and disorder-promoting fractions, polyproline II), R/K and E/D ratios, sequence complexity, residue clustering (IWD) and patches.
- **Linear profiles** — per-residue windowed tracks for any of the above, plus **500+ published amino-acid property scales** (AAindex).
- **Deep-learning predictions** via `Protein.predictor` — disorder and pLDDT, DSSP secondary structure, polymer dimensions (Rg, Re, scaling exponent, asphericity, prefactor), phosphorylation, localization signals, transactivation domains, transmembrane regions, and phase-separation propensity. Built on the [ALBATROSS](https://www.nature.com/articles/s41592-023-02159-5) networks.
- **Polymer-model properties** via `Protein.polymeric` — analytical and simulation-derived dimensions and distance distributions.
- **Molecular grammars** — a native NARDINI / NARDINI+ implementation (`sparrow.nardini`) for detecting non-random residue patterning, with user-buildable compositional backgrounds, assignment to the 30 human GIN grammars, clustering to derive your own, and parallel computation across a whole proteome.
- **Null models** — `sparrow.null`, sequences to compare a sequence with, each with its exact composition: shuffles in blocks of `k`, shuffles that keep the count of every dipeptide (or k-let), and sequences rebuilt from the k-mers or Markov chain of a background such as a proteome, so with the background's local grammar in place of the sequence's own.
- **Scale-up tools** — `sparrow.batch`, which makes a `Protein` for every sequence of a set with the values you name already computed; and underneath it, every sequence parameter and profile for a whole batch of sequences at once (`sparrow.properties`), fast batch prediction across whole sequence sets, and fixed-length feature vectors for machine learning (the 20 scalar properties from `sparrow.properties.compute()`, or 90-feature NARDINI+ vectors).
- **Extensible** — a simple plugin system for adding new sequence analyses.

## Installation

SPARROW runs on **Python 3.10+** and is **pure Python** — nothing to compile, no C compiler needed. Installing into an isolated environment is recommended.

```bash
# create and activate an environment (venv shown; uv also works)
python -m venv sparrow-env
source sparrow-env/bin/activate          # Windows: sparrow-env\Scripts\activate

# install the latest version from GitHub
pip install git+https://github.com/idptools/sparrow.git

# or with multiple sequence alignment (SequenceAlignment), which adds pyFAMSA
pip install "idptools-sparrow[alignment] @ git+https://github.com/idptools/sparrow.git"
```

> **Upgrading from an older sparrow?** The package is now installed as `idptools-sparrow` (you still `import sparrow`). Remove the old one first with `pip uninstall sparrow idptools-sparrow` (or `uv pip uninstall ...`), since both use the same folder and Python may otherwise keep running the old code. The same goes for the `sparrow` on PyPI, which is an unrelated package.

> Earlier releases shipped Cython extensions and required a C compiler. Those have been replaced by vectorized NumPy implementations, so installation is now a plain pure-Python wheel with no build step.

Verify the installation:

```bash
python -c "import sparrow; print(sparrow.__version__)"
```

## Quick start

SPARROW is written in a **Protein-centric** way — almost everything is reached through the `Protein` object.

```python
from sparrow import Protein

p = Protein("MGSQSSRSSSQQQQQQQ")

# composition & charge
p.FCR, p.NCPR, p.amino_acid_fractions["Q"]

# patterning & complexity
p.kappa, p.SCD, p.complexity

# per-residue profiles (great for plotting)
p.linear_sequence_profile(mode="NCPR", window_size=8)
```

### Reading FASTA files

```python
from sparrow import read_fasta

proteins = read_fasta("my_fasta_file.fasta")   # {header: Protein}
```

`read_fasta()` accepts the same keyword arguments as [`protfasta.read_fasta`](https://protfasta.readthedocs.io/en/latest/read_fasta.html).

### Many sequences at once

For fifty sequences or fifty thousand, `sparrow.batch` makes a `Protein` for each, with the values you name already computed, so reading them back costs nothing. A name is the path you would read the value back by, and on its own it uses its method's defaults; to give it arguments, pair it with them in a dict. Where sparrow can compute a value for a whole batch at once — the 20 scalar properties, every deep-learning prediction, the NARDINI scrambles — it does, and anything else is computed one protein at a time, by the method itself:

```python
import sparrow

proteins = sparrow.batch("my_idrs.fasta", ["FCR", "kappa", "predictor.radius_of_gyration"])
proteins["IDR1"].kappa                              # already computed

proteins = sparrow.batch(sequences, ["FCR", {"charge_at_pH": {"pH": 6.0}}, {"nardini.vector": {"seed": 42}}], n_processes=8)
```

It takes a dict or a list of sequences or `Protein` objects, or the path to a FASTA file, and returns the same shape (a dict keyed by header, for a file). On the 6,067 yeast proteins, all 20 scalar properties take 0.46 s this way, against 2.8 s one `Protein` at a time; for 300 of them, all 21 deep-learning predictions — the ALBATROSS polymer dimensions, DSSP, transmembrane regions, localization signals, transactivation domains, PScore, phosphorylation, and metapredict's disorder and pLDDT — take 10.8 s on a CPU, against 103 s. See [the guide](https://idptools-sparrow.readthedocs.io/en/latest/batch/index.html).

When you want arrays rather than `Protein` objects — a feature matrix, say — the functions underneath return them. Every `Protein` property is calculated by a batch function in `sparrow.properties`, which takes a list of sequences and returns one value per sequence. `compute()` gives any of them by their `Protein` name — the same values, to the last bit, without making a `Protein` for each sequence:

```python
from sparrow.properties import compute, fraction_in_set, window_profile, composition

sequences = ["MEEEKKKKSSSTTTDDD", "GRGRGGYGGRGGYGGSRGGYGG"]

table = compute(sequences, ["FCR", "NCPR", "kappa", "SCD"])   # {name: numpy array}
qn = fraction_in_set(sequences, ["Q", "N"])
fcr_profiles = window_profile(sequences, composition.fraction_charged, window_size=8)
```

For the 24,508 human IDRs, all 20 `Protein` properties take 0.28 s this way. See [the guide](https://idptools-sparrow.readthedocs.io/en/latest/power_user/properties.html).

## ALBATROSS predictions

ALBATROSS conformational-property predictions are available two ways: per-protein predictions, and batch prediction for large sequence sets.

### Single-protein predictions

```python
from sparrow import Protein

P = Protein("MKYLAAYLLLNAAGNTPDATKIKAILESVGIEIEDEKVSSVLSALEGKSVDELITEGNEKLAAVPAAGPASAGGAAAASGDAAAEEEKEEEAAEESDDDMGFGLFD")

P.predictor.asphericity()
P.predictor.radius_of_gyration()                 # use_scaled=True by default
P.predictor.end_to_end_distance(use_scaled=True)
P.predictor.scaling_exponent()
P.predictor.prefactor()
```

Rg and Re can be predicted with the `use_scaled` flag, which uses networks trained on `Rg/√N` and `Re/√N`. We **recommend leaving `use_scaled=True`** (the default): it is much more accurate for short sequences and is the mode used in the main-text ALBATROSS figures.

### Batch predictions

Batch mode predicts thousands of sequences in seconds, with any of sparrow's networks — the ALBATROSS networks, with one value per sequence, and the per-residue networks for DSSP, transmembrane regions, mitochondrial targeting, nuclear export and import signals, transactivation domains, PScore and phosphorylation. This parallelizes particularly well on CUDA GPUs but is also a large speed-up on CPUs: over 300 yeast proteins, 7 to 16 times faster for each network. `sparrow.batch(sequences, ["predictor.radius_of_gyration"])` uses it for you and returns `Protein` objects; call `batch_predict` yourself for the predictions alone. A batch prediction agrees with a single-sequence one to the precision of the networks' 32-bit arithmetic — about 1e-7 relative for the ALBATROSS values — because a batch is summed in a different order.

```python
from sparrow.predictors.batch_predictor import batch_predict

sequences = {"p1": "MKYLAAYLLL...", "p2": "GRGRGGYGG...", "p3": "QQQQAASS..."}

# {key: [sequence, prediction]}
results = batch_predict(sequences, network="re")
```

Networks available for batch predict are: `rg`, `scaled_rg`, `re`, `scaled_re`, `prefactor`, `scaling_exponent`, `asphericity`, `dssp`, `transmembrane`, `mitochondrial_targeting`, `nes`, `nls`, `tad`, `pscore`, `ser_phosphorylation`, `thr_phosphorylation` and `tyr_phosphorylation`. As with single-sequence predictions, we
**strongly recommend the `scaled_rg` and `scaled_re` networks**. Note that with the
default `safe=True`, the `rg` and `re` networks automatically hand sequences shorter
than 35 residues to their scaled counterparts.

See [the batch prediction guide](https://idptools-sparrow.readthedocs.io/en/latest/power_user/networks.html)
for all options.

## NARDINI / NARDINI+ molecular grammars

`sparrow.nardini` is a native implementation of the [NARDINI](https://www.sciencedirect.com/science/article/pii/S0022283621006100) analysis:
it asks whether the residues in an IDR are arranged non-randomly by comparing each
sequence against scrambles of itself. NARDINI+ adds a block of compositional
features scored against a reference set of IDRs that you build yourself.

For a single sequence, everything hangs off `Protein.nardini`:

```python
from sparrow import Protein

p = Protein("MENDPRVRKFASDGAQWAIKWQKK...")

p.nardini.vector()        # 90-feature NARDINI+ vector
p.nardini.patterning()    # just the 36 patterning z-scores
p.nardini.composition()   # just the 54 compositional z-scores
p.nardini.gin_cluster()   # nearest human GIN grammar
print(p.nardini.gin_report())
```

For a set of sequences:

```python
from sparrow.nardini import load_reference_background, nardini_vectors

# 1. a compositional background: published per-species, or built from your own IDRs
background = load_reference_background("human")     # bundled GIN prior
# background = build_background("my_idrome.fasta")  # or your own

# 2. NARDINI+ vectors (36 patterning + 54 compositional z-scores)
result = nardini_vectors("my_idrs.fasta", background=background)

result.to_table()                   # 90 columns, one row per IDR
result.top_features("IDR1", n=5)    # the most non-random features

# 3. assign each IDR to one of the 30 human GIN clusters
result.gin_clusters().records()
```

For a whole proteome, `nardini_proteins()` does the same work across multiple processes and hands back `Protein` objects with the vectors already attached, so nothing is recomputed afterwards:

```python
from sparrow import read_fasta
from sparrow.nardini import nardini_proteins

proteins = nardini_proteins(read_fasta("my_idrs.fasta"), show_progress=True, on_error="skip")

proteins["IDR1"].nardini.vector()   # cached, instant
proteins["IDR1"].nardini.gin_cluster()
```

It takes sequences or `Protein` objects, as a dict or a list, and returns the same shape back — `Protein` objects are populated in place. With scrambles (below), 160 human IDRs at 1,000 scrambles take 10.0 s on one core and 1.5 s on eight. Parallelism does not change the numbers; per-sequence seeds derive from the sequence rather than its position in the batch, so the result is identical however it was chunked.

You can also **derive your own grammars** instead of assigning to the human ones, which is what you want for a non-human proteome or a designed library:

```python
from sparrow.nardini import build_gin_reference, compare_gin_references

reference = build_gin_reference(result, k=30, seed=0)   # k-means, as GIN does
reference.save("my_grammars.npz")                      # the vectors cost hours
compare_gin_references(reference)                      # how close is this to GIN?
```

**NumPy, not DataFrames.** Results are plain NumPy arrays, optionally with the feature names attached so you can say `v["Frac K+R"]` instead of remembering an index. The raw array is always `.values`, so filtering/sorting/plotting happen with NumPy as usual. `.to_dataframe()` is there if you would rather have pandas.

Patterning z-scores are computed against each sequence's own scrambles, so they
need no background and are comparable across sequences: **positive means blockier
than composition alone predicts, negative means more evenly interspersed**. Only
the compositional half uses the background — omit it to get just the 36 patterning
features.

Two independent options control how patterning is scored. The defaults are what you want for NARDINI and GIN.

`backend` chooses **what is measured**:

| `backend` | One type (`pos-pos`) | A pair (`pos-neg`) | Notes |
|---|---|---|---|
| `'nardini'` (default) | does it sit in blocks? | are the two segregated from each other? | the published statistic; **required for GIN** |
| `'iwd'` | are its residues close together? | are the two, pooled, close together? | inverse-weighted distance; no window, so it ignores `blob_size` |

`null_method` chooses **how the mean and standard deviation over shuffles are found**:

| `null_method` | How | Notes |
|---|---|---|
| `'analytical'` (default) | calculated exactly | no seed; the same answer every time |
| `'scramble'` | estimated from `num_scrambles` random shuffles, as the original NARDINI does | pass a `seed` to make it reproducible |

```python
nardini_vectors("my_idrs.fasta", background=background)                                    # the defaults
nardini_vectors("my_idrs.fasta", background=background, null_method="scramble", seed=42)   # from shuffles
nardini_vectors("my_idrs.fasta", background=background, backend="iwd")                     # clustering instead
```

`num_scrambles` is only allowed with `null_method="scramble"`. Each null method has its own GIN centroids, and GIN assignment picks the matching set. Values are **not** comparable across backends; `result.backend` and `result.null_method` record what produced them. There is no separate backend for kappa, because its z-score would be the same as `'nardini'`'s apart from how the ends of the sequence are treated; for kappa itself, use `Protein.kappa` or `Protein.compute_kappa_x`. The [NARDINI guide](docs/power_user/nardini.rst) explains both options in full.

GIN cluster assignment maps sequences onto the human GIN grammars
(`'D/E-tracts'`, `'S patches'`, ...). The centroids are the published ones refit to
match sparrow's vectors: the published GIN vectors came from the `nardini` package,
which scores one incomplete window per sequence, and sparrow scores only the complete
ones. The refit keeps every cluster's number and description, and 97% of human IDRs
keep their published cluster; [`docs/gin_centroids`](docs/gin_centroids/index.rst)
explains it and compares the two. Nearest-centroid assignment never abstains,
so three diagnostics tell you when not to believe a label: `separation` (gap to the
runner-up — small means the IDR sits *between* grammars), `composition_rms_z` (how
far the sequence is from the reference IDRome — ~1 is typical, >2 is not), and
`n_saturated`. `is_typical` combines the latter two, and `gin_report()` spells it
out in prose.

**Because the clusters describe the human IDRome, a label on something very unlike
a human IDR is an extrapolation** — sparrow flags this rather than hiding it. The
patterning half of the vector is unaffected and stays meaningful for any sequence,
since it is scored against the sequence's own scrambles.

With `null_method="scramble"`, the patterning calculation is vectorized over scrambles and skips the features
the abundance gate has already excluded, making it ~100x faster than the
reference implementation; a 1000-residue IDR at the published 100,000 scrambles
takes ~7 s rather than ~13 min.

Two worked example notebooks are in [`examples/`](examples): `nardini_from_protein_objects.ipynb` for the single-sequence interface and `nardini_module.ipynb` for the batch one. Both are executed, so you can read the outputs without running anything.

The bundled per-species backgrounds and GIN centroids are redistributed from the
[GIN resource](https://github.com/kierstenruff/RUFF_KING_Grammars_of_IDRs_using_NARDINI-)
under the MIT licence. **Please cite the original work** (Cohan et al. 2022 for
NARDINI; Ruff et al. 2025 for GIN) — see
[the NARDINI guide](https://idptools-sparrow.readthedocs.io/en/latest/power_user/nardini.html)
for the full citation list.

## Amino-acid property profiles

Map a sequence onto any of the 500+ published AAindex scales as a windowed
per-residue profile:

```python
p = Protein("MEEEKKKKSSSTTTDDDQQQQNNNN")
p.linear_property_profile("hydropathy-kyte-1982", window_size=9)
```

Indices are addressable by a readable `<meaning>-<author>-<year>` identifier or
by AAindex accession; see `sparrow.data.aaindex.list_property_indices()`.

## Documentation

The notebooks in [`demos/`](demos) show all of sparrow at work, and are saved with their outputs. Start with [`sparrow_tour.ipynb`](demos/sparrow_tour.ipynb).

Full documentation is built with [Sphinx](https://www.sphinx-doc.org/) and lives in [`docs/`](docs). It is available online at https://idptools-sparrow.readthedocs.io/en/latest/.

It has five sections - an overview of what sparrow is, how it is organized and how to install it; the `Protein` object, with a page for each kind of thing it gives you; `sparrow.batch`, with every analysis it can be asked for, its arguments and their defaults; the power-user functions underneath; and the full API reference - and pages of worked examples, guides to adding predictors and plugins, how to cite sparrow, and the changelog.

To build it locally:

```bash
pip install -r docs/requirements.txt
python -m sphinx -b html docs docs/_build/html
```

## Citation

If you use the ALBATROSS predictors, please cite:

> Lotthammer, J. M.; Ginell, G. M.; Griffith, D.; Emenecker, R. J.; Holehouse, A. S.
> *Direct Prediction of Intrinsically Disordered Protein Conformational
> Properties from Sequence.* **Nat. Methods** (2024).

Otherwise, please for now cite as "sparrow: **S**equence **PAR**ameters for **R**egi**O**ns in **W**indows (https://github.com/idptools/sparrow)". A preprint will be forthcoming, at some point...

IMPORTANTLY: If you cite specific tools, metrics, parameters etc you MUST cite the original papers. Ignore sparrow citations if you want, but please ensure you cite the original authors of the key foundational work that sparrow provides access to.

## Development

```bash
git clone https://github.com/idptools/sparrow.git
cd sparrow
pip install -e ".[test]"     # or ".[dev]" to add pre-commit as well

# run the test suite (works from anywhere in the repo)
pytest sparrow/tests
```

There is no build step. If you are updating a checkout that predates the removal
of `sparrow.patterning`, delete that directory first — `rm -r sparrow/patterning`
— since a leftover compiled `.so` in it would let `import sparrow.patterning.kappa`
silently run the old compiled code instead of failing.

Contributions are welcome — `sparrow` is designed so that new predictors and
plugins are easy to add (see the developer guides in the documentation).

## Changelog

The full version history is in [CHANGELOG.md](CHANGELOG.md), and the releases are listed on the [tags page](https://github.com/idptools/sparrow/tags). An installed copy reports its own version as `sparrow.__version__`, which is set from the git tags when it is built.

## License

Released under the MIT License — see [LICENSE](LICENSE).

Two bundled components are MIT-licensed by their own authors, and their notices ship beside them: the PLAAC port in `sparrow/sequence_analysis/plaac/` (see its `LICENSE.TXT`) and the NARDINI+ / GIN reference data in `sparrow/data/nardini/` (see `LICENSE-GIN`).

## Authors & acknowledgements

Built in the [Holehouse Lab](https://www.holehouselab.com/) by Alex Holehouse, Ryan Emenecker, Jeff Lotthammer, Nick Razo, Garrett Ginell, and Dan Griffith.

Copyright © 2020–2026 the SPARROW authors.
