# SPARROW

**S**equence **PAR**ameters for **R**egi**O**ns in **W**indows — a lightweight, object-oriented toolkit for analyzing and predicting features of protein sequences, with a particular focus on intrinsically disordered regions (IDRs).

[![Latest release](https://img.shields.io/github/v/tag/idptools/sparrow?sort=semver&label=release)](https://github.com/idptools/sparrow/tags)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

### Full documentation

SPARROW's [official documentation is here](https://idptools-sparrow.readthedocs.io/en/latest/). This README is a quick introduction.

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

- **Sequence parameters** — composition, charge (FCR, NCPR, κ, SCD, isoelectric point, charge at any pH), hydrophobicity (including its patterning, SHD), conformational propensity (chain-expanding and disorder-promoting fractions, polyproline II), R/K and E/D ratios, sequence complexity, residue clustering (IWD) and patches.
- **Linear profiles** — windowed, per-residue tracks of many of these, and of **500+ published amino-acid property scales** (AAindex).
- **Domains and motifs** — low-complexity domains, prion-like domains (PLAAC), and short linear motifs (ELM).
- **Deep-learning predictions** via `Protein.predictor` — disorder and pLDDT, DSSP secondary structure, polymer dimensions from the [ALBATROSS](https://www.nature.com/articles/s41592-023-02159-5) networks (Rg, Re, scaling exponent, asphericity, prefactor), phosphorylation, nuclear and mitochondrial localization signals, transactivation domains, transmembrane regions, and phase-separation propensity (PScore).
- **Polymer-model properties** via `Protein.polymeric` — analytical and simulation-derived dimensions and distance distributions.
- **Molecular grammars** — NARDINI and NARDINI+ (`sparrow.nardini`), which find non-random patterning in a sequence, assign it to one of the 30 human GIN clusters or to clusters you build yourself, and run in parallel over a whole proteome.
- **Null models** — `sparrow.null`, random sequences to compare yours with, all with exactly its composition: shuffles in blocks of `k`, shuffles that keep the count of every dipeptide (or k-let), and sequences built from the k-mers or Markov chain of a background such as a proteome.
- **Many sequences at once** — `sparrow.batch` makes a `Protein` for every sequence of a set, with the values you name already computed. Underneath it, `sparrow.properties` and `batch_predict` give the same values as arrays, for machine learning say.
- **Figures** — `Protein.visualize`, which draws a protein along its length with its domains, profiles and sites.
- **Extensible** — a simple plugin system for adding new sequence analyses.

## Installation

SPARROW runs on **Python 3.10+** and is itself **pure Python**, so there is nothing to compile. (One of its dependencies, metapredict, has a small C extension. If there is no ready-made version of it for your computer, pip builds one, and needs a C compiler.) Installing into an isolated environment is recommended.

```bash
# create and activate an environment (venv shown; uv also works)
python -m venv sparrow-env
source sparrow-env/bin/activate          # Windows: sparrow-env\Scripts\activate

# install the latest version from GitHub
pip install git+https://github.com/idptools/sparrow.git

# or with multiple sequence alignment (SequenceAlignment), which adds pyFAMSA
pip install "idptools-sparrow[alignment] @ git+https://github.com/idptools/sparrow.git"
```

> SPARROW is installed as `idptools-sparrow` and imported as `sparrow`. The `sparrow` on PyPI is an unrelated package that uses the same folder, so if you have any package installed under the name `sparrow`, remove it first with `pip uninstall sparrow idptools-sparrow` (or `uv pip uninstall ...`). Python may otherwise run the wrong one.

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

For fifty sequences or fifty thousand, `sparrow.batch` makes a `Protein` for each, with the values you name already computed, so reading them back costs nothing. A name is the path you would read the value back by, and on its own it uses its method's defaults; to give it arguments, pair it with them in a dict. Where sparrow can compute a value for a whole batch at once — the 20 scalar properties, every deep-learning prediction, NARDINI — it does, and anything else is computed one protein at a time, by the method itself:

```python
import sparrow

proteins = sparrow.batch("my_idrs.fasta", ["FCR", "kappa", "predictor.radius_of_gyration"])
proteins["IDR1"].kappa                              # already computed

proteins = sparrow.batch(sequences, ["FCR", {"charge_at_pH": {"pH": 6.0}}, {"nardini.vector": {"background": "yeast"}}])
```

It takes a dict or a list of sequences or `Protein` objects, or the path to a FASTA file, and returns the same shape (a dict keyed by header, for a file). All 20 scalar properties of the 6,067 yeast proteins take about a second this way, a fifth of the time one `Protein` at a time takes. See [the guide](https://idptools-sparrow.readthedocs.io/en/latest/batch/index.html).

When you want arrays rather than `Protein` objects — a feature matrix, say — the functions underneath return them. `sparrow.properties.compute()` gives any of the 20 scalar `Protein` properties by name, for a list of sequences. They are the same values, to the last bit, without making a `Protein` for each sequence:

```python
from sparrow.properties import compute, fraction_in_set, window_profile, composition

sequences = ["MEEEKKKKSSSTTTDDD", "GRGRGGYGGRGGYGGSRGGYGG"]

table = compute(sequences, ["FCR", "NCPR", "kappa", "SCD"])   # {name: numpy array}
qn = fraction_in_set(sequences, ["Q", "N"])
fcr_profiles = window_profile(sequences, composition.fraction_charged, window_size=8)
```

All 20 properties of the 24,508 human IDRs take about half a second this way. See [the guide](https://idptools-sparrow.readthedocs.io/en/latest/power_user/properties.html).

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

`batch_predict` runs any of sparrow's networks over many sequences at once: the ALBATROSS networks, which give one value per sequence, and the networks that give one per residue (DSSP, transmembrane regions, localization signals, transactivation domains, PScore, phosphorylation and pLDDT). It suits large sets of IDRs or other short sequences, and NVIDIA GPUs, best. `sparrow.batch(sequences, ["predictor.radius_of_gyration"])` runs the networks in the same way and returns `Protein` objects; call `batch_predict` yourself for the predictions alone. A batch prediction can differ from a single-sequence one in its last digits (by about one part in a million for the ALBATROSS values), because the networks' 32-bit arithmetic is done in a different order.

```python
from sparrow.predictors.batch_predictor import batch_predict

sequences = {"p1": "MKYLAAYLLL...", "p2": "GRGRGGYGG...", "p3": "QQQQAASS..."}

# {key: [sequence, prediction]}
results = batch_predict(sequences, network="scaled_re")
```

The networks are `rg`, `scaled_rg`, `re`, `scaled_re`, `prefactor`, `scaling_exponent`, `asphericity`, `dssp`, `transmembrane`, `mitochondrial_targeting`, `nes`, `nls`, `tad`, `pscore`, `ser_phosphorylation`, `thr_phosphorylation`, `tyr_phosphorylation` and `plddt2` (which needs PARROT 2). As with single-sequence predictions, we **strongly recommend the `scaled_rg` and `scaled_re` networks**. Note that with the default `safe=True`, the `rg` and `re` networks automatically hand sequences shorter than 35 residues to their scaled counterparts.

See [the batch prediction guide](https://idptools-sparrow.readthedocs.io/en/latest/power_user/networks.html) for all options.

## NARDINI / NARDINI+ molecular grammars

`sparrow.nardini` is a native implementation of [NARDINI](https://www.sciencedirect.com/science/article/pii/S0022283621006100), which asks whether the residues of an IDR are arranged non-randomly by comparing the sequence with shuffles of itself. NARDINI+ adds features of its composition, scored against a reference set of IDRs, and the GIN resource sorts the human IDRome into 30 clusters of shared molecular grammar.

For a single sequence, everything hangs off `Protein.nardini`:

```python
from sparrow import Protein

p = Protein("MENDPRVRKFASDGAQWAIKWQKKSSGSPRNTTASSGEKSSDRPRSTSSGRRSSASS")

p.nardini.vector()        # 90-feature NARDINI+ vector
p.nardini.patterning()    # just the 36 patterning z-scores
p.nardini.composition()   # just the 54 compositional z-scores
p.nardini.gin_cluster()   # nearest human GIN cluster
print(p.nardini.gin_report())
```

For a set of sequences:

```python
from sparrow.nardini import load_reference_background, nardini_vectors

# 1. a background for the compositional half: published, or built from your own IDRs
background = load_reference_background("human")
# background = build_background("my_idrome.fasta")

# 2. NARDINI+ vectors (36 patterning + 54 compositional z-scores)
result = nardini_vectors("my_idrs.fasta", background=background)

result.to_table()                   # 90 columns, one row per IDR
result.top_features("IDR1", n=5)    # the most non-random features

# 3. assign each IDR to one of the 30 human GIN clusters
result.gin_clusters().records()
```

For a whole proteome, `nardini_proteins()` shares the work between processes and hands back `Protein` objects with the vectors already attached. A 25,000-IDR proteome takes about three minutes on one core.

```python
from sparrow import read_fasta
from sparrow.nardini import nardini_proteins

proteins = nardini_proteins(read_fasta("my_idrs.fasta"), show_progress=True, on_error="skip")

proteins["IDR1"].nardini.vector()   # already computed
```

**Reading the z-scores.** A patterning z-score compares a sequence with shuffles of itself: **positive means blockier than its composition alone predicts, negative means more evenly mixed**. These need no background, and can be compared between sequences. Compositional z-scores are relative to the background, so they are only as meaningful as it is. Results are NumPy arrays with the feature names attached (`v["Frac K+R"]`, or `v.values` for the array); `.to_dataframe()` gives you pandas instead.

### How patterning is scored

Two independent options control this. The defaults are what you want for NARDINI and GIN.

`backend` chooses **what is measured**:

| `backend` | One type (`pos-pos`) | A pair (`pos-neg`) | Notes |
|---|---|---|---|
| `"nardini"` (default) | does it sit in blocks? | are the two segregated from each other? | the published statistic; **required for GIN** |
| `"iwd"` | are its residues close together? | are the two, pooled, close together? | inverse-weighted distance; no window, so it ignores `blob_size` |

`null_method` chooses **how the mean and standard deviation over shuffles are found**:

| `null_method` | How | Notes |
|---|---|---|
| `"analytical"` (default) | calculated exactly | no seed; the same answer every time |
| `"scramble"` | estimated from `num_scrambles` random shuffles, as the original NARDINI does | far slower; pass a `seed` to make it reproducible |

```python
nardini_vectors("my_idrs.fasta", background=background)                                    # the defaults
nardini_vectors("my_idrs.fasta", background=background, null_method="scramble", seed=42)   # from shuffles
nardini_vectors("my_idrs.fasta", background=background, backend="iwd")                     # clustering instead
```

`num_scrambles` is only allowed with `null_method="scramble"`. Values from different backends are **not** comparable; `result.backend` and `result.null_method` record what produced them. [The guide](https://idptools-sparrow.readthedocs.io/en/latest/power_user/nardini_patterning.html) explains both options in full, and why there is no separate backend for kappa.

### GIN clusters

Every sequence gets a cluster, however little it resembles a human IDR, so check two things before believing one. `is_typical` says whether the sequence looks like a human IDR at all, and `separation` how clearly the nearest cluster beats the runner-up. `gin_report()` spells both out.

sparrow's centroids are the published ones refit to match its own vectors, because the published vectors include one incomplete window per sequence that sparrow leaves out. Every cluster keeps its number and description, and 97% of human IDRs keep their published cluster. [`docs/gin_centroids`](docs/gin_centroids/index.rst) explains it and compares the two.

For a non-human proteome or a designed library, you can **build your own clusters** instead:

```python
from sparrow.nardini import build_gin_reference, compare_gin_references

reference = build_gin_reference(result, k=30, seed=0)   # k-means, as GIN does
reference.save("my_clusters.npz")
compare_gin_references(reference)                       # how close is this to human GIN?
```

[The GIN guide](https://idptools-sparrow.readthedocs.io/en/latest/power_user/nardini_gin.html) covers all of this, and three example notebooks in [`examples/`](examples) show it at work: `nardini_from_protein_objects.ipynb` for one sequence, `nardini_module.ipynb` for a set, and `yeast_proteome_gin/` for a whole proteome.

**Please cite the original work** (Cohan et al. 2022 for NARDINI, King et al. 2024 for NARDINI+, and Ruff et al. 2026 for GIN). The bundled backgrounds, and the clusters behind the centroids, come from the [GIN resource](https://github.com/kierstenruff/RUFF_KING_Grammars_of_IDRs_using_NARDINI-) under the MIT licence. The [NARDINI guide](https://idptools-sparrow.readthedocs.io/en/latest/power_user/nardini.html) has the full citations.

## Amino-acid property profiles

Map a sequence onto any of the 500+ published AAindex scales as a windowed per-residue profile:

```python
p = Protein("MEEEKKKKSSSTTTDDDQQQQNNNN")
p.linear_property_profile("hydropathy-kyte-1982", window_size=9)
```

Indices are addressable by a readable `<meaning>-<author>-<year>` identifier or by AAindex accession; see `sparrow.data.aaindex.list_property_indices()`.

## Documentation

The notebooks in [`demos/`](demos) show all of sparrow at work, and are saved with their outputs. Start with [`sparrow_tour.ipynb`](demos/sparrow_tour.ipynb).

Full documentation is built with [Sphinx](https://www.sphinx-doc.org/) and lives in [`docs/`](docs). It is available online at https://idptools-sparrow.readthedocs.io/en/latest/.

It has six sections:

- an overview of what sparrow is, how it is organized and how to install it;
- the `Protein` object, with a page for each kind of thing it gives you;
- `sparrow.batch`, with every analysis it can be asked for;
- the null models;
- the power-user functions underneath;
- the full API reference.

There are also worked examples, guides to adding predictors and plugins, and how to cite sparrow.

To build it locally:

```bash
pip install -r docs/requirements.txt
python -m sphinx -b html docs docs/_build/html
```

## Citation

If you use the ALBATROSS predictors, please cite:

> Lotthammer, J. M.; Ginell, G. M.; Griffith, D.; Emenecker, R. J.; Holehouse, A. S.
> *Direct Prediction of Intrinsically Disordered Protein Conformational
> Properties from Sequence.* **Nat. Methods** 21, 465–476 (2024).

Otherwise, please for now cite as "sparrow: **S**equence **PAR**ameters for **R**egi**O**ns in **W**indows (https://github.com/idptools/sparrow)". A preprint will be forthcoming, at some point...

IMPORTANTLY: If you cite specific tools, metrics, parameters etc you MUST cite the original papers. Ignore sparrow citations if you want, but please ensure you cite the original authors of the key foundational work that sparrow provides access to.

## Development

```bash
git clone https://github.com/idptools/sparrow.git
cd sparrow
pip install -e ".[test]"     # or ".[dev]" to add pre-commit as well

# run the test suite (from the top of the repository)
pytest sparrow/tests
```

There is no build step.

Contributions are welcome — `sparrow` is designed so that new predictors and plugins are easy to add (see the developer guides in the documentation).

## Versions

The releases are listed on the [tags page](https://github.com/idptools/sparrow/tags), and [CHANGELOG.md](CHANGELOG.md) says what is in each. An installed copy reports its own version as `sparrow.__version__`, which is set from the git tags when it is built.

## License

Released under the MIT License — see [LICENSE](LICENSE).

Two bundled components are MIT-licensed by their own authors, and their notices ship beside them: the PLAAC port in `sparrow/sequence_analysis/plaac/` (see its `LICENSE.TXT`) and the NARDINI+ / GIN reference data in `sparrow/data/nardini/` (see `LICENSE-GIN`).

## Authors & acknowledgements

Built in the [Holehouse Lab](https://www.holehouselab.com/) by Alex Holehouse, Ryan Emenecker, Jeff Lotthammer, Nick Razo, Garrett Ginell, and Dan Griffith.

Copyright © 2020–2026 the SPARROW authors.
