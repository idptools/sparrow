# Demo notebooks

These notebooks show what sparrow can do. Each has been run and saved with its outputs, so you can read it here without running anything. Start with [sparrow_tour](sparrow_tour.ipynb), which covers a little of everything in one protein, and go from there to whichever you need.

| Notebook | What it covers |
|---|---|
| [sparrow_tour](sparrow_tour.ipynb) | A little of everything, mostly with yeast Sup35 |
| [sequence_parameters](sequence_parameters/sequence_parameters.ipynb) | Composition, charge, hydrophobicity, patterning, complexity, and profiles along the sequence |
| [predictors](predictors/predictors.ipynb) | Every deep-learning predictor: disorder, secondary structure, IDR dimensions, localization signals, transmembrane regions, phosphosites, activation domains and phase separation |
| [polymer_models](polymer_models/polymer_models.ipynb) | Polymer models and their distance distributions, and predicted IDR dimensions compared with them |
| [annotations](annotations/annotations.ipynb) | Low-complexity and prion-like domains, linear motifs, mutations, phosphoisoforms, alignments and plugins |
| [batch](batch/batch.ipynb) | Whole proteomes: `sparrow.batch`, tables of features, and predictions as arrays |
| [null_models](null_models/null_models.ipynb) | Null models of a sequence with `sparrow.null`, and how to choose one |

## Plots

| Notebook | What it covers |
|---|---|
| [protein_viz_2](protein_visualization/protein_viz_2.ipynb) | `Protein.visualize`, which draws a protein from its own analyses. Start here |
| [demo2](protein_visualization/demo2.ipynb) | From a sequence to its IDRs, their properties and a figure |
| [demo](protein_visualization/demo.ipynb) | Every kind of track, made by hand with `sparrow.visualize.proteinvis` |
| [protein_viz_1](protein_visualization/protein_viz_1.ipynb) | One detailed figure of Med15, made by hand |

## NARDINI+ and GIN clusters

These are in [`examples/`](../examples).

| Notebook | What it covers |
|---|---|
| [nardini_from_protein_objects](../examples/nardini_from_protein_objects.ipynb) | NARDINI+ for one sequence, with `Protein.nardini` |
| [nardini_module](../examples/nardini_module.ipynb) | NARDINI+ for many sequences, backgrounds, and assigning GIN clusters |
| [yeast_idrome_gin_construction](../examples/yeast_proteome_gin/yeast_idrome_gin_construction.ipynb) | Making GIN clusters of our own from the yeast proteome |

[sparrow_walk_through](../examples/sparrow_walk_through.ipynb), also in `examples/`, is an older and longer introduction.

## Running them

The notebooks need Jupyter (`pip install jupyter`) and a copy of the repository, since most of them read the yeast proteome in `examples/yeast_proteome_gin/`. A few cells need something more, and say so: the alignments in `sparrow_tour` and `annotations` need the `alignment` extra, and `pLDDT2` in `predictors` needs PARROT 2. The last cell of `batch` fetches a sequence from UniProt, so it needs the internet.
