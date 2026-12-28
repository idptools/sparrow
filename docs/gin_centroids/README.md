# Published and corrected GIN centroids

Why sparrow's GIN centroids are not the published ones, and how the two compare. The write-up is [`index.rst`](index.rst), which is also a page in the documentation.

| File | What it holds |
|---|---|
| `index.rst` | The explanation and the comparison |
| `published_gin_centroids_human_v1.csv` | The 30 human GIN clusters as published by Ruff et al. (*Cell* 2025): description, number of IDRs, and the 90 centroid coordinates (z-scores) |
| `gin_centroid_shifts.csv`, `gin_cluster_sizes.csv`, `gin_centroid_comparison.svg` | The per-cluster tables and the figure on the page, made by `devtools/scripts/compare_gin_centroids.py` |

**Do not assign sparrow's vectors to the published centroids.** They were fit to vectors computed with a different set of patterning windows. They are kept here as a record, and because sparrow's centroids are refit from them. The centroids to use are the ones `sparrow.nardini.load_gin_reference` returns.

The published centroids are redistributed from the [GIN resource](https://github.com/kierstenruff/RUFF_KING_Grammars_of_IDRs_using_NARDINI-) under its MIT licence ([`LICENSE-GIN`](../../sparrow/data/nardini/LICENSE-GIN)). [`SOURCES.md`](../../sparrow/data/nardini/SOURCES.md) has the citation and full provenance.
