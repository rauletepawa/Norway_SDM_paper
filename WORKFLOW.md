# Reproduction and training guide

This repository accompanies a study of 1,819 vascular plant taxa in Norway. A multi-label ResNet-18 uses nine CHELSA climate layers and elevation to predict plant assemblages. Analyses cover 11,470 fixed sites, historical climate (1991–2018) and two HIRHAM5 RCP8.5 projections.

**Redrawing results and fitting a model are different workflows.** The [quick start](README.md) uses derived data, not fresh predictions. Model-based analyses require weights, thresholds and prepared inputs. Raw occurrence records, regional raster archives, administrative boundaries and model weights are not distributed here.

## The selected figures

`python -m norway_sdm reproduce` reads `reference/` and the Norway boundary. It checks site IDs, coordinates, the historical baseline and the shared projection endpoint. It requires an empty output directory to avoid mixing published results with a new analysis. The source selection contained duplicate Theil–Sen files in format-specific subfolders; each is rendered once. Numeric download prefixes are not part of the filenames.

| Selected result | Source in `reference/` | Implementation in `norway_sdm/` |
|---|---|---|
| Table 1 and community maps | `community/` (three site tables) | `community_table.py`, `community_maps.py` |
| Clustering, violins and 12 attribution plots | `clusters_2018.csv`, `patch_means_2018_z.csv`, `ig_*.csv` | `clusters.py`, `variables.py`, `interpretation.py` |
| Bergen, Sandnes and Lindesnes | `examples.npz` (ten-channel patches, Bergen activations and scores) | `examples.py`, `bergen_figures.py`, `resnet_figure.py` |
| Alpine and forest co-occurrence | `cooccurrence/` (two original map panels) | `graphics.py` |
| Global vs adaptive TSS | Reported scores, not a model refit | `threshold_comparison.py` |
| Historical slopes, occupancy and turnover | `historical/` | `figure5.py`, `figure5_plots.py` |
| Projected changes and eight individual maps | `projections/` | `figure6.py` |

The selected paired 2018 richness and Shannon maps use 2018-only limits. The future maps and Pielou comparison use pooled limits. For common limits on every period, use `community --projections` with fitted models. The selected Figure 6 has A–H labels; `figure6 --plot-only` redraws it with journal labels (a)–(h) from the same output CSVs, replacing the composite.

Only **Bergen** (grid 127103) uses one location for all four input panels. The other locator and 2011 patch are **Sandnes** (grid 126931); the two projection examples are **Lindesnes** (site 44). They are not a time series. `examples` rebuilds `examples.npz` in the output directory, not in `reference/`.

`SDM_ROOT` defaults to the current directory and contains `data/` and `models/`. `SDM_MODELS` overrides the model directory. `SDM_OUTPUT` defaults to `results/`. Use a fresh input directory for a new data build. Use a separate `SDM_OUTPUT` for each analysis. For example, in PowerShell set `$env:SDM_OUTPUT = "results-new"`; in a POSIX shell use `export SDM_OUTPUT=results-new`.

## Analyses from the archived models

| Command after `python -m norway_sdm` | Output |
|---|---|
| `observations` | Recorded assemblages and selected GBIF species maps |
| `figure1` | Environmental inputs, activations, example predictions and 2018 temporal evaluation |
| `bergen` | Bergen example, including 2019 and both projection grids |
| `clusters` | Selected 2018 UMAP map and matching standardized climate violins, using the reference assignment and means |
| `ig --projections` | Recompute attribution tables and plots with Captum; a GPU is recommended |
| `community --projections` | Richness, threatened richness, Shannon entropy, Pielou evenness, local Sørensen dissimilarity, species and group maps |
| `figure5` | Nine predictor trend maps, endpoint dissimilarity and annual occupancy trajectories; `--plot-only` reads the site, occupancy and climate-range CSVs |
| `figure6` | Eight projected change maps in a 2 × 4 figure and two site-level CSVs. `figure6 --plot-only` redraws from those tables and the Norway boundary. |

Omit `--projections` for 2018 alone. `clusters --refit` fits UMAP and six K-means clusters to pooled ResNet features instead of using the selected assignment. Cluster numbers are arbitrary; use a separate output directory for refits.

### Input inventory

- `reference/species.json` fixes the output order. `clusters_2018.csv` preserves the selected map's embedding, coordinates and labels. The original sampling selected one 1 km cell per rounded 0.08-degree latitude/longitude bin with seed 42. `patch_means_2018_z.csv` and `ig_*.csv` contain derived values for redrawing figures.
- `models/`: each suffix below needs `RESNET18_55_FOCAL_tss_<suffix>` and `thresholds_FOCAL_RESNET18_55_tss_<suffix>.pkl`. Load only trusted pickle and checkpoint files.
- `data/Full_Scale/`: `sampled_grids_bin_008_<period>.pkl` for `2018`, `2019`, `rcp85_2021-2040` and `rcp85_2061-2080` as needed. For observations, evaluation or training use `NO_NORM_10_filtered_vectorized_gbif_assemblages_climatic_<period>_32.pkl` for `1991-2018` and `2018`. See the build steps below.
- Maps use [GADM 4.1 Norway](https://gadm.org/download_country.html) in `data/gadm41_NOR_shp.zip` (levels 0 and 2). The `threatened` column of `reference/historical/Predicted_occupancy.csv` fixes the 162 CR, EN or VU taxa matched by scientific name against the [Norwegian Red List 2021](https://artsdatabanken.no/lister/rodlisteforarter/2021). No occupancy predictions are used for classification. To independently verify membership, supply `data/interesting species.xlsx` with columns `Vitenskapelig navn` and `Kategori 2021`; a mismatch stops the analysis.

| Checkpoint suffix | Use | Global threshold |
|---|---|---:|
| `1991-2017_full_v2` | 2018 temporal evaluation, `community` maps, attribution and embeddings | 0.50829113 |
| `1991-2018_FUTURE_full` | Both future periods, every historical year in Figure 5, and all three periods in Figure 6 | 0.51554757 |

Both archived ResNet-18 checkpoints have first-layer weights of shape `(64, 10, 7, 7)`. The weights establish the channel count, not the variable names. After removing the extra layer from the archived GBIF data, all nine climate bands matched their named CHELSA windows pixel for pixel across 59,074 assemblages. The original training logs are incomplete; earlier 11-channel experiments are not the paper models.

Each protocol fixes its own scaling and averages finite species thresholds. The historical series is a retrospective comparison, not an independent test. Unlike Figure 6, `community --projections` uses different checkpoints for 2018 and the future. Do not subtract those tables to estimate change. GBIF non-records are not confirmed absences. Scores are not abundance estimates.

### Figure 6: projected changes in plant diversity and composition

Run `python -m norway_sdm figure6` with all three fixed-site grids. The figure uses 2018 annual climate and HIRHAM5 RCP8.5 projections for **2021–2040** and **2061–2080**, labelled 2040 and 2080 for brevity. These are climate windows, not individual forecast years. All periods use the same ten-channel model, scaling, threshold and Figure 5 inference layout. The 2018 baseline is in the training period. Differences are model projections, not observed trends or causal estimates.

`results/Figure 6/` contains the combined PDF, 300 dpi TIFF and PNG, and `Changes_2018-2040.csv` and `Changes_2040-2080.csv`. `Individual maps/` contains panels A–H in the same formats, each with its own legend and climate windows. Each CSV row pairs the same site ID and coordinates. In the combined figure, panels (a)–(c) and (e)–(g) show later minus earlier values:

- **(a), (e) — Richness:** net change in the number of predicted presences among 1,819 taxa.
- **(b), (f) — Red List richness:** the same difference restricted to the 162 modelled CR, EN or VU taxa on the 2021 Norwegian Red List.
- **(c), (g) — Evenness:** normalize the occurrence scores of predicted-present taxa to sum to one at each site. Divide their Shannon entropy by the natural logarithm of their richness before differencing. The figure multiplies changes by 1,000 for readability; the CSVs retain unscaled values. This describes evenness of model scores, not measured abundance.
- **(d), (h) — Sørensen dissimilarity:** one minus twice the shared species count divided by the sum of the two richness counts. Compare binary species sets directly, without neighbours or subtraction. A value of 0 indicates identical sets and 1 no overlap. This measures compositional difference, not the identities of individual replacements.

Means are unweighted across sites. Each column shares one scale across both rows. The three change columns use symmetric inverse-hyperbolic-sine colour scales to show small differences without clipping large ones; Sørensen is linear from 0 to 1.

## Rebuild inputs and retrain

Run these stages from the repository root, **not** from `norway_sdm/`. Start with the GADM ZIP in `data/`. The complete climate cache needs roughly 15 GB before GBIF archives, intermediate grids, models and outputs. PyTorch downloads ImageNet weights on first use. For GPU training, install a compatible PyTorch 2.8 / torchvision 0.23 build first.

```sh
Rscript -e "install.packages(c('rgbif','dplyr','CoordinateCleaner','lubridate'), repos='https://cloud.r-project.org')"
Rscript gbif.R
python -m norway_sdm chelsa --elevation --include-2019 --projections
python -m norway_sdm prepare
python -m norway_sdm sites --include-2019 --projections
python -m norway_sdm train --end-year 2017 --epochs 30 --seed 42
python -m norway_sdm train --end-year 2018 --epochs 30 --seed 42
```

1. **GBIF.** Use a current R installation with `rgbif` 3.9 or newer. Set `GBIF_USER`, `GBIF_PWD` and `GBIF_EMAIL` outside the project before requesting data. Run `Rscript gbif.R` to request Norwegian Tracheophyta records or `Rscript gbif.R DOWNLOAD_KEY` to reuse a compatible GBIF SIMPLE_CSV download. Save and cite the [GBIF](https://www.gbif.org/) download DOI written to `data/gbif/citation.txt`. The script checks WGS84 bounds and applies CoordinateCleaner screens for capitals, centroids, equal coordinates, GBIF headquarters, institutions, sea and zeros. It writes `data/gbif/occurrences.csv`. A fresh query is not the original occurrence snapshot.
2. **Climate.** `chelsa` caches nine annual layers from [CHELSA](https://chelsa-climate.org/) EUR11 observations v2.1 (252 Norwegian windows, about 1.95 GB cached). Add `--include-2019` for Bergen. `--elevation` downloads `data/dem_latlong.nc` (3.61 GB); `--projections` downloads 18 HIRHAM5 RCP8.5 v1.0 rasters (8.95 GB) into `data/Future/HIRHAM5/rcp85/<period>/`. The downloader keeps existing files. Inputs require a raster with 30 arc-second `lat`, `lon` axes. Respect each provider's citation and redistribution terms.
3. **Preparation.** Run `python -m norway_sdm prepare` and `python -m norway_sdm sites --include-2019 --projections` (omit optional periods if unavailable). Screening removes invalid records, duplicates and flagged coordinates. Points are intersected with Norway and assigned to 1 km UTM 33N cells. Retain cell-years with at least five distinct species, then taxa present in at least ten assemblages and in the frozen model index. Elevation comes from the DEM, not the occurrence metadata. New 32 × 32 patches contain `gdd5, bio12d, swe, bio01d, bio04d, cdd, fd, bio15d, scd, alt` in that order. For archived 11-channel GBIF patches only, discard the second layer (`prsd`) before normalization, training or prediction. New training runs record the input order in `run.json`.
4. **Training.** For example, run `python -m norway_sdm train --end-year 2017 --epochs 30 --seed 42` or use `--end-year 2018`. These are example settings, **not a verified reconstruction of the final run**. The recipe initializes from ImageNet, trains the new input convolution and classifier for three epochs, then unfreezes all weights. It uses focal loss, AdamW, five warm-up epochs and cosine decay. A seeded 15% validation split within the selected years chooses the lowest validation loss. Per-taxon cutoffs maximize validation TSS; single-class taxa are excluded from the cutoff mean. Splitting by assemblage does not guarantee spatial independence.

New weights, thresholds, `split.csv` (cell, year and subset) and `run.json` (seed, channels, learning rates, losses and selected threshold) go to `results/retrained/<end-year>/`. To use a new fit, point `SDM_MODELS` at its directory and select a new `SDM_OUTPUT`. For commands spanning both protocols, collect both model/threshold pairs in one directory. Do not replace the original files. The exact original split, sampler, stopping epoch and complete run configuration were not recovered. The comparison CNN and ViT scores are reported values only; these are not reconstructed training runs.

## Interpretation and provenance

- **IG:** attribute each taxon's logit against a zero baseline in normalized space (50 integration steps). Sum absolute pixel attributions per channel, average over predicted-presence sites, then divide by the sum of the ten channel means. Shares sum to one per taxon and period; they do not give effect direction or occurrence probability. The display label `MAP` denotes the `bio12d` input (mean daily precipitation), not an annual total.
- **Clusters:** the map and violins share site IDs. Violins standardize each variable's patch means across all 11,470 sites, not within clusters.
- **Figure 5:** Theil–Sen slopes use all 28 annual center-pixel values. `Site_trends_and_Sorensen.csv` retains the original units per decade. For the maps, divide each slope by its variable's maximum minus minimum across all 11,470 sites and 28 years (`Climate_ranges_1991-2018.csv`). This is equivalent to fitting slopes after 0–1 normalization, independent of ResNet scaling. `Standardized_Theil_Sen_1991-2018.csv` records these fractions of the observed range per decade. All maps use the largest absolute standardized slope across the nine climate predictors as symmetric limits, with no percentile clipping. Static elevation is not a trend variable. Regenerate older ten-variable tables with `figure5` before using `--plot-only`.
- **Community change:** Sørensen compares the 1991 and 2018 binary communities directly. Annual occupancy is the fraction of sampled sites above threshold, not land area. Local Sørensen in `community` instead averages comparisons with the four nearest sites.
- **Co-occurrence:** at least three of eight taxa in each group. `community` computes counts from predictions. The optional `archived-maps` command only reformats the original `Images/Alpine-Treeline_2021-2040_Species_Co-occurrence_in_Norway.png` and `Images/Alpine_Treeline_2061-2080_Species_Co-occurrence_in_Norway.png`. The first archived panel reports 3,882 alpine and 8,227 forest sites, whereas the current checkpoint yields 3,881 and 8,228. Keep these versions distinct.
- **Evaluation:** the reported comparison table and the recomputed Figure 1 metrics have different provenance. The archived model gives macro/micro/weighted TSS of 0.406/0.548/0.328 on 5,029 assemblages in 2018. The reported table lists 0.380/0.557/0.302. The historical comparison runs' channel lists cannot be verified from the table. Use Figure 1 for the ten-channel temporal evaluation. Figure 1 assigns zero sensitivity to the 247 taxa without 2018 records.
