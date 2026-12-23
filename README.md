# Vascular plant distributions in Norway

This repository accompanies a study of **1,819 vascular plant taxa at 11,470 Norwegian sites**. A multi-label ResNet-18 uses nine CHELSA climate predictors and elevation. It covers historical conditions (1991–2018) and HIRHAM5 RCP8.5 projections for 2021–2040 and 2061–2080.

## Redraw the paper results

Use Python 3.10 in a virtual environment. Download the [GADM 4.1 Norway shapefile ZIP](https://geodata.ucdavis.edu/gadm/gadm4.1/shp/gadm41_NOR_shp.zip) and save it **without extracting** as `data/gadm41_NOR_shp.zip`. Run from this directory:

```sh
python -m pip install -r requirements.txt
python -m norway_sdm reproduce
```

This writes Table 1, community maps, ResNet examples, clusters, attributions, threshold comparisons, historical trends and projected changes to an empty `results/` directory. The command uses the supplied `reference/` data. **No GBIF account, model weights, GPU or original notebooks are needed to redraw the figures.** Arial was used for some panels; DejaVu Sans is the fallback.

For a quick example without the boundary file, run `python -m norway_sdm ig --reference`. Use a separate `SDM_OUTPUT` directory for experiments so they do not overwrite the paper results.

## Rebuild the analysis

See the [workflow guide](WORKFLOW.md) for the figure-to-code index, input files, GBIF download and cleaning, CHELSA downloads, patch construction, training, inference and interpretation. `gbif.R` handles occurrences; `norway_sdm/` contains the Python pipeline. Run `python -m norway_sdm --help` to list commands and `python -m unittest discover -s tests` for the offline tests.

**Retraining is a reconstruction**, not a guarantee of identical weights. The original split and complete training settings are unavailable. The guide distinguishes model predictions from archived scores and explains which results use different fitted models.
