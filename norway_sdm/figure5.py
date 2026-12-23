"""Historical climate trends and predicted community change at fixed Norwegian sites."""

import numpy as np
import pandas as pd

from .climate import annual_inputs
from .figure5_plots import climate_ranges, plot_figures
from .model import FULL, predict
from .study import CHANNELS, OUTPUT, site_grid, species_index, threatened_species

DEST = OUTPUT / "Figure 5"
YEARS = np.arange(1991, 2019)


def theil_sen(values):
    """Exact median of all 378 pairwise slopes per site, in units per decade."""
    if values.ndim != 3 or len(values) != len(YEARS) or not np.isfinite(values).all():
        raise ValueError("Expected a complete annual series for every site and variable")
    start, end = np.triu_indices(len(YEARS), k=1)
    slopes = np.empty(values.shape[1:], dtype=float)
    for i in range(values.shape[2]):
        series = values[:, :, i].astype(float)
        rates = (series[end] - series[start]) / (YEARS[end] - YEARS[start])[:, None]
        slopes[:, i] = 10 * np.median(rates, axis=0, overwrite_input=True)
    return slopes


def temporal_sorensen(first, last):
    total = first.sum(axis=1) + last.sum(axis=1)
    if (total == 0).any():
        raise ValueError("Sørensen dissimilarity is undefined for two empty communities")
    return np.logical_xor(first, last).sum(axis=1) / total


def analyse():
    grid = site_grid("2018")
    sites = grid[["longitude", "latitude"]].copy()
    sites.index.name = "site_id"
    if not sites.index.is_unique or sites.duplicated().any():
        raise ValueError("Expected distinct sampled grid points")
    altitude = np.stack([a[:, :, -1] for a in grid.climatic_map])
    model, threshold = FULL.load()
    species = species_index()
    occupancy = pd.DataFrame({"species": species, "threatened": threatened_species()})
    print(f"{FULL.checkpoint}: {len(sites)} sites, {len(species)} taxa, threshold {threshold:.8f}")
    annual = []
    for year in YEARS:
        centers, patches = annual_inputs(year, sites, altitude)
        if year == 2018:
            np.testing.assert_array_equal(patches, np.stack(grid.climatic_map))
        annual.append(centers)
        present = (
            predict(model, FULL.normalize(patches), batch_size=128, contiguous=False) >= threshold
        )
        del patches
        if present.shape != (len(sites), len(species)):
            raise ValueError(f"Unexpected prediction shape for {year}: {present.shape}")
        occupancy[str(year)] = present.mean(axis=0)
        if year == YEARS[0]:
            first = present
        print(f"{year}: {present.sum():,} predicted presences", flush=True)

    annual = np.stack(annual)
    sites[list(CHANNELS)] = theil_sen(annual)
    climate_ranges(annual).to_csv(DEST / "Climate_ranges_1991-2018.csv")
    sites["richness_1991"] = first.sum(axis=1)
    sites["richness_2018"] = present.sum(axis=1)
    sites["shared_species"] = (first & present).sum(axis=1)
    sites["sorensen"] = temporal_sorensen(first, present)
    sites.to_csv(DEST / "Site_trends_and_Sorensen.csv")
    occupancy.to_csv(DEST / "Predicted_occupancy.csv", index=False)


def run(plot_only=False):
    DEST.mkdir(parents=True, exist_ok=True)
    if not plot_only:
        analyse()
    plot_figures(DEST, YEARS)
