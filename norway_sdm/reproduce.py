"""Render the archived paper selection without loading checkpoints or raw occurrence data."""

from shutil import copyfile

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import clusters, community_maps, examples, figure5, figure6, graphics, threshold_comparison
from .study import OUTPUT, PERIODS, REFERENCE, ROOT, SHAPE, threatened_species
from .variables import plot_ig


def matched_sites(path, coordinates):
    table = pd.read_csv(path, index_col="site_id")
    if not table.index.is_unique or not table[["longitude", "latitude"]].equals(coordinates):
        raise ValueError(f"Site IDs or coordinates do not match the study grid: {path.name}")
    return table


def read_tables():
    coordinates = pd.read_csv(REFERENCE / "clusters_2018.csv", index_col="site_id")[
        ["longitude", "latitude"]
    ]
    if len(coordinates) != 11470 or coordinates.duplicated().any():
        raise ValueError("Expected 11,470 distinct study locations")
    community = {
        period: matched_sites(
            REFERENCE / "community" / f"{period}_community_metrics.csv", coordinates
        )
        for period in PERIODS
    }
    historical = matched_sites(
        REFERENCE / "historical" / "Site_trends_and_Sorensen.csv", coordinates
    )
    first, second = [
        matched_sites(REFERENCE / "projections" / f"Changes_{period}.csv", coordinates)
        for period in figure6.INTERVALS
    ]
    np.testing.assert_array_equal(historical.richness_2018, first.richness_before)
    for field in ("richness", "redlisted", "evenness"):
        np.testing.assert_array_equal(first[f"{field}_after"], second[f"{field}_before"])
    return community


def run():
    boundary = ROOT / "data" / "gadm41_NOR_shp.zip"
    if not boundary.is_file():
        raise FileNotFoundError(f"Download the Norway GADM 4.1 shapefile archive to {boundary}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if any(OUTPUT.iterdir()):
        raise FileExistsError(
            "Set SDM_OUTPUT to an empty folder to keep reference and fresh runs separate"
        )
    community = read_tables()
    red = threatened_species()
    interpretation = OUTPUT / "interpretation"
    for source, pattern, destination in (
        (REFERENCE / "historical", "*.csv", figure5.DEST),
        (REFERENCE / "projections", "*.csv", figure6.DEST),
        (REFERENCE / "community", "*.csv", OUTPUT),
        (REFERENCE, "ig_*.csv", interpretation),
    ):
        destination.mkdir(exist_ok=True)
        for path in source.glob(pattern):
            copyfile(path, destination / path.name)

    print("Rendering Table 1 and community maps", flush=True)
    norway = gpd.read_file(SHAPE).to_crs(4326)
    with plt.rc_context({"font.sans-serif": ["DejaVu Sans"]}):
        community_maps.render(community, norway, len(red), red.sum(), selected=True)
    print("Rendering site examples, interpretation and model comparison", flush=True)
    examples.redraw()
    clusters.run()
    with plt.rc_context({"pdf.fonttype": 3}):
        for period in PERIODS:
            plot_ig(period, interpretation)
    threshold_comparison.run()
    graphics.plot_archived_cooccurrence(REFERENCE / "cooccurrence")
    print("Rendering historical trends and projected changes", flush=True)
    figure5.run(plot_only=True)
    figure6.run(plot_only=True, journal_labels=False)
