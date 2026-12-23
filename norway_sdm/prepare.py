"""Build the training assemblages and fixed-site prediction grids."""

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import contains_xy

from .chelsa import DEM, projection_path
from .climate import annual_inputs, netcdf_patches
from .study import CHANNELS, DATA, INPUTS, PERIODS, REFERENCE, SHAPE, species_index


def grid_records(records, land):
    records = records.dropna(subset=["decimalLongitude", "decimalLatitude", "year", "species"])
    records = records.loc[records.year.between(1991, 2018) & records.species.ne("")]
    points = gpd.points_from_xy(records.decimalLongitude, records.decimalLatitude, crs=4326).to_crs(
        32633
    )
    inside = contains_xy(land, points.x, points.y)
    xmin, ymin, _, ymax = map(int, land.bounds)
    height = len(range(ymin, ymax, 1000))
    col = np.floor_divide(points.x[inside] - xmin, 1000).astype(int)
    row = np.floor_divide(points.y[inside] - ymin, 1000).astype(int)
    return records.loc[inside, ["year", "species"]].assign(grid_index=col * height + row)


def group_records(records, land):
    records = records.drop_duplicates(["grid_index", "year", "species"])
    keys = ["grid_index", "year"]
    records = records.loc[records.groupby(keys).species.transform("size") >= 5]
    index = species_index()
    support = records.species.value_counts()
    keep = index.intersection(support[support >= 10].index)
    frame = (
        records.loc[records.species.isin(keep)]
        .groupby(keys)
        .species.agg(lambda names: sorted(names))
        .reset_index()
    )
    if frame.empty:
        raise ValueError("No assemblages survived the richness, frequency and model-index filters")
    xmin, ymin, _, ymax = map(int, land.bounds)
    col, row = np.divmod(frame.grid_index.to_numpy(), len(range(ymin, ymax, 1000)))
    centers = gpd.points_from_xy(
        xmin + 1000 * col + 500, ymin + 1000 * row + 500, crs=32633
    ).to_crs(4326)
    frame["longitude"], frame["latitude"] = centers.x, centers.y
    vectors = np.zeros((len(frame), len(index)), dtype=bool)
    for i, names in enumerate(frame.species):
        vectors[i, index.get_indexer(names)] = True
    frame["species_vector"] = list(vectors)
    return frame


def prepare_training():
    DATA.mkdir(parents=True, exist_ok=True)
    paths = {
        period: DATA / f"NO_NORM_10_filtered_vectorized_gbif_assemblages_climatic_{period}_32.pkl"
        for period in ("1991-2018", "2018")
    }
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"Use a fresh SDM_ROOT to preserve {path}")
    land = gpd.read_file(SHAPE).to_crs(32633).geometry.union_all()
    path = DATA.parent / "gbif" / "occurrences.csv"
    chunks = pd.read_csv(
        path, chunksize=250_000, usecols=["species", "year", "decimalLongitude", "decimalLatitude"]
    )
    records = pd.concat(
        [grid_records(chunk, land).drop_duplicates() for chunk in chunks], ignore_index=True
    )
    frame = group_records(records, land)
    if set(frame.year) != set(range(1991, 2019)):
        raise ValueError("Expected GBIF data for every year from 1991 through 2018")
    years = []
    for year, sites in frame.groupby("year"):
        _, patches = annual_inputs(int(year), sites, netcdf_patches(DEM, sites))
        years.append(sites.assign(climatic_map=list(patches)))
    frame = pd.concat(years).sort_index()
    frame.to_pickle(paths["1991-2018"])
    frame.loc[frame.year == 2018].to_pickle(paths["2018"])


def prepare_sites(projections=False, include_2019=False):
    DATA.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(REFERENCE / "clusters_2018.csv", index_col="site_id")[
        ["longitude", "latitude"]
    ]
    altitude = netcdf_patches(DEM, sites)
    periods = list(PERIODS if projections else PERIODS[:1])
    if include_2019:
        periods.append("2019")
    for period in periods:
        suffix = f"rcp85_{period}" if "-" in period else period
        path = DATA / f"sampled_grids_bin_008_{suffix}.pkl"
        if path.exists():
            print(f"Keeping existing grid: {path}")
            continue
        if "-" in period:
            patches = np.empty((len(sites), 32, 32, len(INPUTS)), dtype="f4")
            for i, variable in enumerate(CHANNELS):
                patches[..., i] = netcdf_patches(projection_path(period, variable), sites)
            patches[..., -1] = altitude
        else:
            _, patches = annual_inputs(int(period), sites, altitude)
        temporary = path.with_suffix(".part")
        sites.assign(climatic_map=list(patches)).to_pickle(temporary)
        temporary.replace(path)
