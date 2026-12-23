"""Study inputs and the two fixed prediction protocols."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SDM_ROOT", ".")).resolve()
DATA = ROOT / "data" / "Full_Scale"
MODELS = Path(os.environ.get("SDM_MODELS", ROOT / "models")).resolve()
OUTPUT = Path(os.environ.get("SDM_OUTPUT", "results")).resolve()
REFERENCE = Path(__file__).resolve().parents[1] / "reference"
SHAPE = f"zip://{(ROOT / 'data' / 'gadm41_NOR_shp.zip').as_posix()}!gadm41_NOR_0.shp"
DPI = 300
CHANNELS = ("gdd5", "bio12d", "swe", "bio01d", "bio04d", "cdd", "fd", "bio15d", "scd")
INPUTS = CHANNELS + ("alt",)
PERIODS = ("2018", "2021-2040", "2061-2080")
KEY_TAXA = (
    "Quercus petraea",
    "Calluna vulgaris",
    "Alnus glutinosa",
    "Picea abies",
    "Betula pendula",
    "Salix herbacea",
    "Salix reticulata",
    "Ranunculus glacialis",
    "Vaccinium myrtillus",
)


def species_index():
    index = json.loads((REFERENCE / "species.json").read_text(encoding="utf-8"))
    if sorted(index.values()) != list(range(1819)):
        raise ValueError("Expected the original contiguous 1,819-taxon model index")
    return pd.Index(sorted(index, key=index.get), name="species")


def threatened_species():
    table = pd.read_csv(
        REFERENCE / "historical" / "Predicted_occupancy.csv",
        usecols=["species", "threatened"],
        index_col="species",
    )
    if (
        not table.index.equals(species_index())
        or table.threatened.dtype != bool
        or table.threatened.sum() != 162
    ):
        raise ValueError("Expected the 162 matched Norwegian Red List taxa in model order")
    mask = table.threatened.to_numpy()
    workbook = ROOT / "data" / "interesting species.xlsx"
    if workbook.is_file():
        frame = pd.read_excel(workbook)
        names = frame.loc[frame["Kategori 2021"].isin(["CR", "EN", "VU"]), "Vitenskapelig navn"]
        if not np.array_equal(mask, table.index.isin(names)):
            raise ValueError("The supplied Red List extract differs from the study's taxon flags")
    return mask


def ten_channels(patch):
    if patch.shape == (32, 32, len(INPUTS)):
        return patch
    if patch.shape == (32, 32, 11):
        # Archived GBIF patches stored prsd between gdd5 and bio12d.
        return np.delete(patch, 1, axis=2)
    raise ValueError(f"Unexpected raw patch shape: {patch.shape}")


def assemblages(period="1991-2018"):
    path = DATA / f"NO_NORM_10_filtered_vectorized_gbif_assemblages_climatic_{period}_32.pkl"
    frame = pd.read_pickle(path)
    if frame.empty or frame.duplicated(["grid_index", "year"]).any():
        raise ValueError("Expected distinct grid-year assemblages")
    return frame


def site_grid(period):
    if period not in (*PERIODS, "2019"):
        raise ValueError(f"Unknown period: {period}")
    suffix = period if period in ("2018", "2019") else f"rcp85_{period}"
    grid = pd.read_pickle(DATA / f"sampled_grids_bin_008_{suffix}.pkl")
    if any(patch.shape != (32, 32, len(INPUTS)) for patch in grid.climatic_map):
        raise ValueError("Expected ten-channel prediction grids")
    if not grid.index.is_unique or grid[["latitude", "longitude"]].duplicated().any():
        raise ValueError("Prediction sites must have unique IDs and coordinates")
    reference = pd.read_csv(REFERENCE / "clusters_2018.csv", index_col="site_id")
    columns = ["longitude", "latitude"]
    pd.testing.assert_frame_equal(
        pd.DataFrame(grid[columns]), reference[columns], check_names=False, rtol=0, atol=1e-8
    )
    return grid
