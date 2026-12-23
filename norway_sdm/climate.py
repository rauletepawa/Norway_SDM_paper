"""Extract site-centred CHELSA patches in the study's original raster order."""

import numpy as np

from .chelsa import CACHE
from .study import CHANNELS, INPUTS


def nearest(axis, coordinates):
    step = np.diff(axis)
    if not len(step) or not np.allclose(abs(step), 1 / 120) or not np.allclose(step, step[0]):
        raise ValueError("Expected regular 30 arc-second coordinates")
    idx = np.rint((coordinates - axis[0]) / step[0]).astype(int)
    if idx.min() < 16 or idx.max() + 16 > len(axis):
        raise ValueError("A 32 x 32 patch extends outside the raster window")
    return idx


def windows(values, rows, cols):
    return np.lib.stride_tricks.sliding_window_view(values, (32, 32))[rows - 16, cols - 16]


def annual_inputs(year, sites, altitude):
    climate = {}
    for variable in CHANNELS:
        with np.load(CACHE / f"{variable}_{year}.npz") as data:
            if not climate:
                lat, lon = data["lat"], data["lon"]
                rows = nearest(lat, sites.latitude.to_numpy())
                cols = nearest(lon, sites.longitude.to_numpy())
            else:
                np.testing.assert_allclose(data["lat"], lat, rtol=0, atol=1e-7)
                np.testing.assert_allclose(data["lon"], lon, rtol=0, atol=1e-7)
            climate[variable] = data["values"]
    missing = np.isnan(climate["swe"])
    if np.any(climate["scd"][missing] != 0):
        raise ValueError(f"Missing SWE where snow cover was recorded in {year}")
    climate["swe"][missing] = 0
    patches = np.empty((len(sites), 32, 32, len(INPUTS)), dtype="f4")
    for i, variable in enumerate(CHANNELS):
        patches[..., i] = windows(climate[variable], rows, cols)
    patches[..., -1] = altitude
    centers = patches[:, 16, 16, :-1].copy()
    if not np.isfinite(patches).all():
        raise ValueError(f"Missing environmental data in {year}")
    return centers, patches


def netcdf_patches(path, sites):
    from netCDF4 import Dataset

    with Dataset(path) as dataset:
        (field,) = [v for v in dataset.variables.values() if v.dimensions[-2:] == ("lat", "lon")]
        rows = nearest(np.asarray(dataset["lat"][:]), sites.latitude.to_numpy())
        cols = nearest(np.asarray(dataset["lon"][:]), sites.longitude.to_numpy())
        bottom, left = rows.min() - 16, cols.min() - 16
        band = field[..., bottom : rows.max() + 16, left : cols.max() + 16]
        values = np.ma.filled(band, 0).squeeze().astype("f4")
        if values.ndim != 2:
            raise ValueError(f"Expected one raster in {path}")
        return windows(values, rows - bottom, cols - left)
