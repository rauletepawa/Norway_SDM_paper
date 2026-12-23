"""Download CHELSA annual windows, elevation and HIRHAM5 projections."""

import io
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from urllib.error import URLError
from urllib.request import Request, urlopen

import h5py
import numpy as np
from scipy.io import netcdf_file

from .study import CHANNELS, DATA, PERIODS

SOURCE = "https://os.zhdk.cloud.switch.ch/chelsav2"
BASE = f"{SOURCE}/EUR11/obs/annual/V2.1"
CACHE = DATA / "CHELSA_EUR11_V2.1"
DEM = DATA.parent / "dem_latlong.nc"
FIELDS = {
    "gdd5": "tas",
    "bio12d": "pr",
    "swe": "Band1",
    "bio01d": "tas",
    "bio04d": "tas",
    "cdd": "number_of_cdd_periods_with_more_than_5days_per_time_period",
    "fd": "frost_days_index_per_time_period",
    "bio15d": "pr",
    "scd": "Band1",
}
# Fixed window around all sampled sites, including a 16-pixel margin.
ROWS, COLS = slice(4300, 5930), slice(5800, 9130)


def fetch(url, start, stop):
    for attempt in range(4):
        try:
            req = Request(url, headers={"Range": f"bytes={start}-{stop - 1}"})
            with urlopen(req, timeout=90) as response:
                if response.status != 206 or not response.headers["Content-Range"].startswith(
                    f"bytes {start}-{stop - 1}/"
                ):
                    raise ValueError(f"Server did not return the requested range for {url}")
                data = response.read()
                if len(data) != stop - start:
                    raise IncompleteRead(data, stop - start - len(data))
                return data, int(response.headers["Content-Range"].split("/")[-1])
        except (URLError, IncompleteRead, TimeoutError, ConnectionError) as exc:
            if attempt == 3:
                raise
            print(f"Retrying {url}: {exc}", flush=True)
            time.sleep(2**attempt)


class WindowFile(io.BytesIO):
    """Serve the header and northern latitude band; fetch HDF5 index nodes on demand."""

    def __init__(self, url, itemsize):
        header, self.size = fetch(url, 0, 524288)
        super().__init__(header)
        self.url = url
        # EUR11 stores uncompressed west-to-east scanlines, south to north.
        # Allow space for interleaved HDF5 chunk indexes.
        self.start = self.size - (6077 - ROWS.start) * 13147 * itemsize - 524288
        stop = self.size - (6077 - ROWS.stop) * 13147 * itemsize
        self.band, _ = fetch(url, self.start, stop)

    def seek(self, offset, whence=0):
        if whence == 2:
            return super().seek(self.size + offset)
        return super().seek(offset, whence)

    def readinto(self, buf):
        start = self.tell()
        end = start + len(buf)
        if end <= len(self.getbuffer()):
            return super().readinto(buf)
        if self.start <= start and end <= self.start + len(self.band):
            buf[:] = memoryview(self.band)[start - self.start : end - self.start]
        elif len(buf) <= 65536:
            buf[:], _ = fetch(self.url, start, end)
        else:
            raise ValueError(f"Unexpected layout in {self.url}: {start}:{end}")
        self.seek(end)
        return len(buf)


def read_window(variable, year):
    if variable not in CHANNELS:
        raise ValueError(f"Unknown climate predictor: {variable}")
    url = f"{BASE}/{variable}/CHELSA_EUR11_obs_{variable}_{year}_V.2.1.nc"
    itemsize = 2 if variable in ("bio01d", "bio04d", "scd") else 4
    with WindowFile(url, itemsize) as source:
        if source.getvalue().startswith(b"CDF"):
            # The two snow grids are classic NetCDF, not HDF5. Map only the
            # downloaded rows of the final, contiguous Band1 variable.
            with tempfile.TemporaryFile() as tmp:
                tmp.write(source.getvalue())
                tmp.seek(source.start)
                tmp.write(source.band)
                tmp.truncate(source.size)
                tmp.seek(0)
                with netcdf_file(tmp, mmap=True) as nc:
                    lat = nc.variables["lat"][ROWS].copy()
                    lon = nc.variables["lon"][COLS].copy()
                    field = nc.variables["Band1"]
                    if field.shape != (6077, 13147) or field.data.itemsize != itemsize:
                        raise ValueError(f"Unexpected snow grid: {url}")
                    raw = field[ROWS, COLS].copy()
                    fill = field._FillValue
                    del field
            values = raw.astype("f4")
        else:
            with h5py.File(source, "r") as nc:
                lat, lon = nc["lat"][ROWS], nc["lon"][COLS]
                field = nc[FIELDS[variable]]
                if field.shape != (1, 6077, 13147) or field.dtype.itemsize != itemsize:
                    raise ValueError(f"Unexpected EUR11 grid: {url}")
                raw = field[0, ROWS, COLS]
                fill = field.attrs["_FillValue"]
                values = raw.astype("f4")
                values *= field.attrs.get("scale_factor", 1)
                values += field.attrs.get("add_offset", 0)
        values[raw == fill] = np.nan
        return lat, lon, values


def cache_grid(key):
    year, variable = key
    path = CACHE / f"{variable}_{year}.npz"
    if not path.exists():
        lat, lon, values = read_window(variable, year)
        with path.with_suffix(".part").open("wb") as out:
            np.savez_compressed(out, lat=lat, lon=lon, values=values)
        path.with_suffix(".part").replace(path)
    return path


def projection_path(period, variable):
    if period not in PERIODS[1:] or variable not in CHANNELS:
        raise ValueError(f"Unknown projection: {period}, {variable}")
    folder = DATA.parent / "Future" / "HIRHAM5" / "rcp85" / period
    return folder / f"CHELSA_HIRHAM5_rcp85_{variable}_{period}_V.1.0.nc"


def download_raster(url, path):
    from netCDF4 import Dataset

    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".nc.part")
    print(f"Downloading {path.name}", flush=True)
    try:
        with urlopen(url, timeout=120) as response, partial.open("wb") as out:
            if response.status != 200:
                raise ValueError(f"Expected a complete raster from {url}")
            shutil.copyfileobj(response, out, length=1024 * 1024)
            size = response.headers.get("Content-Length")
            if size is not None and out.tell() != int(size):
                raise ValueError(f"Incomplete raster from {url}")
        with Dataset(partial) as dataset:
            if not any(v.dimensions[-2:] == ("lat", "lon") for v in dataset.variables.values()):
                raise ValueError(f"No latitude-longitude raster in {url}")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def download(years, *, elevation=False, projections=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    keys = [(year, v) for year in years for v in CHANNELS]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, path in enumerate(pool.map(cache_grid, keys), 1):
            if i % len(CHANNELS) == 0:
                print(f"{i}/{len(keys)} grids cached through {path.stem}", flush=True)
    if elevation:
        download_raster(f"{SOURCE}/GLOBAL/input/{DEM.name}", DEM)
    if projections:
        for period in PERIODS[1:]:
            for variable in CHANNELS:
                path = projection_path(period, variable)
                download_raster(f"{SOURCE}/EUR11/rcp85/HIRHAM5/{period}/bio/{path.name}", path)
