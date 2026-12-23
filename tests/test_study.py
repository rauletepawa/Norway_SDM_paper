import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from netCDF4 import Dataset
from norway_sdm.chelsa import FIELDS, download_raster, projection_path
from norway_sdm.climate import annual_inputs, netcdf_patches
from norway_sdm.community_table import summarize
from norway_sdm.figure5 import temporal_sorensen, theil_sen
from norway_sdm.figure5_plots import CLIMATE, climate_ranges, standardized_slopes
from norway_sdm.figure6 import changes, community
from norway_sdm.interpretation import relative_ig
from norway_sdm.model import FULL, TEMPORAL, ResNet18
from norway_sdm.prepare import group_records
from norway_sdm.reproduce import matched_sites, read_tables
from norway_sdm.study import CHANNELS, INPUTS, PERIODS, REFERENCE, species_index, ten_channels
from norway_sdm.training import species_thresholds
from norway_sdm.variables import VARIABLES
from shapely.geometry import box


class StudyTests(unittest.TestCase):
    def test_reproduction_uses_matched_sites_and_sample_standard_deviation(self):
        tables = read_tables()
        summary = summarize(tables)
        for period, table in tables.items():
            self.assertAlmostEqual(
                summary.loc[(period, "richness"), "std"], np.std(table.richness, ddof=1)
            )
        coords = tables["2018"][["longitude", "latitude"]].iloc[::-1]
        with self.assertRaisesRegex(ValueError, "Site IDs"):
            matched_sites(REFERENCE / "community" / "2018_community_metrics.csv", coords)

    def test_invalid_or_incomplete_projection_never_becomes_a_cached_raster(self):
        with self.assertRaises(ValueError):
            projection_path("2021-2040", "prsd")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / projection_path("2021-2040", "bio12d").name
            response = io.BytesIO(b"incomplete")
            response.status = 200
            response.headers = {"Content-Length": "100"}
            with patch("norway_sdm.chelsa.urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    download_raster("https://example.org/precipitation.nc", path)
            self.assertEqual(list(path.parent.iterdir()), [])

    def test_nine_annual_rasters_feed_both_trends_and_ten_channel_resnet(self):
        predictors = ("gdd5", "bio12d", "swe", "bio01d", "bio04d", "cdd", "fd", "bio15d", "scd")
        self.assertCountEqual(FIELDS, predictors)
        self.assertCountEqual(CLIMATE, predictors)
        self.assertEqual(INPUTS, predictors + ("alt",))
        with tempfile.TemporaryDirectory() as tmp, patch("norway_sdm.climate.CACHE", Path(tmp)):
            axis = np.arange(32) / 120
            sites = pd.DataFrame({"latitude": [axis[16]], "longitude": [axis[16]]})
            for i, name in enumerate(predictors):
                np.savez(
                    Path(tmp) / f"{name}_2018.npz", lat=axis, lon=axis, values=np.full((32, 32), i)
                )
            centers, patches = annual_inputs(2018, sites, np.full((1, 32, 32), 9))
        np.testing.assert_array_equal(centers, [np.arange(9)])
        np.testing.assert_array_equal(patches[0, 16, 16], np.arange(10))
        model = ResNet18(2).eval()
        for protocol in (TEMPORAL, FULL):
            self.assertEqual(model(protocol.normalize(patches)).shape, (1, 2))
            with self.assertRaises(ValueError):
                protocol.normalize(np.zeros((1, 32, 32, 11)))

    def test_ig_tables_use_all_predictors_once_per_taxon(self):
        for period in PERIODS:
            table = pd.read_csv(REFERENCE / f"ig_{period}.csv")
            for taxon, group in table.groupby("taxon"):
                with self.subTest(period=period, taxon=taxon):
                    self.assertCountEqual(group.variable, VARIABLES)
                    np.testing.assert_allclose(
                        relative_ig(group.mean_absolute_ig), group.relative_ig
                    )
                    self.assertAlmostEqual(group.relative_ig.sum(), 1)
        with self.assertRaises(ValueError):
            relative_ig([0, 0])

    def test_robust_decadal_slopes_and_endpoint_turnover(self):
        climate = np.arange(28)[:, None, None] * np.array([0.1, -0.5])
        climate[13] = 1000
        np.testing.assert_allclose(theil_sen(climate), [[1, -5]])
        first = np.array([[True, False, True], [False, True, False]])
        last = np.array([[True, False, False], [True, False, True]])
        np.testing.assert_allclose(temporal_sorensen(first, last), [1 / 3, 1])
        with self.assertRaises(ValueError):
            temporal_sorensen(first & False, last & False)

    def test_projected_changes_pair_sites_and_distinguish_replacement_from_net_gain(self):
        grid = pd.DataFrame({"longitude": [5, 6, 7], "latitude": [60, 61, 62]}, index=[9, 2, 5])
        red = np.array([True, False, False, True])
        first = np.array([[0.9, 0.6, 0.4, 0.1], [0.2, 0.6, 0.6, 0.1], [0.5, 0.5, 0.5, 0.1]])
        last = np.array([[0.1, 0.6, 0.6, 0.1], [0.2, 0.6, 0.6, 0.5], [0.4, 0.5, 0.5, 0.1]])
        before = community(grid, first, 0.5, red)
        after = community(grid, last, 0.5, red)
        result = changes(before, after)
        np.testing.assert_array_equal(result.richness_change, [0, 1, -1])
        np.testing.assert_array_equal(result.redlisted_change, [-1, 1, -1])
        np.testing.assert_allclose(result.sorensen, [0.5, 0.2, 0.2])
        expected = 1 + (0.6 * np.log(0.6) + 0.4 * np.log(0.4)) / np.log(2)
        self.assertAlmostEqual(result.loc[9, "evenness_change"], expected)
        with self.assertRaises(ValueError):
            changes(before, community(grid.iloc[::-1], last[::-1], 0.5, red))
        with self.assertRaises(ValueError):
            changes(before, community(grid.assign(latitude=[60, 61, 63]), last, 0.5, red))

    def test_common_scale_uses_pooled_climate_ranges_and_largest_absolute_trend(self):
        years = np.arange(28, dtype=float)
        annual = np.broadcast_to(years[:, None, None], (28, 3, len(CHANNELS))).copy()
        annual[:, 1, :] += 100
        annual[:, 2, 0] = 100 - 3 * years
        annual[:, :, 1] = 20 + 50 * annual[:, :, 1]
        raw = pd.DataFrame(theil_sen(annual), columns=CHANNELS)
        ranges = climate_ranges(annual)
        scaled, norm = standardized_slopes(raw, ranges.iloc[::-1])
        with self.assertRaises(ValueError):
            standardized_slopes(raw.assign(prsd=1000), ranges)
        with self.assertRaises(ValueError):
            standardized_slopes(raw, ranges.rename(index={"bio12d": "prsd"}))
        np.testing.assert_allclose(scaled.iloc[0], 10 / 127)
        self.assertAlmostEqual(scaled.iloc[2, 0], -30 / 127)
        np.testing.assert_allclose(norm([-30 / 127, 0, 10 / 127, 30 / 127]), [0, 0.5, 2 / 3, 1])
        ranges.loc["gdd5", "maximum"] = ranges.loc["gdd5", "minimum"]
        with self.assertRaises(ValueError):
            standardized_slopes(raw, ranges)

    def test_patch_center_and_model_channel_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dem.nc"
            with Dataset(path, "w") as data:
                for name in ("lat", "lon"):
                    data.createDimension(name, 48)
                    data.createVariable(name, "f8", (name,))[:] = np.arange(48) / 120
                data.createVariable("z", "f4", ("lat", "lon"))[:] = np.arange(48**2).reshape(48, 48)
            sites = pd.DataFrame({"latitude": [21 / 120], "longitude": [26 / 120]})
            (patch,) = netcdf_patches(path, sites)
            self.assertEqual(patch[16, 16], 21 * 48 + 26)
            self.assertEqual(patch[0, 0], 5 * 48 + 10)
        raw = np.broadcast_to(np.arange(11), (32, 32, 11))
        current = ten_channels(raw)
        np.testing.assert_array_equal(current[0, 0], [0, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        np.testing.assert_array_equal(ten_channels(current), current)
        with self.assertRaises(ValueError):
            ten_channels(current[..., :-1])

    def test_duplicate_records_do_not_inflate_richness_or_frequency(self):
        taxa = species_index()
        rows = [(i, 2000, name) for i in range(10) for name in taxa[:5]]
        rows += [(10, 2000, name) for name in taxa[:4]] * 2
        rows += [(0, 2000, taxa[5])] * 15
        records = pd.DataFrame(rows, columns=["grid_index", "year", "species"])
        result = group_records(records, box(100000, 6500000, 105000, 6511000))
        self.assertEqual(len(result), 10)
        np.testing.assert_array_equal(np.flatnonzero(result.species_vector.iloc[0]), np.arange(5))

    def test_threshold_selection_excludes_unobserved_taxa(self):
        labels = np.array([[0, 0], [1, 0], [1, 0]])
        scores = np.array([[0.2, 0.7], [0.8, 0.1], [0.6, 0.3]])
        np.testing.assert_allclose(species_thresholds(labels, scores), [0.6, np.nan])
