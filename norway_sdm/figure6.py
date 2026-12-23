"""Projected changes in plant diversity and composition at matched Norwegian sites."""

from itertools import pairwise

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import AsinhNorm, Normalize

from .community_maps import local_evenness
from .figure5 import temporal_sorensen
from .figure5_plots import INK, MUTED, export
from .graphics import save_double_column
from .model import FULL, predict
from .study import DPI, OUTPUT, PERIODS, SHAPE, site_grid, threatened_species

DEST = OUTPUT / "Figure 6"
COORDINATES = ["longitude", "latitude"]
INTERVALS = ("2018-2040", "2040-2080")


def community(grid, scores, threshold, red):
    present = scores >= threshold
    sites = pd.DataFrame(grid[COORDINATES]).copy()
    sites.index.name = "site_id"
    sites["richness"] = present.sum(axis=1)
    sites["redlisted"] = present[:, red].sum(axis=1)
    _, sites["evenness"] = local_evenness(scores, present)
    return sites, present


def changes(earlier, later):
    before, first = earlier
    after, last = later
    if not before.index.is_unique or not before[COORDINATES].equals(after[COORDINATES]):
        raise ValueError("Expected identical site IDs and coordinates in the same order")
    if first.shape != last.shape or len(first) != len(before):
        raise ValueError("Expected matching site-by-species matrices")
    result = before[COORDINATES].copy()
    for field in ("richness", "redlisted", "evenness"):
        result[f"{field}_before"] = before[field]
        result[f"{field}_after"] = after[field]
        result[f"{field}_change"] = after[field] - before[field]
    result["shared_species"] = (first & last).sum(axis=1)
    result["sorensen"] = temporal_sorensen(first, last)
    return result


def analyse():
    model, threshold = FULL.load()
    red = threatened_species()
    print(f"{FULL.checkpoint}: threshold {threshold:.8f}, {red.sum()} threatened taxa")
    communities = []
    for period in PERIODS:
        grid = site_grid(period)
        images = FULL.normalize(np.stack(grid.climatic_map))
        # Use the same batch layout as the historical series, including its 2018 endpoint.
        scores = predict(model, images, batch_size=128, contiguous=False)
        communities.append(community(grid, scores, threshold, red))
        print(f"{period}: {len(grid):,} sites, {communities[-1][1].sum():,} predicted presences")
        del grid, images, scores
    for interval, pair in zip(INTERVALS, pairwise(communities), strict=True):
        changes(*pair).to_csv(DEST / f"Changes_{interval}.csv")


def draw_map(ax, norway, points, values, palette, norm, mean, letter, scale=1):
    norway.plot(ax=ax, color="#d4dde2", edgecolor="#758995", linewidth=0.14 * scale)
    dots = ax.scatter(
        points.x,
        points.y,
        c=values,
        s=0.39 * scale**2,
        linewidths=0,
        cmap=palette,
        norm=norm,
        rasterized=True,
    )
    ax.set(xlim=(-150000, 1150000), ylim=(6420000, 7980000), aspect="equal")
    ax.set_axis_off()
    ax.text(
        0.02,
        0.97,
        letter,
        transform=ax.transAxes,
        va="top",
        weight="bold",
        fontsize=8 * scale,
        color=INK,
    )
    ax.text(
        0.77,
        0.17,
        f"Mean\n{mean}",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7 * scale,
        color=INK,
        linespacing=1.3,
    )
    return dots


def colorbar(fig, dots, position, ticks, scale=1):
    bar = fig.colorbar(dots, cax=fig.add_axes(position), orientation="horizontal")
    bar.set_ticks(ticks, labels=[f"{v:g}".replace("-", "−") for v in ticks])
    bar.ax.minorticks_off()
    bar.ax.tick_params(labelsize=6.5 * scale, length=2 * scale, pad=2 * scale, colors=INK)
    bar.outline.set_visible(False)


def plot_maps(tables, *, journal_labels=True):
    norway = gpd.read_file(SHAPE).to_crs(25833)
    norway.geometry = norway.geometry.simplify(250)
    sites = tables[0]
    if not sites[COORDINATES].equals(tables[1][COORDINATES]) or not sites.index.is_unique:
        raise ValueError("Change tables must contain the same unique sites in order")
    points = gpd.points_from_xy(sites.longitude, sites.latitude, crs=4326).to_crs(norway.crs)
    individual = DEST / "Individual maps"
    individual.mkdir(exist_ok=True)
    panels = (
        ("richness_change", "Species richness", "Net change in species", 35, 800, 100, "+.1f"),
        ("redlisted_change", "Red List richness", "Net change in CR, EN, VU", 3, 50, 10, "+.2f"),
        (
            "evenness_change",
            "Shannon evenness",
            "Change in Pielou’s J′ × 1,000",
            0.15,
            2,
            0.5,
            "+.2f",
        ),
        ("sorensen", "Sørensen dissimilarity", "Same-site composition", None, 1, 0.5, ".3f"),
    )
    fig = plt.figure(figsize=(1961 / DPI, 1512 / DPI), dpi=DPI)
    fig.text(
        0.5,
        0.961,
        "Projected changes in plant diversity and species composition",
        ha="center",
        color=INK,
        fontsize=11,
        weight="bold",
    )
    fig.text(
        0.5,
        0.921,
        f"Norway  ·  {len(sites):,} sites  ·  HIRHAM5 RCP8.5  ·  "
        "2040 = 2021–2040  ·  2080 = 2061–2080",
        ha="center",
        color=MUTED,
        fontsize=7.5,
    )
    for row, period in enumerate(INTERVALS):
        fig.text(
            0.023,
            0.665 - row * 0.36,
            period.replace("-", "–"),
            ha="center",
            va="center",
            rotation=90,
            color=INK,
            weight="bold",
            fontsize=9,
        )
    for col, (field, title, unit, width, limit, middle, fmt) in enumerate(panels):
        x = 0.17 + col * 0.234
        fig.text(x, 0.873, title, ha="center", color=INK, weight="bold", fontsize=8)
        fig.text(x, 0.846, unit, ha="center", color=MUTED, fontsize=6.5)
        if width is None:
            norm, palette = Normalize(0, 1), "magma_r"
            ticks = [0, 0.25, 0.5, 0.75, 1]
        else:
            # Keep small changes visible without truncating the extremes.
            norm, palette = AsinhNorm(width, vmin=-limit, vmax=limit), "RdBu_r"
            ticks = [-limit, -middle, 0, middle, limit]
        for row, table in enumerate(tables):
            values = table[field].to_numpy()
            if field == "evenness_change":
                values = values * 1000
            if (
                not np.isfinite(values).all()
                or values.min() < norm.vmin
                or values.max() > norm.vmax
            ):
                raise ValueError(f"Invalid or out-of-scale {field} in {INTERVALS[row]}")
            ax = fig.add_axes([x - 0.112, 0.49 - row * 0.36, 0.224, 0.346])
            letter = "ABCDEFGH"[row * 4 + col]
            panel = (norway, points, values, palette, norm, format(values.mean(), fmt))
            label = f"({letter.lower()})" if journal_labels else letter
            dots = draw_map(ax, *panel, letter=label)

            single = plt.figure(figsize=(1476 / DPI, 2160 / DPI), dpi=DPI)
            periods = " to ".join(PERIODS[row : row + 2]).replace("-", "–")
            single.text(0.5, 0.948, title, ha="center", color=INK, weight="bold", fontsize=20)
            single.text(
                0.5,
                0.907,
                f"Norway  ·  {periods}  ·  RCP8.5",
                ha="center",
                color=MUTED,
                fontsize=13,
            )
            layer = draw_map(
                single.add_axes([0.042, 0.141, 0.916, 0.744]), *panel, letter=letter, scale=2.6
            )
            single.text(0.5, 0.109, unit, ha="center", color=INK, fontsize=14)
            colorbar(single, layer, [0.105, 0.071, 0.79, 0.023], ticks, scale=2)
            note = (
                "0 = identical sets  ·  1 = no shared species"
                if field == "sorensen"
                else "Blue = decrease  ·  Red = increase  ·  Nonlinear scale"
            )
            single.text(0.5, 0.012, note, ha="center", color=MUTED, fontsize=10)
            export(single, individual, f"{letter}_{field}_{INTERVALS[row]}")
        colorbar(fig, dots, [x - 0.095, 0.098, 0.19, 0.016], ticks)
    fig.text(
        0.5,
        0.012,
        "Change: blue = decrease, red = increase (nonlinear scales)     ·     "
        "Sørensen: 0 = identical, 1 = no shared species",
        ha="center",
        fontsize=6.5,
        color=MUTED,
    )
    save_double_column(fig, DEST / "Figure_6_projected_changes")


def run(plot_only=False, *, journal_labels=True):
    DEST.mkdir(parents=True, exist_ok=True)
    if not plot_only:
        analyse()
    tables = [pd.read_csv(DEST / f"Changes_{p}.csv", index_col="site_id") for p in INTERVALS]
    plot_maps(tables, journal_labels=journal_labels)
