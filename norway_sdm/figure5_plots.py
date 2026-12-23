"""Figure 5 panels with a single normalized scale for all climate trends."""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter

from .study import CHANNELS, DPI, SHAPE

CLIMATE = {
    "bio01d": "Mean annual\ntemperature",
    "bio04d": "Temperature\nseasonality",
    "gdd5": "Growing degree\ndays (>5 °C)",
    "fd": "Frost days",
    "cdd": "Dry spells\n(>5 days)",
    "bio12d": "Mean daily\nprecipitation",
    "bio15d": "Precipitation\nseasonality (CV)",
    "scd": "Snow cover\nduration",
    "swe": "Snow water\nequivalent",
}
INK = "#142d3c"
MUTED = "#3f5967"


def export(fig, dest, name):
    for ext in ("png", "tiff", "pdf"):
        options = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
        fig.savefig(dest / f"{name}.{ext}", dpi=DPI, **options)
    plt.close(fig)


def climate_ranges(annual):
    """One observed range per variable, pooled across all site-years."""
    values = np.asarray(annual, dtype=float)
    if values.ndim != 3 or values.shape[2] != len(CHANNELS) or not np.isfinite(values).all():
        raise ValueError("Expected finite annual center values in year, site, channel order")
    return pd.DataFrame(
        {"minimum": values.min(axis=(0, 1)), "maximum": values.max(axis=(0, 1))},
        index=pd.Index(CHANNELS, name="variable"),
    )


def standardized_slopes(slopes, ranges):
    if sorted(slopes.columns) != sorted(CHANNELS) or sorted(ranges.index) != sorted(CHANNELS):
        raise ValueError("Expected trends and ranges for exactly the nine climate predictors")
    # Subtracting the minimum cancels in each pairwise difference.
    span = (ranges.maximum - ranges.minimum).reindex(slopes.columns)
    if not np.isfinite(span).all() or (span <= 0).any():
        raise ValueError("Climate normalization requires positive, finite site-year ranges")
    scaled = slopes.div(span, axis="columns")
    if not np.isfinite(scaled.to_numpy()).all():
        raise ValueError("Each slope must be finite and have a matching climate range")
    limit = np.abs(scaled.to_numpy()).max()
    if limit == 0:
        raise ValueError("No nonzero climate trends to define the common scale")
    return scaled, Normalize(vmin=-limit, vmax=limit)


def draw_map(dest, norway, points, values, variable, norm):
    temporal = variable == "sorensen"
    if temporal:
        title, legend, period = "Sørensen\ndissimilarity", "Dissimilarity", "1991 vs 2018"
        palette = "magma_r"
    else:
        title, legend, period = CLIMATE[variable], "Normalized units per decade", "1991–2018"
        palette = "RdBu_r"

    fig = plt.figure(figsize=(1476 / DPI, 1772 / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    norway.plot(ax=ax, color="#d4dde2", edgecolor="#758995", linewidth=0.23)
    dots = ax.scatter(
        points.x,
        points.y,
        c=values,
        s=3.1,
        cmap=palette,
        norm=norm,
        linewidths=0,
        rasterized=True,
    )
    if variable == "cdd":
        # Ties dominate this count variable. Keep the few nonzero sites visible.
        changed = values != 0
        norway.boundary.plot(ax=ax, color="#758995", linewidth=0.25, zorder=2)
        ax.scatter(
            points.x[changed],
            points.y[changed],
            c=values[changed],
            s=18,
            cmap=palette,
            norm=dots.norm,
            linewidths=0,
            zorder=3,
        )
        ax.text(
            0.71,
            0.35,
            f"Zero slope at {1 - changed.mean():.1%}\nof sites",
            transform=ax.transAxes,
            ha="center",
            color=MUTED,
            fontsize=13,
        )
    ax.set(xlim=(-150000, 1150000), ylim=(6420000, 7980000), aspect="equal")
    ax.set_axis_off()

    ax.text(
        0.035,
        0.97,
        title,
        transform=ax.transAxes,
        va="top",
        color=INK,
        fontsize=18,
        weight="bold",
        linespacing=1.05,
    )
    ax.text(
        0.035,
        0.905 - title.count("\n") * 0.05,
        period,
        transform=ax.transAxes,
        va="top",
        fontsize=14,
        color=MUTED,
    )
    if not temporal:
        ax.text(
            0.71,
            0.252,
            "Theil–Sen slope",
            transform=ax.transAxes,
            ha="center",
            weight="bold",
            color=INK,
            fontsize=15,
        )
    ax.text(
        0.71,
        0.205,
        legend,
        transform=ax.transAxes,
        ha="center",
        color=MUTED,
        fontsize=14 if temporal else 12,
    )
    ticks = [norm.vmin, (norm.vmin + norm.vmax) / 2, norm.vmax]
    bar = fig.colorbar(
        dots,
        cax=ax.inset_axes([0.505, 0.147, 0.41, 0.032]),
        orientation="horizontal",
        ticks=ticks,
    )
    labels = ["0", "0.5", "1"] if temporal else [f"−{norm.vmax:.4f}", "0", f"+{norm.vmax:.4f}"]
    bar.set_ticklabels(labels)
    bar.ax.tick_params(labelsize=13, length=0, pad=4, colors=INK)
    bar.outline.set_visible(False)
    name = "Sorensen_1991_vs_2018" if temporal else f"Theil_Sen_{variable}_1991-2018"
    export(fig, dest, name)


def trajectories(dest, years, occupancy, threatened):
    group = occupancy.loc[occupancy.threatened == threatened, years.astype(str)]
    if threatened:
        title, name, color, alpha = "Threatened species", "threatened", "#c32736", 0.30
    else:
        title, name, color, alpha = "Other species", "other", "#1761a2", 0.065
    fig, ax = plt.subplots(figsize=(1961 / DPI, 1260 / DPI), dpi=DPI)
    fig.subplots_adjust(left=0.15, right=0.95, bottom=0.18, top=0.81)
    fig.text(0.15, 0.91, title, fontsize=16, color=color, weight="bold")
    fig.text(0.95, 0.91, f"n = {len(group):,}", ha="right", fontsize=13, color=MUTED)
    subtitle = (
        "Norwegian Red List 2021: CR, EN or VU"
        if threatened
        else "Not classified as CR, EN or VU on the 2021 Norwegian Red List"
    )
    fig.text(0.15, 0.85, subtitle, fontsize=11, color=MUTED)
    ax.set(xlim=(years[0], years[-1]), ylim=(0, 1))
    ax.set_xticks([1991, 1995, 2000, 2005, 2010, 2015, 2018])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Year", fontsize=12, color=INK, labelpad=7)
    ax.set_ylabel("Predicted occupancy", fontsize=12, color=INK, labelpad=8)
    ax.tick_params(labelsize=11, colors=INK, length=3, pad=5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(MUTED)
    ax.grid(axis="y", color="#dce4e8", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.plot(years, group.to_numpy().T, lw=0.65, alpha=alpha, color=color)
    export(fig, dest, f"Occupancy_{name}_1991-2018")


def plot_trends(dest, norway, points, sites):
    ranges = pd.read_csv(dest / "Climate_ranges_1991-2018.csv", index_col="variable")
    slopes, norm = standardized_slopes(sites[list(CLIMATE)], ranges)
    sites[["site_id", "longitude", "latitude"]].join(slopes).to_csv(
        dest / "Standardized_Theil_Sen_1991-2018.csv", index=False
    )
    for variable in CLIMATE:
        draw_map(dest, norway, points, slopes[variable].to_numpy(), variable, norm)


def plot_figures(dest, years, *, shape=SHAPE):
    sites = pd.read_csv(dest / "Site_trends_and_Sorensen.csv")
    occupancy = pd.read_csv(dest / "Predicted_occupancy.csv")
    norway = gpd.read_file(shape).to_crs(25833)
    norway.geometry = norway.geometry.simplify(150)
    points = gpd.points_from_xy(sites.longitude, sites.latitude, crs=4326).to_crs(norway.crs)
    with plt.rc_context({"pdf.fonttype": 42}):
        plot_trends(dest, norway, points, sites)
        draw_map(dest, norway, points, sites.sorensen.to_numpy(), "sorensen", Normalize(0, 1))
        for group in (False, True):
            trajectories(dest, years, occupancy, group)
