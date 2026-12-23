"""Plot the archived environmental inputs for one Bergen cell across periods."""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .graphics import plot_example_location
from .model import TEMPORAL
from .resnet_figure import (
    INK,
    INPUTS,
    MUTED,
    STAGES,
    export_tiles,
    extract_maps,
    select_channels,
)
from .study import (
    DPI,
    KEY_TAXA,
    OUTPUT,
    assemblages,
    site_grid,
    species_index,
    ten_channels,
)

DEST = OUTPUT / "Bergen"
GRID_ID = 127103
PERIODS = ("2018", "2019", "2021-2040", "2061-2080")


def bergen_inputs():
    gbif = assemblages("2018")
    (record,) = gbif.loc[(gbif.grid_index == GRID_ID) & (gbif.year == 2018)].itertuples()
    patches = {}
    for period in PERIODS:
        grid = site_grid(period)
        if period == "2018":
            points = gpd.points_from_xy(grid.longitude, grid.latitude, crs=4326).to_crs(32633)
            center = gpd.points_from_xy([record.longitude], [record.latitude], crs=4326).to_crs(
                32633
            )[0]
            site = grid.loc[points.distance(center) < 1].copy()
            if len(site) != 1:
                raise ValueError(f"Expected one sampled cell containing GBIF grid {GRID_ID}")
            np.testing.assert_array_equal(
                site.iloc[0].climatic_map, ten_channels(record.climatic_map)
            )
        row = grid.loc[site.index[0]]
        reference = site.iloc[0]
        if (row.latitude, row.longitude) != (reference.latitude, reference.longitude):
            raise ValueError(f"Different Bergen cell in {period}")
        patch = row.climatic_map
        if patch.shape != (32, 32, len(INPUTS)) or not np.isfinite(patch).all():
            raise ValueError(f"Invalid climate patch for {period}")
        np.testing.assert_array_equal(patch[:, :, -1], reference.climatic_map[:, :, -1])
        patches[period] = patch.transpose(2, 0, 1)
    return site, patches


def plot_inputs(site, period, patch):
    fig, axes = plt.subplots(2, 5, figsize=(1961 / DPI, 1230 / DPI), dpi=DPI)
    fig.subplots_adjust(left=0.026, right=0.974, bottom=0.19, top=0.795, wspace=0.26, hspace=0.68)
    title = period.replace("-", "–") + ("  ·  RCP8.5" if "-" in period else "")
    fig.text(0.026, 0.933, f"Bergen, Norway  ·  {title}", weight="bold", fontsize=12)
    fig.text(
        0.974, 0.933, f"{site.latitude:.4f}° N, {site.longitude:.4f}° E", ha="right", fontsize=8
    )
    for ax, name, values in zip(axes.flat, INPUTS, patch, strict=True):
        img = ax.imshow(values, cmap="viridis", interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(name, fontsize=9, weight="bold", pad=4)
        bar = fig.colorbar(
            img,
            cax=ax.inset_axes([0, -0.10, 1, 0.045]),
            orientation="horizontal",
            ticks=[values.min(), values.max()],
            format="%.4g",
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=8, length=0, pad=2)
        left, right = bar.ax.get_xticklabels()
        left.set_ha("left")
        right.set_ha("right")
    fig.text(0.026, 0.036, "Each 32 × 32 raster uses its own colour scale.", fontsize=8)
    fig.text(0.974, 0.036, f"Grid {GRID_ID}", fontsize=8, ha="right")
    for ext in ("png", "pdf", "tiff"):
        fig.savefig(DEST / f"10_channel_Bergen_{period}.{ext}", dpi=DPI)
    plt.close(fig)


def plot_resnet(site, raw, maps, peak, predictions):
    width, height = 1961, 1490
    maps_top, maps_height = 305, 1024
    maps_center = maps_top + maps_height / 2
    stages = (931, 1121, 1311, 1501)
    fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI)

    def label(x, y, text, size=8, align="center", color=INK, **kwargs):
        fig.text(
            x / width,
            1 - y / height,
            text,
            ha=align,
            va="center",
            fontsize=size,
            color=color,
            **kwargs,
        )

    def axes(x, y, w, h):
        return fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])

    def rule(x1, y1, x2, y2, color):
        fig.add_artist(
            Line2D(
                [x1 / width, x2 / width],
                [1 - y1 / height, 1 - y2 / height],
                transform=fig.transFigure,
                lw=0.65,
                color=color,
            )
        )

    def tile(x, y, size, values, limits=None):
        ax = axes(x - size / 2, y - size / 2, size, size)
        ax.imshow(values, cmap="viridis", interpolation="nearest", clim=limits)
        ax.set_axis_off()

    label(28, 49, "ResNet-18", 12, "left", weight="bold")
    label(308, 49, "Bergen, Norway  ·  2018", 10, "left")
    label(
        1933,
        49,
        f"Grid {GRID_ID}   ·   {site.latitude:.4f}° N, {site.longitude:.4f}° E",
        8,
        "right",
        MUTED,
    )
    rule(28, 94, 1933, 94, "#a4b8bf")
    center = (stages[0] + stages[-1]) / 2
    label(center, 139, "Residual stages", 8.5, weight="bold")
    rule(stages[0] - 85, 139, center - 157, 139, "#a4b8bf")
    rule(center + 157, 139, stages[-1] + 85, 139, "#a4b8bf")

    def header(x, title, subtitle):
        label(x, 196, title, 8.5, weight="bold")
        label(x, 249, subtitle, 7.5, color=MUTED)

    header(181, "Input", " × ".join(map(str, raw.shape)))
    for i, (name, values) in enumerate(zip(INPUTS, raw, strict=True)):
        x, y = 100 + (i % 2) * 163, maps_top + 79 + (i // 2) * 206
        tile(x, y, 143, values)
        label(x, y + 99, name, 7.5)

    # Rank the stem away from the padded border; pooling preserves channel identity.
    stem = select_channels(maps["relu"][:, 2:-2, 2:-2], 4)
    columns = [
        ("relu", "Conv. stem", 469, 214, stem),
        ("maxpool", "Max pooling", 711, 185, stem),
        ("layer1", "Stage 1", stages[0], 185, select_channels(maps["layer1"], 4)),
        ("layer2", "Stage 2", stages[1], 139, select_channels(maps["layer2"], 6)),
        ("layer3", "Stage 3", stages[2], 102, select_channels(maps["layer3"], 8)),
    ]
    for key, title, x, size, channels in columns:
        tensor = maps[key]
        header(x, title, " × ".join(map(str, tensor.shape)))
        step = size + 25
        for i, channel in enumerate(channels):
            tile(
                x,
                maps_center + (i - (len(channels) - 1) / 2) * step,
                size,
                tensor[channel],
                (0, peak),
            )

    # At 1 x 1 there is one scalar per channel; preserve channel order for the classifier.
    final = maps["layer4"]
    header(stages[-1], "Stage 4", " × ".join(map(str, final.shape)))
    strip = axes(stages[-1] - 31, maps_top, 62, maps_height)
    strip.imshow(
        final[:, 0, :], aspect="auto", cmap="viridis", interpolation="nearest", clim=(0, peak)
    )
    strip.set_axis_off()

    header(1756, "Predictions", f"{len(predictions):,} species")
    label(1756, maps_top + 23, "Selected species", 8, weight="bold")
    examples = predictions.loc[list(KEY_TAXA)].sort_values(ascending=False)
    for i, (species, score) in enumerate(examples.items()):
        y = maps_top + 105 + i * 105
        label(1584, y, species, 7.5, "left", style="italic")
        bar = axes(1584, y + 27, 249, 31)
        bar.barh(0, 1, color="#e5eef1", height=1)
        bar.barh(0, score, color="#7cc2d4", height=1, edgecolor="#316477", linewidth=0.5)
        bar.set(xlim=(0, 1), ylim=(-0.5, 0.5))
        bar.set_axis_off()
        label(1933, y + 43, f"{score:.3f}", 7.5, "right")

    rule(28, 1362, 1933, 1362, "#a4b8bf")
    label(28, 1426, "Dimensions: channels × height × width", 7.5, "left", MUTED)
    label(980, 1403, "Feature map activation", 8, weight="bold")
    label(733, 1450, "0", 7.5, "right")
    scale = axes(755, 1435, 450, 30)
    scale.imshow(np.linspace(0, peak, 256)[None, :], cmap="viridis", aspect="auto")
    scale.set_axis_off()
    label(1227, 1450, f"{peak:.2f}", 7.5, "left")
    label(1933, 1403, "Global average pooling", 7.5, "right", MUTED)
    label(1933, 1450, "Fully connected + sigmoid", 7.5, "right", MUTED)
    for ext in ("png", "tiff", "pdf"):
        options = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
        fig.savefig(DEST / f"ResNet18_Bergen_2018.{ext}", dpi=DPI, **options)
    plt.close(fig)


def render(site, patches, maps, scores, *, tiles=False):
    DEST.mkdir(parents=True, exist_ok=True)
    plot_example_location(site, DEST, grid_label=f"Grid {GRID_ID}")
    for period, patch in patches.items():
        plot_inputs(site, period, patch)

    predictions = pd.Series(scores, index=species_index())
    peak = max(maps[name].max() for name in STAGES)
    if tiles:
        (DEST / "2018").mkdir(exist_ok=True)
        selected = {name: select_channels(tensor) for name, tensor in maps.items()}
        export_tiles(patches["2018"], maps, selected, peak, DEST / "2018")
    plot_resnet(site, patches["2018"], maps, peak, predictions)


def run():
    site, patches = bergen_inputs()
    model, _ = TEMPORAL.load()
    maps, scores = extract_maps(model, TEMPORAL.normalize(np.stack(site.climatic_map)))
    render(site.iloc[0], patches, maps, scores, tiles=True)
