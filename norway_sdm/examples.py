"""Small, pickle-free inputs for the three illustrated locations."""

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from . import bergen_figures as bergen
from .graphics import plot_example_location
from .model import TEMPORAL
from .resnet_figure import INPUTS, STAGES, example_site, extract_maps
from .study import DPI, OUTPUT, PERIODS, REFERENCE, site_grid


def extract(path):
    site, patches = bergen.bergen_inputs()
    model, _ = TEMPORAL.load()
    maps, scores = extract_maps(model, TEMPORAL.normalize(np.stack(site.climatic_map)))
    sandnes = example_site().iloc[0]
    arrays = {
        "bergen": site.iloc[0][["longitude", "latitude"]].to_numpy(dtype=float),
        "sandnes": sandnes[["longitude", "latitude"]].to_numpy(dtype=float),
        "sandnes_2011": sandnes.climatic_map,
        "scores": scores,
        **{stage: maps[stage] for stage in STAGES},
        **{f"bergen_{period}": patch for period, patch in patches.items()},
    }
    for period in PERIODS[1:]:
        arrays[f"lindesnes_{period}"] = site_grid(period).loc[44, "climatic_map"]
    np.savez_compressed(path, **arrays)


def plot_channels(patch, destination, *, projection):
    if patch.shape != (32, 32, len(INPUTS)) or not np.isfinite(patch).all():
        raise ValueError(f"Invalid example raster for {destination}")
    fig, axes = plt.subplots(4, 3, figsize=(12, 12 if projection else 10))
    title = fig.suptitle("10-Channel Image Visualization", fontsize=16)
    for ax, name, values in zip(axes.flat, INPUTS, patch.transpose(2, 0, 1)):
        image = ax.imshow(values, cmap="viridis")
        ax.set_title(name, fontsize=17)
        ax.set_axis_off()
        fig.colorbar(image, ax=ax)
    for ax in axes.flat[len(INPUTS) :]:
        ax.set_axis_off()
    if projection:
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    else:
        fig.tight_layout()
        fig.subplots_adjust(top=0.92)
    title.set_fontsize(21)
    fig.savefig(destination, dpi=DPI, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def redraw():
    destination = OUTPUT / "Other locations"
    destination.mkdir(exist_ok=True)
    with np.load(REFERENCE / "examples.npz", allow_pickle=False) as data:
        lon, lat = data["bergen"]
        location = SimpleNamespace(longitude=lon, latitude=lat)
        patches = {period: data[f"bergen_{period}"] for period in bergen.PERIODS}
        bergen.render(location, patches, {name: data[name] for name in STAGES}, data["scores"])
        lon, lat = data["sandnes"]
        sandnes = SimpleNamespace(longitude=lon, latitude=lat, grid_index=126931, year=2011)
        plot_example_location(sandnes, destination)
        with plt.rc_context({"font.sans-serif": ["DejaVu Sans"]}):
            name = "10_channel_image_visualization"
            plot_channels(data["sandnes_2011"], destination / f"{name}.png", projection=False)
            for period in PERIODS[1:]:
                plot_channels(
                    data[f"lindesnes_{period}"],
                    destination / f"{name}_norway_{period}.png",
                    projection=True,
                )
