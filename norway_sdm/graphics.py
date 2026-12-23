"""Publication layouts and archived co-occurrence panels."""

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .study import DPI, OUTPUT, ROOT, SHAPE, assemblages, species_index


def plot_observations():
    frame = assemblages()
    sites = frame[["longitude", "latitude", "year"]].copy()
    taxa = ["Erica cinerea", "Luzula sylvatica", "Salix herbacea", "Salix reticulata"]
    for name in taxa:
        index = species_index().get_loc(name)
        sites[name] = [bool(vector[index]) for vector in frame.species_vector]
    del frame
    norway = gpd.read_file(SHAPE).to_crs(4326)
    panels = {"Assemblages, 1991-2018": sites, "Assemblages, 2018": sites.loc[sites.year == 2018]}
    panels.update({name: sites.loc[sites[name]] for name in taxa})
    for name, selected in panels.items():
        fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
        norway.plot(ax=ax, color="lightgray", edgecolor="black", linewidth=0.4)
        ax.scatter(selected.longitude, selected.latitude, s=3, color="red", alpha=0.5)
        ax.set(
            title=f"GBIF records in Norway · {name}",
            xlabel="Longitude (°E)",
            ylabel="Latitude (°N)",
        )
        fig.savefig(OUTPUT / f"GBIF_{name.replace(' ', '_')}.png", dpi=DPI)
        plt.close(fig)


def plot_example_location(site, destination=OUTPUT, *, grid_label=None):
    point = gpd.GeoSeries(gpd.points_from_xy([site.longitude], [site.latitude]), crs=4326)
    municipality = gpd.read_file(SHAPE.replace("_0.shp", "_2.shp")).to_crs(4326)
    (region,) = municipality.loc[municipality.contains(point.iloc[0]), ["NAME_2", "NAME_1"]].values
    norway = gpd.read_file(SHAPE).to_crs(25833)
    xy = point.to_crs(norway.crs).iloc[0]
    with plt.rc_context({"pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(945 / DPI, 1134 / DPI), dpi=DPI)
        fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
        norway.plot(ax=ax, color="lightgray", edgecolor="black", linewidth=0.16)
        ax.margins(0.035)
        ax.set_axis_off()
        ax.text(0.05, 0.92, "Norway", transform=ax.transAxes, fontsize=12, weight="bold")
        ax.scatter(xy.x, xy.y, s=85, color="red", edgecolor="white", linewidth=1, zorder=3)
        location, connector = region[0], "arc3"
        if grid_label is None:
            location, connector = ", ".join(region), "angle,angleA=180,angleB=12"
            grid_label = f"Grid {site.grid_index} · {site.year}"
        ax.annotate(
            location,
            (xy.x, xy.y),
            xytext=(0.55, 0.20),
            textcoords="axes fraction",
            fontsize=9,
            weight="bold",
            va="center",
            arrowprops=dict(
                arrowstyle="-", connectionstyle=connector, color="black", lw=0.7, shrinkB=5
            ),
        )
        ax.text(
            0.55,
            0.16,
            f"{site.latitude:.4f}° N, {site.longitude:.4f}° E\n{grid_label}",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
            linespacing=1.4,
        )
        for ext in ("png", "tiff", "pdf"):
            fig.savefig(destination / f"10_channel_site_Norway.{ext}", dpi=DPI)
        plt.close(fig)


def save_double_column(fig, name):
    fig.savefig(OUTPUT / f"{name}.pdf")
    fig.savefig(OUTPUT / f"{name}.tiff", dpi=DPI, pil_kwargs={"compression": "tiff_lzw"})
    # Render at twice the journal width before setting the print density.
    fig.savefig(OUTPUT / f"{name}.png", dpi=2 * DPI, pil_kwargs={"dpi": (DPI, DPI)})
    plt.close(fig)


def plot_archived_cooccurrence(source=ROOT / "Images"):
    # Keep each archived map paired with its own counts, not a new inference run.
    panels = [
        (
            "A",
            "2021–2040",
            "Alpine-Treeline_2021-2040_Species_Co-occurrence_in_Norway.png",
            (205, 1025),
            (272, 409, 546, 682, 819, 956),
            (3882, 8227),
        ),
        (
            "B",
            "2061–2080",
            "Alpine_Treeline_2061-2080_Species_Co-occurrence_in_Norway.png",
            (206, 1024),
            (273, 410, 546, 682, 819, 955),
            (2849, 9598),
        ),
    ]
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 9, "axes.linewidth": 0.6}):
        fig, axes = plt.subplots(1, 2, figsize=(1961 / DPI, 1230 / DPI), dpi=DPI)
        fig.subplots_adjust(left=0.072, right=0.982, bottom=0.112, top=0.854, wspace=0.205)
        fig.suptitle(
            "Co-occurrence of alpine and forest species in Norway",
            fontsize=13,
            weight="bold",
            y=0.982,
        )
        for ax, (letter, period, filename, (left, right), ticks, counts) in zip(
            axes, panels, strict=True
        ):
            with Image.open(source / filename) as original:
                if original.size != (1200, 1200):
                    raise ValueError(f"Unexpected map dimensions in {filename}: {original.size}")
                # Remove only the old axes and legend in the empty upper-left corner.
                panel = original.crop((left + 2, 146, right - 1, 1067)).convert("RGB")
                panel.paste("white", (0, 0, 200, 58))
            ax.imshow(panel, interpolation="lanczos", aspect="auto")
            ax.set_xticks(np.array(ticks) - left - 2, range(5, 31, 5))
            ax.set_yticks(np.arange(261, 1024, 127) - 146, range(70, 57, -2))
            ax.set_xlabel("Longitude (°E)", fontsize=10, labelpad=3)
            ax.set_ylabel("Latitude (°N)", fontsize=10, labelpad=3)
            ax.tick_params(length=3, pad=2)
            ax.set_title(letter, loc="left", fontsize=11, weight="bold", pad=5)
            ax.set_title(period, fontsize=11, weight="bold", pad=5)
            handles = [
                matplotlib.lines.Line2D(
                    [],
                    [],
                    marker="o",
                    linestyle="none",
                    color=color,
                    markersize=7,
                    label=f"{group}: {count:,} sites",
                )
                for group, color, count in zip(("Alpine", "Forest"), ("#3f48cc", "#22b14c"), counts)
            ]
            ax.legend(
                handles=handles,
                loc="upper left",
                handlelength=1,
                handletextpad=0.4,
                borderaxespad=0.35,
                labelspacing=0.4,
                frameon=False,
            )
        save_double_column(fig, "Norway_alpine_forest_cooccurrence")
