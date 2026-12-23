"""Community indicators and species distributions at the fixed prediction sites."""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import entropy

from .community_table import summarize, write_table
from .model import FULL, TEMPORAL, predict
from .study import (
    DPI,
    OUTPUT,
    PERIODS,
    SHAPE,
    site_grid,
    species_index,
    threatened_species,
)

GROUPS = {
    "Alpine": (
        "Salix lanata",
        "Salix polaris",
        "Betula nana",
        "Harrimanella hypnoides",
        "Micranthes stellaris",
        "Oxyria digyna",
        "Sibbaldia procumbens",
        "Ranunculus glacialis",
    ),
    "Forest": (
        "Picea abies",
        "Betula pubescens",
        "Pinus sylvestris",
        "Salix caprea",
        "Alnus incana",
        "Lathyrus linifolius",
        "Knautia arvensis",
        "Prunus padus",
    ),
}


def four_neighbors(sites):
    points = gpd.points_from_xy(sites.longitude, sites.latitude, crs=4326).to_crs(25833)
    xy = np.column_stack((points.x, points.y))
    if len(xy) < 5 or not sites.index.is_unique or len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError("Four neighbors require at least five distinct sites and unique IDs")
    tree = cKDTree(xy)
    distances, _ = tree.query(xy, k=5)
    # Include all ties at the fourth neighbor, ignoring sub-millimetre projection noise.
    candidates = tree.query_ball_point(xy, distances[:, 4] + 0.001)
    ids = sites.index.to_numpy()
    neighbors = np.empty((len(xy), 4), dtype=int)
    for i, nearby in enumerate(candidates):
        nearby.remove(i)
        distance = np.linalg.norm(xy[nearby] - xy[i], axis=1)
        order = np.lexsort((ids[nearby], distance.round(3)))
        neighbors[i] = np.asarray(nearby)[order[:4]]
    return neighbors, np.linalg.norm(xy[neighbors] - xy[:, None], axis=2)


def mean_sorensen(present, neighbors):
    richness = present.sum(axis=1)
    dissimilarity = []
    for other in neighbors.T:
        total = richness + richness[other]
        if (total == 0).any():
            raise ValueError("Sorensen dissimilarity is undefined for two empty communities")
        unique = np.logical_xor(present, present[other]).sum(axis=1)
        dissimilarity.append(unique / total)
    return np.mean(dissimilarity, axis=0)


def local_evenness(probabilities, present):
    richness = present.sum(axis=1)
    if (richness < 2).any():
        raise ValueError("Pielou's evenness requires at least two predicted species per site")
    # scipy normalizes the retained scores within each site before computing H.
    local_h = entropy(np.where(present, probabilities, 0.0).astype(float), axis=1)
    evenness = local_h / np.log(richness)
    if not np.isfinite(evenness).all() or (evenness < 0).any() or (evenness > 1 + 1e-12).any():
        raise ValueError("Invalid probability-based Pielou evenness")
    return local_h, np.minimum(evenness, 1.0)


def community_metrics(period, red):
    grid = site_grid(period)
    protocol = TEMPORAL if period == "2018" else FULL
    model, threshold = protocol.load()
    probabilities = predict(model, protocol.normalize(np.stack(grid.climatic_map)))
    present = probabilities >= threshold
    sites = pd.DataFrame(grid[["longitude", "latitude"]]).copy()
    sites.index.name = "site_id"
    neighbors, distances = four_neighbors(sites)
    sites["shannon_nats"] = entropy(probabilities.astype(float), axis=1)
    sites["local_shannon_nats"], sites["pielou_evenness"] = local_evenness(probabilities, present)
    sites["mean_sorensen"] = mean_sorensen(present, neighbors)
    sites["richness"] = present.sum(axis=1)
    sites["redlisted_richness"] = present[:, red].sum(axis=1)
    for i in range(4):
        sites[f"neighbor_{i + 1}_id"] = sites.index.to_numpy()[neighbors[:, i]]
        sites[f"neighbor_{i + 1}_km"] = distances[:, i] / 1000
    return sites, pd.DataFrame(present, columns=species_index(), index=sites.index)


def plot_distributions(sites, present, norway, period):
    taxa = ["Salix reticulata"]
    if period == "2018":
        taxa.extend(
            [
                "Salix herbacea",
                "Erica cinerea",
                "Luzula sylvatica",
                "Narthecium ossifragum",
                "Primula vulgaris",
            ]
        )
    counts = pd.DataFrame(
        {name: present[list(group)].sum(axis=1) for name, group in GROUPS.items()}
    )
    counts.to_csv(OUTPUT / f"{period}_group_richness.csv")
    maps = {taxon: [(taxon, present[taxon], "red")] for taxon in taxa}
    maps["Alpine and forest co-occurrence"] = [
        ("Alpine", counts.Alpine >= 3, "blue"),
        ("Forest", counts.Forest >= 3, "green"),
    ]
    for name, groups in maps.items():
        fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
        norway.plot(ax=ax, color="lightgray", edgecolor="black", linewidth=0.4)
        for label, mask, color in groups:
            subset = sites.loc[mask]
            ax.scatter(
                subset.longitude,
                subset.latitude,
                color=color,
                alpha=0.6,
                s=4,
                label=f"{label}: {len(subset):,} sites",
            )
        ax.set(title=f"{name} · {period}", xlabel="Longitude (°E)", ylabel="Latitude (°N)")
        ax.legend(markerscale=3, frameon=False)
        fig.savefig(OUTPUT / f"{period}_{name.replace(' ', '_')}.png", dpi=DPI)
        plt.close(fig)


def draw_sites(ax, sites, norway, field, palette, limits):
    norway.plot(ax=ax, color="lightgray", edgecolor="#444444", linewidth=0.35)
    vmin, vmax = limits[field]
    dots = ax.scatter(
        sites.longitude,
        sites.latitude,
        c=sites[field],
        cmap=palette,
        s=9,
        linewidths=0,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_aspect(1 / np.cos(np.deg2rad(sites.latitude.mean())))
    ax.set_xlabel("Longitude (°E)", fontsize=18, labelpad=8)
    ax.set_ylabel("Latitude (°N)", fontsize=18, labelpad=8)
    ax.set_xticks(range(5, 31, 5))
    ax.set_yticks(range(58, 71, 2))
    ax.tick_params(labelsize=15)
    return dots


def plot_maps(sites, norway, panels, name, period, limits):
    fig, axes = plt.subplots(1, len(panels), figsize=(9.5 * len(panels), 10), squeeze=False)
    label = "Norway, 2018" if period == "2018" else f"Norway, {period} (RCP8.5)"
    for i, (field, title, subtitle, palette, units) in enumerate(panels):
        ax = axes[0, i]
        dots = draw_sites(ax, sites, norway, field, palette, limits)
        ax.set_title(title, fontsize=20, weight="semibold", pad=36)
        ax.text(
            0.5,
            1.016,
            f"{label}  ·  {subtitle}",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=15,
            color="#404040",
        )
        if len(panels) > 1:
            ax.set_title("AB"[i], loc="left", fontsize=22, weight="bold", pad=36)
        fmt = "%.4f" if field == "pielou_evenness" else None
        bar = fig.colorbar(dots, cax=ax.inset_axes([1.04, 0, 0.042, 1]), format=fmt)
        bar.set_label(units, fontsize=17, labelpad=10)
        bar.ax.tick_params(labelsize=14)
    spacing = 0.44 if panels[0][0] == "pielou_evenness" else 0.36
    fig.subplots_adjust(
        left=0.105 / len(panels), right=1 - 0.16 / len(panels), bottom=0.1, top=0.9, wspace=spacing
    )
    fig.savefig(OUTPUT / f"{name}.png", dpi=DPI, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_evenness_periods(results, norway, limits):
    fig, axes = plt.subplots(1, len(results), figsize=(21, 8.5), sharey=True)
    fig.suptitle("Probability-based Pielou’s evenness in Norway", fontsize=24, weight="semibold")
    for letter, ax, (period, sites) in zip("ABC", axes, results.items(), strict=True):
        dots = draw_sites(ax, sites, norway, "pielou_evenness", "viridis", limits)
        if ax is not axes[0]:
            ax.set_ylabel("")
        title = period if period == "2018" else f"{period} (RCP8.5)"
        ax.set_title(title, fontsize=20, pad=14)
        ax.set_title(letter, loc="left", fontsize=21, weight="bold", pad=14)
    bar = fig.colorbar(dots, cax=axes[-1].inset_axes([1.05, 0, 0.05, 1]), format="%.4f")
    bar.set_label("Evenness (J′)", fontsize=18, labelpad=12)
    bar.ax.tick_params(labelsize=15)
    fig.subplots_adjust(left=0.05, right=0.90, bottom=0.11, top=0.85, wspace=0.08)
    fig.savefig(
        OUTPUT / "Norway_pielou_evenness.png", dpi=DPI, bbox_inches="tight", pad_inches=0.18
    )
    plt.close(fig)


def run(projections=False):
    red = threatened_species()
    norway = gpd.read_file(SHAPE).to_crs(4326)
    results = {}
    for period in PERIODS if projections else PERIODS[:1]:
        sites, present = community_metrics(period, red)
        results[period] = sites
        plot_distributions(sites, present, norway, period)
        print(f"{period}: {sites.richness.sum():,} presences")
        sites.to_csv(OUTPUT / f"{period}_community_metrics.csv")
    render(results, norway, len(red), red.sum())


def render(results, norway, n_species, n_red, *, selected=False):
    combined = pd.concat(results.values())
    limits = {
        field: (combined[field].min(), combined[field].max())
        for field in ("shannon_nats", "pielou_evenness", "richness", "redlisted_richness")
    }
    limits["mean_sorensen"] = (0, 1)
    summary = summarize(results)
    summary.to_csv(OUTPUT / "community_summary.csv")
    if selected:
        write_table(summary, OUTPUT / "Norway-community-indicators.md")
    diversity = [
        (
            "shannon_nats",
            "Shannon entropy",
            "Relative occurrence probabilities",
            "viridis",
            "Entropy (nats)",
        ),
        (
            "mean_sorensen",
            "Mean Sørensen dissimilarity",
            "Four nearest sites",
            "magma_r",
            "Dissimilarity",
        ),
    ]
    pielou = (
        "pielou_evenness",
        "Probability-based Pielou’s evenness",
        "Predicted presences",
        "viridis",
        "Evenness (J′)",
    )
    if len(results) == len(PERIODS):
        plot_evenness_periods(results, norway, limits)
    richness = [
        (
            "richness",
            "Predicted species richness",
            f"All {n_species:,} modelled taxa",
            "YlGnBu",
            "Species count",
        ),
        (
            "redlisted_richness",
            "Predicted red-listed species richness",
            f"{n_red} taxa (CR, EN, VU)",
            "Reds",
            "Species count",
        ),
    ]
    for period, sites in results.items():
        plot_maps(sites, norway, [pielou], f"{period}_pielou_evenness_map", period, limits)
        plot_maps(
            sites, norway, [pielou, diversity[1]], f"{period}_pielou_sorensen", period, limits
        )
        if selected:
            plot_maps(sites, norway, [diversity[1]], f"{period}_mean_sorensen_map", period, limits)
        pair_limits = limits.copy()
        if selected and period == "2018":
            # These two panels predate the pooled projection scales.
            for field in ("shannon_nats", "richness", "redlisted_richness"):
                pair_limits[field] = (sites[field].min(), sites[field].max())
        for pair, name in [(diversity, "shannon_sorensen"), (richness, "species_richness")]:
            plot_maps(sites, norway, pair, f"{period}_{name}", period, pair_limits)
            if not selected:
                for panel in pair:
                    plot_maps(sites, norway, [panel], f"{period}_{panel[0]}_map", period, limits)
