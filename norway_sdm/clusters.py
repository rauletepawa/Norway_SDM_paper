"""One clustering shared by the regional map and climate violins."""

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

from .graphics import save_double_column
from .model import TEMPORAL
from .study import DPI, OUTPUT, REFERENCE, SHAPE, site_grid
from .variables import plot_violins, standardized_means


def fit_clusters(grid):
    import umap

    model, _ = TEMPORAL.load()
    encoder = torch.nn.Sequential(*list(model.resnet.children())[:-1])
    images = TEMPORAL.normalize(np.stack(grid.climatic_map))
    with torch.inference_mode():
        features = torch.cat([encoder(x.contiguous()).flatten(1) for x in images.split(32)])
    xyz = umap.UMAP(n_components=3, random_state=42).fit_transform(features.numpy())
    labels = KMeans(n_clusters=6, random_state=42, n_init="auto").fit_predict(xyz)
    return pd.DataFrame(grid[["longitude", "latitude"]]).assign(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], Cluster=labels
    )


def run(refit=False):
    if refit:
        grid = site_grid("2018")
        sites = fit_clusters(grid)
        sites.to_csv(OUTPUT / "refitted_clusters.csv", index_label="site_id")
        means = standardized_means(grid)
    else:
        sites = pd.read_csv(
            REFERENCE / "clusters_2018.csv", index_col="site_id", float_precision="round_trip"
        )
        means = pd.read_csv(REFERENCE / "patch_means_2018_z.csv", index_col="site_id")
    palette = matplotlib.colors.ListedColormap(
        ["red", "blue", "green", "orange", "purple", "brown"]
    )
    plot_clusters_2018(sites[["x", "y", "z"]].to_numpy(dtype="f4"), sites, palette)
    plot_violins(means, sites)


def plot_clusters_2018(xyz, sites, cmap):
    labels = sites["Cluster"].to_numpy()
    if xyz.shape != (len(sites), 3) or not np.array_equal(np.unique(labels), np.arange(6)):
        raise ValueError("Expected one 3D coordinate per site and six 2018 clusters")
    name = "2018_UMAP_and_bioclimatic_regions"
    with plt.rc_context(
        {"pdf.fonttype": 42, "font.size": 8.5, "axes.linewidth": 0.6, "grid.linewidth": 0.45}
    ):
        fig = plt.figure(figsize=(1961 / DPI, 1141 / DPI), dpi=DPI)
        ax = fig.add_axes([0.008, 0.146, 0.447, 0.768], projection="3d")
        ax.scatter(*xyz.T, c=labels, cmap=cmap, s=8, linewidths=0)
        ax.tick_params(pad=0)
        ax.set_xlabel("UMAP 1", fontsize=9, labelpad=1)
        ax.set_ylabel("UMAP 2", fontsize=9, labelpad=1)
        ax.set_zlabel("UMAP 3", fontsize=9, labelpad=-3)
        fig.text(
            0.24,
            0.953,
            "UMAP projection with K-means clusters",
            fontsize=11,
            weight="bold",
            ha="center",
            va="center",
        )

        geo = fig.add_axes([0.568, 0.206, 0.425, 0.692])
        norway = gpd.read_file(SHAPE).to_crs(4326)
        norway.plot(ax=geo, color="lightgray", edgecolor="black", linewidth=0.25)
        points = gpd.GeoDataFrame(
            sites, geometry=gpd.points_from_xy(sites.longitude, sites.latitude), crs=4326
        )
        for i, group in points.groupby("Cluster"):
            group.plot(ax=geo, color=cmap(int(i)), markersize=0.82, linewidth=0, alpha=0.8)
        geo.set_xlabel("Longitude", fontsize=10, labelpad=2)
        geo.set_ylabel("Latitude", fontsize=10, labelpad=2)
        geo.tick_params(length=2.5, pad=2)
        fig.text(
            0.7805,
            0.953,
            "Clusterized Bioclimatic regions 2018",
            fontsize=11,
            weight="bold",
            ha="center",
            va="center",
        )
        handles = [
            matplotlib.lines.Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                color=cmap(i),
                markersize=7,
                label=f"Cluster {i}",
            )
            for i in range(6)
        ]
        fig.legend(
            handles=handles,
            loc="center",
            bbox_to_anchor=(0.5, 0.054),
            ncol=6,
            fontsize=9.5,
            handlelength=1,
            handletextpad=0.4,
            columnspacing=1.35,
            frameon=False,
        )
        save_double_column(fig, name)
