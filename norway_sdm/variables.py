"""Shared display order for attributions and environmental distributions."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

from .interpretation import relative_ig
from .study import DPI, INPUTS, OUTPUT, REFERENCE

VARIABLES = {
    "bio01d": ("MAT", "#C8313E"),
    "bio04d": ("t_season", "#E88713"),
    "gdd5": ("gdd5", "#F6D54A"),
    "cdd": ("cdd", "#80502B"),
    "bio12d": ("MAP", "#004C80"),
    "bio15d": ("p_season", "#56B4E9"),
    "scd": ("snow", "#FFFFFF"),
    "swe": ("s_water", "#CBEAFA"),
    "fd": ("frost", "#90969C"),
    "alt": ("altitude", "#E58DB6"),
}
LABELS, COLORS = zip(*VARIABLES.values())
INK = "#192F3F"


def export(fig, name):
    dest = OUTPUT / "interpretation"
    dest.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "tiff"):
        options = {"pil_kwargs": {"compression": "tiff_lzw"}} if extension == "tiff" else {}
        fig.savefig(dest / f"{name}.{extension}", dpi=DPI, **options)
    plt.close(fig)


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DBE3E9", lw=0.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#A7B7C1")
    ax.tick_params(length=0, pad=5, colors=INK)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=40, ha="right", rotation_mode="anchor")


@plt.rc_context({"font.sans-serif": ["DejaVu Sans"]})
def plot_ig(period, source):
    table = pd.read_csv(source / f"ig_{period}.csv", dtype={"period": str})
    if not table.period.eq(period).all():
        raise ValueError("Wrong IG period")
    for taxon, group in table.groupby("taxon"):
        if len(group) != len(INPUTS) or set(group.variable) != set(INPUTS):
            raise ValueError(f"Expected one contribution per input for {taxon}")
        values = group.set_index("variable").loc[list(VARIABLES)]
        shares = relative_ig(values.mean_absolute_ig)
        np.testing.assert_allclose(shares, values.relative_ig, atol=1e-8)
        fig, ax = plt.subplots(figsize=(7.4, 4.6), layout="constrained")
        ax.set_title(f"{taxon} · {period}", fontsize=16, color=INK, pad=12)
        ax.set_ylabel("Relative Integrated Gradients", color=INK, fontsize=12)
        ax.set(ylim=(0, 1), yticks=np.linspace(0, 1, 6), xlim=(-0.55, 9.55))
        bars = ax.bar(
            range(len(shares)), shares, width=0.72, color=COLORS, edgecolor=INK, linewidth=0.85
        )
        for bar, share in zip(bars, shares, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                min(share + 0.018, 0.95),
                f"{share:.3f}",
                ha="center",
                fontsize=9,
                color=INK,
            )
        style_axis(ax)
        export(fig, f"Attributions_{taxon.replace(' ', '_')}_{period}")


def standardized_means(grid):
    means = np.stack([patch.mean(axis=(0, 1)) for patch in grid.climatic_map])
    return pd.DataFrame(StandardScaler().fit_transform(means), columns=INPUTS, index=grid.index)


def reference_violins():
    means = pd.read_csv(REFERENCE / "patch_means_2018_z.csv", index_col="site_id")
    clusters = pd.read_csv(REFERENCE / "clusters_2018.csv", index_col="site_id")
    plot_violins(means, clusters)


def plot_violins(means, clusters):
    if (
        not means.index.is_unique
        or not clusters.index.is_unique
        or not means.index.sort_values().equals(clusters.index.sort_values())
    ):
        raise ValueError("Cluster IDs must match the patch means one-to-one")
    standardized = means.astype("f4").assign(Cluster=clusters.Cluster)
    if not np.isfinite(standardized.to_numpy()).all() or set(standardized.Cluster) != set(range(6)):
        raise ValueError("Expected finite patch means and six matched clusters")
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharey=True, layout="constrained")
    for ax, (label, group) in zip(axes.flat, standardized.groupby("Cluster"), strict=True):
        data = group[list(VARIABLES)].melt(var_name="variable", value_name="z")
        sns.violinplot(
            data=data,
            x="variable",
            y="z",
            order=list(VARIABLES),
            hue="variable",
            palette=dict(zip(VARIABLES, COLORS)),
            saturation=1,
            legend=False,
            dodge=False,
            cut=0,
            inner="quart",
            linewidth=0.9,
            linecolor=INK,
            ax=ax,
        )
        style_axis(ax)
        ax.set_title(
            f"Cluster {label}  ·  n = {len(group):,}", color=INK, weight="bold", fontsize=14
        )
        ax.set(xlabel="", ylabel="")
    fig.supylabel("Standardized patch mean (z-score)", color=INK, fontsize=15)
    export(fig, "2018_violin_cluster_variables_distribution")
    standardized.to_csv(
        OUTPUT / "interpretation" / "cluster_variables_2018.csv", index_label="site_id"
    )
