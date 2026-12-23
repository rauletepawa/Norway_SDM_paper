"""Export Figure 1 and reusable tiles from the project's ten-channel ResNet-18."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from PIL import Image

from .graphics import plot_example_location
from .model import TEMPORAL, predict
from .study import (
    CHANNELS,
    DPI,
    KEY_TAXA,
    OUTPUT,
    assemblages,
    species_index,
    ten_channels,
)

DEST = OUTPUT / "Figure 1"
INPUTS = [*CHANNELS, "altitude"]
STAGES = {
    "relu": "Stem",
    "maxpool": "Max pool",
    "layer1": "Stage 1",
    "layer2": "Stage 2",
    "layer3": "Stage 3",
    "layer4": "Stage 4",
}
INK, MUTED, TEAL = "#142d3c", "#3f5967", "#006d70"


def example_site():
    frame = assemblages()
    site = frame.loc[(frame.grid_index == 126931) & (frame.year == 2011)].copy()
    if len(site) != 1:
        raise ValueError("Expected the 2011 example from grid 126931")
    site["climatic_map"] = site.climatic_map.map(ten_channels)
    return site


def extract_maps(model, images):
    maps = {}
    handles = []

    def capture(name):
        def hook(module, inputs, output):
            # Later in-place operations must not change the recorded tensor.
            maps[name] = output[0].detach().cpu().numpy().copy()

        return hook

    for name, module in model.resnet.named_modules():
        if name in STAGES or isinstance(module, torch.nn.Conv2d):
            handles.append(module.register_forward_hook(capture(name)))
    try:
        with torch.no_grad():
            scores = model(images).sigmoid()[0].numpy()
    finally:
        for handle in handles:
            handle.remove()
    if not np.isfinite(scores).all() or not all(np.isfinite(x).all() for x in maps.values()):
        raise ValueError("Non-finite ResNet output")
    return maps, scores


def select_channels(tensor, count=2):
    # There is no spatial variance left in a 1 x 1 map.
    strength = np.abs(tensor[:, 0, 0]) if tensor.shape[1:] == (1, 1) else tensor.std(axis=(1, 2))
    return np.argsort(-strength, kind="stable")[:count]


def evaluate_2018(model, threshold):
    df = assemblages("2018")
    if not df.year.eq(2018).all() or not df.grid_index.is_unique:
        raise ValueError("Expected one 2018 GBIF assemblage per grid cell")
    df["climatic_map"] = df.climatic_map.map(ten_channels)
    labels = torch.from_numpy(np.stack(df.species_vector)).bool()
    scores = predict(model, TEMPORAL.normalize(np.stack(df.climatic_map)))
    if scores.shape != labels.shape:
        raise ValueError("Invalid 2018 predictions")
    present = torch.from_numpy(scores >= threshold)
    support = labels.sum(0).float()
    negatives = len(df) - support
    tp = (present & labels).sum(0).float()
    tn = (~present & ~labels).sum(0).float()
    sensitivity = tp / support.clamp_min(1)
    specificity = tn / negatives.clamp_min(1)
    weights = support / support.sum()
    macro = (sensitivity + specificity - 1).mean().item()
    micro = (tp.sum() / support.sum() + tn.sum() / negatives.sum() - 1).item()
    weighted = (weights @ sensitivity + weights @ specificity - 1).item()
    return {
        "sites": len(df),
        "taxa": len(support),
        "unrecorded": int((support == 0).sum()),
        "threshold": float(threshold),
        "macro_tss": macro,
        "micro_tss": micro,
        "weighted_tss": weighted,
    }


def limits_for_input(values):
    low, high = values.min(), values.max()
    return (low, high) if low != high else (low - 0.1, high + 0.1)


def save_tile(path, values, limits, cmap):
    rgba = plt.get_cmap(cmap)(Normalize(*limits)(values), bytes=True)
    tile = Image.fromarray(rgba).convert("RGB").resize((945, 945), Image.Resampling.NEAREST)
    tile.save(path, dpi=(DPI, DPI))


def export_tiles(raw, maps, selected, peak, destination=DEST):
    inputs, features = destination / "Inputs", destination / "Feature maps"
    inputs.mkdir(exist_ok=True)
    features.mkdir(exist_ok=True)
    rows = []
    for i, (name, values) in enumerate(zip(INPUTS, raw, strict=True)):
        path = inputs / f"{i + 1:02d}_{name}.png"
        limits = limits_for_input(values)
        save_tile(path, values, limits, "viridis")
        rows.append(
            (path.name, name, i, *values.shape, values.min(), values.max(), *limits, "viridis")
        )
        fig, ax = plt.subplots(figsize=(945 / DPI, 1050 / DPI), dpi=DPI)
        ax.set_position([0.055, 0.14, 0.89, 0.80])
        img = ax.imshow(
            values, interpolation="nearest", cmap="viridis", vmin=limits[0], vmax=limits[1]
        )
        ax.axis("off")
        ax.set_title(name, fontsize=10, weight="bold", color=INK, pad=4)
        if values.min() == values.max():
            fig.text(0.5, 0.064, f"Constant value: {values.min():g}", ha="center", fontsize=9)
        else:
            bar = fig.colorbar(
                img, cax=fig.add_axes([0.08, 0.090, 0.84, 0.024]), orientation="horizontal"
            )
            bar.ax.tick_params(labelsize=8)
        fig.savefig(inputs / f"{path.stem}_labelled.png", dpi=DPI)
        plt.close(fig)
    for name, tensor in maps.items():
        if name in STAGES:
            limits, cmap = (0, peak), "viridis"
        else:
            bound = np.abs(tensor).max()
            limits, cmap = (-bound, bound), "RdBu_r"
        for i in selected[name]:
            values = tensor[i]
            path = features / f"{name}_ch{i:03d}.png"
            save_tile(path, values, limits, cmap)
            rows.append(
                (path.name, name, i, *values.shape, values.min(), values.max(), *limits, cmap)
            )
    pd.DataFrame(
        rows,
        columns=[
            "file",
            "source",
            "channel_zero_based",
            "height",
            "width",
            "minimum",
            "maximum",
            "scale_min",
            "scale_max",
            "colour_map",
        ],
    ).to_csv(destination / "tiles.csv", index=False)


def figure(site, raw, maps, selected, peak, predictions, metrics):
    # Compose at the journal's double-column width, using top-left pixel coordinates.
    width, height = 1961, 2560
    fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI, facecolor="white")

    def text(x, y, label, size=8, **style):
        fig.text(
            x / width,
            1 - y / height,
            label,
            fontsize=size,
            va="center",
            color=style.pop("color", INK),
            **style,
        )

    def axes(x, y, w, h):
        return fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])

    def tile(x, y, size, values, limits):
        ax = axes(x - size / 2, y, size, size)
        ax.imshow(values, cmap="viridis", vmin=limits[0], vmax=limits[1], interpolation="nearest")
        ax.axis("off")

    def heading(x, y, letter, title):
        text(x, y, letter, 12, weight="bold", color=TEAL)
        text(x + 66, y, title, 11, weight="bold")

    def rule(y):
        fig.add_artist(Line2D([0.025, 0.975], [1 - y / height] * 2, color="#a4b8bf", lw=0.75))

    heading(50, 49, "A", "Environmental inputs")
    text(
        1911,
        49,
        f"Grid {site.grid_index}  |  {site.year}  |  {site.latitude:.5f}° N, {site.longitude:.5f}° E",
        color=MUTED,
        ha="right",
    )
    for i, (name, values) in enumerate(zip(INPUTS, raw, strict=True)):
        x, y = 210 + (i % 5) * 385, 151 + (i // 5) * 387
        text(x, y - 35, name, 9, weight="bold", ha="center")
        tile(x, y, 282, values, limits_for_input(values))
        low, high = values.min(), values.max()
        label = f"{low:.4g} – {high:.4g}" if low != high else f"{low:g} (constant)"
        text(x, y + 310, label, ha="center", color=MUTED)
    text(
        50,
        911,
        "10 rasters, 32 × 32 pixels each. Colours span each raster’s own range before normalisation.",
        color=MUTED,
    )
    rule(954)
    heading(50, 1008, "B", "ResNet-18 feature maps")
    text(1911, 1008, "Channels × height × width", ha="right", color=MUTED)
    for i, (name, title) in enumerate(STAGES.items()):
        x = 190 + 316 * i
        tensor = maps[name]
        text(x, 1084, title, 9, weight="bold", ha="center")
        text(x, 1132, " × ".join(map(str, tensor.shape)), ha="center", color=MUTED)
        if i:
            fig.add_artist(
                FancyArrowPatch(
                    ((x - 186) / width, 1 - 1084 / height),
                    ((x - 130) / width, 1 - 1084 / height),
                    transform=fig.transFigure,
                    color=TEAL,
                    arrowstyle="-|>",
                    mutation_scale=8,
                    lw=0.9,
                )
            )
        for j, channel in enumerate(selected[name]):
            y = 1175 + 322 * j
            values = tensor[channel]
            tile(x, y, 248, values, (0, peak))
            if values.size == 1:
                text(x, y + 124, f"{values.item():.3f}", 10, weight="bold", ha="center")
            text(x, y + 275, f"Ch. {channel}", ha="center", color=MUTED)
    text(50, 1840, "Stem: convolution, batch norm, ReLU. Two blocks per stage.", color=MUTED)
    text(1290, 1840, "Activation", ha="right")
    text(1350, 1840, "0", ha="right")
    gradient = axes(1375, 1826, 420, 28)
    gradient.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap="viridis")
    gradient.axis("off")
    text(1815, 1840, f"{peak:.2f}")
    rule(1896)
    heading(50, 1955, "C", "Example predictions")
    heading(1110, 1955, "D", "2018 evaluation")
    text(
        50,
        2020,
        f"512 pooled features, linear layer, {len(predictions):,} sigmoid scores",
        color=MUTED,
    )
    text(1110, 2020, f"{metrics['sites']:,} GBIF sites  |  True skill statistic", color=MUTED)
    scores = predictions.loc[list(KEY_TAXA)]
    ax = axes(439, 2070, 562, 381)
    ax.barh(range(len(scores)), scores, height=0.63, color=TEAL)
    ax.set(
        yticks=range(len(scores)),
        yticklabels=scores.index,
        xlim=(0, 1),
        ylim=(len(scores) - 0.5, -0.5),
    )
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1"])
    ax.tick_params(length=0, colors=INK, labelsize=8, pad=3)
    plt.setp(ax.get_yticklabels(), style="italic")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d9e3e7", lw=0.6)
    ax.set_xlabel("Predicted occurrence probability", fontsize=8, color=INK)
    for i, (key, label) in enumerate(
        [("macro_tss", "Macro"), ("micro_tss", "Micro"), ("weighted_tss", "Frequency-weighted")]
    ):
        y = 2110 + 77 * i
        text(1110, y, label, 9)
        text(1905, y, f"{metrics[key]:.3f}", 10, weight="bold", ha="right", color=TEAL)
    text(1110, 2354, f"Presence threshold: {metrics['threshold']:.4f}", color=MUTED)
    text(
        1110,
        2446,
        f"Macro TSS includes {metrics['unrecorded']} taxa with no\n2018 records. Their sensitivity was\nset to zero for this calculation.",
        color=MUTED,
        linespacing=1.3,
    )
    for ext in ("png", "pdf", "tiff"):
        options = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
        fig.savefig(DEST / f"Figure_1_ResNet18.{ext}", dpi=DPI, **options)
    plt.close(fig)
    with Image.open(DEST / "Figure_1_ResNet18.png") as image:
        for name, top, bottom in [
            ("A_inputs", 0, 950),
            ("B_feature_maps", 958, 1892),
            ("CD_predictions_and_evaluation", 1900, height),
        ]:
            image.crop((0, top, width, bottom)).save(DEST / f"{name}.png", dpi=(DPI, DPI))


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    site = example_site()
    plot_example_location(site.iloc[0], DEST)
    model, threshold = TEMPORAL.load()
    raw = site.iloc[0].climatic_map.transpose(2, 0, 1)
    images = TEMPORAL.normalize(np.stack(site.climatic_map))
    maps, scores = extract_maps(model, images)
    selected = {name: select_channels(tensor) for name, tensor in maps.items()}
    peak = max(maps[name].max() for name in STAGES)
    predictions = pd.Series(scores, index=species_index(), name="probability")
    predictions.to_csv(DEST / "predictions.csv", index_label="species")
    metrics = evaluate_2018(model, threshold)
    pd.DataFrame([metrics]).to_csv(DEST / "evaluation_2018.csv", index=False)
    site[["grid_index", "year", "latitude", "longitude"]].assign(
        checkpoint=TEMPORAL.checkpoint
    ).to_csv(DEST / "site.csv", index_label="row_label")
    np.savez_compressed(DEST / "tensors.npz", raw=raw, normalised=images[0].numpy(), **maps)
    export_tiles(raw, maps, selected, peak)
    figure(site.iloc[0], raw, maps, selected, peak, predictions, metrics)
