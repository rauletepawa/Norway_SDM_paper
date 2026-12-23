"""Export the reported validation and temporal test results without refitting models."""

import matplotlib.pyplot as plt
import numpy as np

from .graphics import save_double_column
from .study import DPI, OUTPUT

# Model, validation loss, adaptive TSS, global TSS, global cutoff (from the supplied tables).
VALIDATION = [
    ("Baseline CNN (BCE)", 0.00588, (0.524, 0.549, 0.402), (0.367, 0.111, 0.122), 0.0063),
    ("Fine-tuned ResNet-18 (FL)", 0.00024, (0.490, 0.528, 0.389), (0.547, 0.561, 0.384), 0.5153),
    ("Baseline CNN (FL)", 0.00024, (0.462, 0.480, 0.345), (0.512, 0.509, 0.329), 0.5127),
    ("Fine-tuned ViT", 0.00025, (0.419, 0.430, 0.303), (0.419, 0.430, 0.303), 0.3012),
]
METRICS = ("Macro TSS", "Micro TSS", "Weighted TSS")
PANELS = (("(a) Global threshold", 3), ("(b) Adaptive threshold", 2))


def write_tables():
    header = " | ".join(METRICS)
    lines = ["## Validation performance by threshold strategy"]
    for title, column in PANELS:
        global_panel = column == 3
        cutoff_header = " Global threshold |" if global_panel else ""
        lines.extend(
            [
                "",
                f"**{title}**",
                "",
                f"| Model | Validation loss | {header} |{cutoff_header}",
                "|:---|---:|---:|---:|---:|" + ("---:|" if global_panel else ""),
            ]
        )
        best = np.max([row[column] for row in VALIDATION], axis=0)
        for row in VALIDATION:
            values = " | ".join(
                f"**{score:.3f}**" if score == maximum else f"{score:.3f}"
                for score, maximum in zip(row[column], best, strict=True)
            )
            cutoff = f" {row[4]:.4f} |" if global_panel else ""
            lines.append(f"| {row[0]} | {row[1]:.5f} | {values} |{cutoff}")
    lines.extend(
        [
            "",
            "*Note.* Bold values indicate the highest score for each TSS metric within each panel. "
            "Each model uses one threshold across species in (a) and species-specific thresholds in (b).",
            "",
            "## 2018 temporal test: global threshold",
            "",
            f"| Model | Evaluation loss | {header} |",
            "|:---|---:|---:|---:|---:|",
            "| Fine-tuned ResNet-18 (FL) | 0.00027 | 0.380 | 0.557 | 0.302 |",
            "",
            "The temporal test table did not report a numeric threshold.",
            "",
            "*Abbreviations:* TSS, true skill statistic; BCE, binary cross-entropy; FL, focal loss; "
            "CNN, convolutional neural network; ViT, Vision Transformer.",
        ]
    )
    (OUTPUT / "Model-thresholds.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_validation():
    fig, axes = plt.subplots(2, 1, figsize=(1961 / DPI, 1820 / DPI), dpi=DPI, sharey=True)
    fig.subplots_adjust(left=0.098, right=0.98, bottom=0.078, top=0.866, hspace=0.44)
    x = np.arange(len(VALIDATION))
    names = [
        row[0].replace("CNN (", "CNN\n(").replace("Fine-tuned ", "Fine-tuned\n")
        for row in VALIDATION
    ]
    colors = ("#236598", "#df8124", "#008573")
    for ax, (title, column) in zip(axes, PANELS, strict=True):
        ax.set_title(title, loc="left", fontsize=11.5, weight="bold", pad=8)
        ax.set_ylabel("TSS value", fontsize=10, labelpad=5)
        ax.set_ylim(0, 0.64)
        ax.set_yticks(np.linspace(0, 0.6, 7))
        ax.set_xticks(x, names, fontsize=9.5)
        ax.set_xlim(-0.5, len(x) - 0.5)
        ax.tick_params(length=0, pad=4)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#82919b")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d4dde3", linewidth=0.55)
        for i, (label, color) in enumerate(zip(METRICS, colors, strict=True)):
            scores = [row[column][i] for row in VALIDATION]
            bars = ax.bar(x + (i - 1) * 0.26, scores, width=0.235, color=color, label=label)
            ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(0.5, 0.958),
        ncol=3,
        frameon=False,
        handlelength=1.4,
        fontsize=10,
    )
    save_double_column(fig, "Adaptive_vs_global_thresholds")


def run():
    OUTPUT.mkdir(exist_ok=True)
    write_tables()
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 8.5}):
        plot_validation()
