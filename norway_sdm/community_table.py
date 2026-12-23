"""Table 1: unweighted statistics across the selected prediction sites."""

import pandas as pd

from .study import PERIODS

INDICATORS = {
    "shannon_nats": ("Shannon entropy (nats)", 3),
    "pielou_evenness": ("Probability-based Pielou’s evenness (J′)", 6),
    "mean_sorensen": ("Mean local Sørensen dissimilarity", 3),
    "richness": ("Total species richness", 2),
    "redlisted_richness": ("Threatened species richness", 2),
}


def summarize(results):
    columns = list(INDICATORS)
    frames = {}
    for period, sites in results.items():
        if sites[columns].isna().any().any():
            raise ValueError(f"Missing community indicators in {period}")
        frames[period] = sites[columns].agg(["mean", "std", "median", "min", "max"]).T
    return pd.concat(frames, names=["period", "indicator"])


def write_table(summary, path):
    lines = [
        "**Table 1. Predicted plant community diversity and species richness across 11,470 sites "
        "in Norway in 2018 and under RCP8.5 for 2021–2040 and 2061–2080.**",
        "",
        "| Indicator | Period | Mean | SD | Median | Min. | Max. |",
        "|:---|:---|---:|---:|---:|---:|---:|",
    ]
    for field, (label, decimals) in INDICATORS.items():
        for period in PERIODS:
            row = summary.loc[(period, field)]
            values = [f"{row['mean']:.{decimals}f}", f"{row['std']:.{decimals}f}"]
            for key in ("median", "min", "max"):
                value = row[key]
                values.append(
                    f"{value:g}" if field.endswith("richness") else f"{value:.{decimals}f}"
                )
            lines.append(f"| {label} | {period.replace('-', '–')} | {' | '.join(values)} |")
    lines.extend(
        [
            "",
            "*Summary statistics.* Each period covers the same 11,470 sites. SD is the sample "
            "standard deviation across sites, not a measure of uncertainty in the model predictions.",
            "",
            "*Shannon entropy.* We normalised predicted occurrence probabilities across all 1,819 "
            "modelled taxa at each site to sum to one and calculated Shannon entropy using natural logarithms.",
            "",
            "*Probability-based Pielou’s evenness.* For J′, we retained only taxa whose predicted "
            "occurrence probabilities met or exceeded the presence threshold at each site. We renormalised "
            "those probabilities to sum to one, recalculated Shannon entropy and divided it by the natural "
            "logarithm of the number of retained taxa. Thresholding narrows the range of retained "
            "probabilities, so J′ values close to one do not imply equal abundances in the field.",
            "",
            "*Local Sørensen dissimilarity.* For each site, we averaged the pairwise dissimilarity in "
            "predicted species presence or absence between that site and its four nearest neighbours. "
            "Values range from 0 (identical species sets) to 1 (no shared species).",
            "",
            "*Richness.* Total species richness is the number of taxa predicted to occur at each site "
            "among all 1,819 modelled taxa. Threatened species richness counts only those predicted to "
            "occur among the 162 modelled taxa classified as Critically Endangered (CR), Endangered (EN) "
            "or Vulnerable (VU) on the 2021 Norwegian Red List.",
            "",
            "*Comparison across periods.* The 2018 estimates and the RCP8.5 projections used different "
            "fitted models and presence thresholds (0.5083 and 0.5155, respectively). Differences from "
            "2018 therefore cannot be attributed to climate alone.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
