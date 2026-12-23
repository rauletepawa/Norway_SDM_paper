"""Variable contributions on sites where each taxon is predicted present."""

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients

from .model import FULL, TEMPORAL, predict
from .study import INPUTS, KEY_TAXA, OUTPUT, PERIODS, site_grid, species_index


def relative_ig(values):
    values = np.asarray(values, dtype=float)
    total = values.sum()
    if values.ndim != 1 or not np.isfinite(total) or total <= 0 or (values < 0).any():
        raise ValueError("Relative IG requires nonnegative magnitudes with a positive finite sum")
    return values / total


def mean_magnitudes(model, images, rows, target, device):
    if not len(rows):
        raise ValueError(f"No predicted presences for target {target}")
    ig = IntegratedGradients(model.to(device))
    contributions = []
    for batch in torch.as_tensor(rows).split(32 if device == "cuda" else 1):
        attribution = ig.attribute(images[batch].to(device), target=target, baselines=0, n_steps=50)
        contributions.append(attribution.abs().sum(dim=(2, 3)).detach().cpu().numpy())
    return np.concatenate(contributions).mean(axis=0)


def calculate(period, taxa, device):
    protocol = TEMPORAL if period == "2018" else FULL
    model, threshold = protocol.load()
    grid = site_grid(period)
    images = protocol.normalize(np.stack(grid.climatic_map))
    scores = predict(model, images)
    species = species_index()
    for name in taxa:
        target = species.get_loc(name)
        rows = np.flatnonzero(scores[:, target] >= threshold)
        print(f"{period} {name}: {len(rows):,} sites", flush=True)
        values = mean_magnitudes(model, images, rows, target, device)
        yield pd.DataFrame(
            {
                "taxon": name,
                "period": period,
                "checkpoint": protocol.checkpoint,
                "threshold": threshold,
                "sites": len(rows),
                "variable": INPUTS,
                "mean_absolute_ig": values,
                "relative_ig": relative_ig(values),
            }
        )


def run(projections=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dest = OUTPUT / "interpretation"
    dest.mkdir(parents=True, exist_ok=True)
    for period in PERIODS if projections else PERIODS[:1]:
        taxa = (*KEY_TAXA, "Erica cinerea") if period == "2018" else ("Salix reticulata",)
        result = pd.concat(calculate(period, taxa, device), ignore_index=True)
        result.to_csv(dest / f"ig_{period}.csv", index=False)
