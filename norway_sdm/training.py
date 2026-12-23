"""Reconstructed ResNet-18 fine-tuning recipe, separate from the archived runs."""

import json
import pickle
from math import cos, pi

import numpy as np
import torch
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision.ops import sigmoid_focal_loss

from .model import FULL, TEMPORAL, ResNet18
from .study import INPUTS, OUTPUT, assemblages, species_index, ten_channels


def learning_rate(epoch, epochs):
    if epoch < 5:
        return 1e-4 + (1e-3 - 1e-4) * epoch / 4
    return 1e-6 + (1e-3 - 1e-6) * (1 + cos(pi * (epoch - 4) / (epochs - 5))) / 2


def species_thresholds(labels, scores):
    if labels.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Expected finite validation scores matching the label matrix")
    cutoffs = np.full(scores.shape[1], np.nan, dtype="f4")
    for i, target in enumerate(labels.T):
        if target.min() == target.max():
            continue
        fpr, tpr, thresholds = roc_curve(target, scores[:, i])
        cutoffs[i] = thresholds[1:][np.argmax((tpr - fpr)[1:])]
    if not np.isfinite(cutoffs).any():
        raise ValueError("No validation taxon has both positive and negative labels")
    return cutoffs


def loaders(frame, protocol, seed):
    if len(frame) < 3:
        raise ValueError("Training requires at least two examples and one validation example")
    train, validation = train_test_split(np.arange(len(frame)), test_size=0.15, random_state=seed)
    maps, labels = frame.climatic_map.to_numpy(), frame.species_vector.to_numpy()

    def batch(rows):
        patches = np.stack([ten_channels(maps[i]) for i in rows])
        targets = torch.as_tensor(np.stack(labels[rows]), dtype=torch.float32)
        return protocol.normalize(patches).contiguous(), targets

    return (
        DataLoader(
            train, batch_size=32, shuffle=True, collate_fn=batch, drop_last=len(train) % 32 == 1
        ),
        DataLoader(validation, batch_size=32, collate_fn=batch),
    )


def run_epoch(model, batches, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses, predictions, labels = [], [], []
    with torch.set_grad_enabled(training):
        for images, targets in batches:
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(device))
            loss = sigmoid_focal_loss(
                logits, targets.to(device), alpha=0.999, gamma=2, reduction="mean"
            )
            if not torch.isfinite(loss):
                raise ValueError("Non-finite focal loss")
            losses.append((loss.item(), len(images)))
            if training:
                loss.backward()
                optimizer.step()
            else:
                predictions.append(logits.sigmoid().cpu())
                labels.append(targets)
    mean = sum(loss * size for loss, size in losses) / sum(size for _, size in losses)
    if training:
        return mean
    return mean, torch.cat(labels).numpy(), torch.cat(predictions).numpy()


def train(end_year, epochs, seed):
    if end_year not in (2017, 2018) or epochs < 1:
        raise ValueError("Choose a 2017 or 2018 cutoff and a positive epoch count")
    protocol = TEMPORAL if end_year == 2017 else FULL
    dest = OUTPUT / "retrained" / str(end_year)
    if dest.exists():
        raise FileExistsError(f"Choose a new SDM_OUTPUT to preserve {dest}")
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = assemblages()
    frame = frame.loc[frame.year.between(1991, end_year)]
    train_batches, validation_batches = loaders(frame, protocol, seed)
    model = ResNet18(len(species_index()), pretrained=True).to(device)
    model.requires_grad_(False)
    model.resnet.conv1.requires_grad_(True)
    model.resnet.fc.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    dest.mkdir(parents=True)
    split = frame[["grid_index", "year"]].copy()
    split["subset"] = np.where(
        np.isin(np.arange(len(frame)), validation_batches.dataset), "validation", "train"
    )
    split.to_csv(dest / "split.csv", index=False)
    best, best_epoch = float("inf"), None
    history = []
    for epoch in range(epochs):
        if epoch == 3:
            model.requires_grad_(True)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(epoch, epochs)
        loss = run_epoch(model, train_batches, device, optimizer)
        validation, labels, scores = run_epoch(model, validation_batches, device)
        history.append(
            {
                "epoch": epoch + 1,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "train_loss": loss,
                "validation_loss": validation,
            }
        )
        print(history[-1], flush=True)
        if validation < best:
            thresholds = species_thresholds(labels, scores)
            torch.save(model.state_dict(), dest / protocol.checkpoint)
            with (dest / protocol.threshold_file).open("wb") as file:
                pickle.dump(thresholds, file)
            best, best_epoch = validation, epoch + 1
        metadata = {
            "input_channels": INPUTS,
            "seed": seed,
            "end_year": end_year,
            "epochs": epochs,
            "best_epoch": best_epoch,
            "global_threshold": float(thresholds[np.isfinite(thresholds)].mean()),
            "taxa_with_thresholds": int(np.isfinite(thresholds).sum()),
            "train_rows": len(train_batches.dataset),
            "validation_rows": len(validation_batches.dataset),
            "history": history,
        }
        (dest / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
