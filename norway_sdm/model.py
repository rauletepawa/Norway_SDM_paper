"""Checkpoint-compatible multi-label ResNet and fixed channel scaling."""

import pickle
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torchvision import models

from .study import INPUTS, MODELS, species_index


class ResNet18(nn.Module):
    def __init__(self, classes, pretrained=False):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.resnet = models.resnet18(weights=weights)
        self.resnet.conv1 = nn.Conv2d(len(INPUTS), 64, 7, stride=2, padding=3, bias=False)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, classes)

    def forward(self, images):
        return self.resnet(images)


@dataclass(frozen=True)
class Protocol:
    suffix: str
    temperature_max: float

    @property
    def checkpoint(self):
        return f"RESNET18_55_FOCAL_tss_{self.suffix}"

    def normalize(self, patches):
        images = torch.as_tensor(np.asarray(patches, dtype=np.float32))
        if images.ndim != 4 or images.shape[1:] != (32, 32, len(INPUTS)):
            raise ValueError("Expected raw patches in N x 32 x 32 x 10 order")
        if not torch.isfinite(images).all():
            raise ValueError("Non-finite environmental inputs")
        low = torch.tensor(
            [
                1.90004098,
                0.910273969,
                0.00935943518,
                -9.1499939,
                3.15002441,
                0.0,
                0.0,
                1.05236137,
                0.0,
                0.0,
            ]
        )
        high = torch.tensor(
            [
                3858.301514,
                21.6507111,
                113.71228027,
                self.temperature_max,
                157.55001831,
                8.0,
                362.0,
                2.776269197,
                365.0,
                2296.0,
            ]
        )
        return ((images - low) / (high - low)).permute(0, 3, 1, 2)

    @property
    def threshold_file(self):
        return f"thresholds_FOCAL_RESNET18_55_tss_{self.suffix}.pkl"

    def load(self, directory=MODELS):
        model = ResNet18(len(species_index()))
        model.load_state_dict(
            torch.load(directory / self.checkpoint, map_location="cpu", weights_only=True)
        )
        with (directory / self.threshold_file).open("rb") as source:
            thresholds = np.asarray(pickle.load(source))
        finite = thresholds[np.isfinite(thresholds)]
        if (
            thresholds.shape != (model.resnet.fc.out_features,)
            or not len(finite)
            or not (0 <= finite.min() <= finite.max() <= 1)
        ):
            raise ValueError("Invalid species thresholds")
        return model.eval().requires_grad_(False), float(finite.mean())


TEMPORAL = Protocol("1991-2017_full_v2", 10.45001220703125)
FULL = Protocol("1991-2018_FUTURE_full", 11.13)


@torch.inference_mode()
def predict(model, images, batch_size=32, *, contiguous=True):
    # DataLoader stacked contiguous batches; the historical analysis sliced the NCHW view directly.
    scores = torch.cat(
        [
            model(batch.contiguous() if contiguous else batch).sigmoid().cpu()
            for batch in images.split(batch_size)
        ]
    )
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite model output")
    return scores.numpy()
