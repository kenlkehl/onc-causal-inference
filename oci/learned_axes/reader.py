"""Encode histories with training targets from repeated factual contrasts."""

import torch
from torch import nn

from oci.note_learning.full_text import FullReader


class PredictDirections(nn.Module):
    """Only the text reader is needed for transfer."""

    def __init__(self, config, directions):
        super().__init__()
        if directions < 1:
            raise ValueError("invalid number of targets")
        self.reader = FullReader(config)
        self.head = nn.Sequential(
            nn.Dropout(config.drop), nn.Linear(config.width, directions, bias=False)
        )
        nn.init.normal_(self.head[-1].weight, std=0.004)

    def forward(self, pack, limit=None):
        return self.head(self.reader(pack, limit)).float()


def loss(pred, target):
    """Compare every pair of patients in one population, normalized by pairs."""
    if pred.ndim != 2 or len(pred) < 2 or pred.shape != target.shape:
        raise ValueError("expected two or more aligned patients")
    x = pred - pred.mean(0)
    y = target - target.mean(0)
    return (x * (x - 2 * y)).sum(0) / (len(x) - 1)


def held_risk(output, target, cohort):
    if cohort.ndim != 1 or len(cohort) != len(output):
        raise ValueError("unknown populations")
    s = output.new_zeros(output.shape[1])
    for c in torch.unique(cohort):
        sel = cohort == c
        x = output[sel]
        s += len(x) * loss(x, target[sel])
    return s / len(output)
