"""Probabilistic neural multi-trajectory predictor; not an action-conditioned model yet."""
import math

import torch
from torch import nn


class PedestrianPredictor(nn.Module):
    def __init__(self, history=20, horizon=30, modes=4):
        super().__init__()
        if history < 2 or horizon < 1 or modes < 1:
            raise ValueError("Invalid model dimensions")
        self.history, self.horizon, self.modes = history, horizon, modes
        self.network = nn.Sequential(nn.Flatten(), nn.Linear(history * 2, 128), nn.Tanh(),
                                     nn.Linear(128, 128), nn.Tanh(),
                                     nn.Linear(128, modes * horizon * 2 + 2 * modes))

    def forward(self, history):
        relative = history - history[:, -1:, :]
        raw = self.network(relative)
        size = self.modes * self.horizon * 2
        means = raw[:, :size].reshape(-1, self.modes, self.horizon, 2)
        means = means + history[:, None, -1:, :]
        logits = raw[:, size:size + self.modes]
        # One isotropic scale per trajectory mode, in meters; bounded for stability.
        scales = raw[:, size + self.modes:].clamp(-3, 1.6).exp()
        return means, logits, scales


def mixture_nll(means, logits, scales, target):
    error = (target[:, None] - means) / scales[:, :, None, None]
    log_prob = (-0.5 * error.square() - scales[:, :, None, None].log()
                - 0.5 * math.log(2 * math.pi)).sum(dim=(-1, -2))
    return -torch.logsumexp(logits.log_softmax(-1) + log_prob, dim=-1).mean()


def displacement_metrics(means, logits, target):
    """Top-1 is deployable selection; minimum-over-modes is explicitly oracle scoring."""
    distances = (means - target[:, None]).norm(dim=-1)
    top = logits.argmax(-1)
    rows = torch.arange(len(target), device=target.device)
    ade = distances.mean(-1)
    fde = distances[:, :, -1]
    return {"top1_ade_m": ade[rows, top].mean().item(),
            "top1_fde_m": fde[rows, top].mean().item(),
            "oracle_minade_m": ade.min(-1).values.mean().item(),
            "oracle_minfde_m": fde.min(-1).values.mean().item()}
