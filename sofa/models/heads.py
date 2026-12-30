# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0. Adapted from DINOv2 for SOfA.
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.init import trunc_normal_


class Prototypes(nn.Module):
    """Similarity to K weight-normalized prototypes."""

    def __init__(self, dim, num_prototypes):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(num_prototypes, 1))
        self.direction = nn.Parameter(torch.empty(num_prototypes, dim))
        nn.init.kaiming_uniform_(self.direction, a=math.sqrt(5))

    def forward(self, x):
        return F.linear(x, self.scale * F.normalize(self.direction, dim=-1))


class PredictionHead(nn.Module):
    """3-layer MLP and prototype layer. Used for the canonical head h_Cano and the DINO head h_DINO."""

    def __init__(self, in_dim, hidden_dim=2048, bottleneck_dim=256, num_prototypes=65536):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                trunc_normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)
        self.prototypes = Prototypes(bottleneck_dim, num_prototypes)

    def forward(self, x):
        x = self.mlp(x)
        x = F.normalize(x, dim=-1, eps=1e-6 if x.dtype == torch.float16 else 1e-12)
        return self.prototypes(x)
