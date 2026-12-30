# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0. Adapted from DINOv2 for SOfA.
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from sofa.models import readout

READOUTS = {
    "cls": lambda w_cls, w_c: w_cls,
    "slots": lambda w_cls, w_c: w_c.flatten(1, 2).mean(1),
    "cls+slots": readout,
}


@torch.no_grad()
def extract_features(encoder, x, is_person, sensor, readout="cls+slots"):
    """Readout of the frozen encoder, summed over the people of each sequence.

    x: joint coordinates (B, M, T, J, 3). is_person: people who are present (B, M).
    """
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
        h = READOUTS[readout](*encoder(x[is_person], sensor)).float()
    return h.new_zeros(len(x), h.shape[1]).index_add_(0, is_person.nonzero()[:, 0], h)


class LinearProbes(nn.Module):
    """One linear classifier per learning rate, all trained on the same features."""

    def __init__(self, dim, num_classes, count):
        super().__init__()
        self.classifiers = nn.ModuleList(nn.Linear(dim, num_classes) for _ in range(count))
        for classifier in self.classifiers:
            nn.init.normal_(classifier.weight, std=0.01)
            nn.init.zeros_(classifier.bias)

    def forward(self, features):
        return torch.stack([classifier(features) for classifier in self.classifiers])


def train_probes(encoder, probes, loader, sensor, readout, learning_rates, iterations, device, log=print):
    """SGD with a cosine schedule. `probes` may be wrapped in DistributedDataParallel, `loader` must be endless."""
    classifiers = getattr(probes, "module", probes).classifiers
    optimizer = torch.optim.SGD(
        [{"params": c.parameters(), "lr": lr} for c, lr in zip(classifiers, learning_rates)], momentum=0.9
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations)
    for iteration, (x, is_person, labels) in zip(range(iterations), loader):
        features = extract_features(encoder, x.to(device), is_person.to(device), sensor, readout)
        logits = probes(features)
        labels = labels.to(device).expand(len(classifiers), -1)
        loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten()) * len(classifiers)  # sum over the classifiers
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if iteration % 100 == 0:
            log(f"iteration {iteration}/{iterations}  mean loss {loss.item() / len(classifiers):.3f}")


@torch.no_grad()
def evaluate_probes(encoder, probes, loader, sensor, readout, device):
    """Top-1 accuracy (%) of each classifier. `loader` holds the share of the test split of this GPU."""
    probes = getattr(probes, "module", probes)
    counts = torch.zeros(len(probes.classifiers) + 1, device=device)
    for x, is_person, labels in loader:
        predictions = probes(extract_features(encoder, x.to(device), is_person.to(device), sensor, readout)).argmax(-1)
        counts[:-1] += (predictions == labels.to(device)).sum(1)
        counts[-1] += len(labels)
    if dist.is_initialized():
        dist.all_reduce(counts)
    return (100 * counts[:-1] / counts[-1]).tolist()
