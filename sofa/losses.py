# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0. Adapted from DINOv2 for SOfA.
import torch
import torch.distributed as dist
import torch.nn.functional as F

STUDENT_TEMPERATURE = 0.1


def _sum_over_gpus(x):
    if dist.is_initialized():
        dist.all_reduce(x)
    return x


@torch.no_grad()
def sinkhorn_knopp(logits, temperature, iterations=3):
    """Teacher distributions p^t (N, K) in which all prototypes are used equally often."""
    Q = torch.exp(logits.float() / temperature)
    N = _sum_over_gpus(torch.tensor(float(len(Q)), device=Q.device))
    K = Q.shape[1]
    Q /= _sum_over_gpus(Q.sum())
    for _ in range(iterations):
        Q /= _sum_over_gpus(Q.sum(dim=0, keepdim=True)) * K
        Q /= Q.sum(dim=1, keepdim=True) * N
    return Q * N


def cross_entropy(teacher_probs, student_logits):
    """-sum_k p^t_k log p^s_k, averaged over the tokens."""
    log_probs = F.log_softmax(student_logits.float() / STUDENT_TEMPERATURE, dim=-1)
    return -(teacher_probs * log_probs).sum(-1).mean()


def canonical_slot_loss(teacher_probs, student_logits):
    """Canonical Slot Reconstruction loss L_Cano (Eq. 5) between slots of the same view, time and slot index."""
    return cross_entropy(teacher_probs, student_logits)


def dino_loss(teacher_probs, student_logits):
    """L_DINO (Eq. 4), averaged over all pairs of a teacher view and a different student view.

    teacher_probs: one tensor per global view.
    student_logits: one tensor per view, the global views first.
    """
    losses = [
        cross_entropy(probs, logits)
        for i, probs in enumerate(teacher_probs)
        for j, logits in enumerate(student_logits)
        if i != j
    ]
    return sum(losses) / len(losses)


def koleo_loss(x, eps=1e-6):
    """KoLeo regularization: spreads the class tokens of a batch on the unit hypersphere."""
    with torch.autocast(x.device.type, enabled=False):
        x = F.normalize(x.float(), dim=-1, eps=eps)
        with torch.no_grad():
            similarity = x @ x.T
            nearest = similarity.fill_diagonal_(-1).argmax(dim=1)
        distance = F.pairwise_distance(x, x[nearest], eps=eps)
        return -torch.log(distance + eps).mean()
