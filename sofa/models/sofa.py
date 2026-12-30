# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0. Adapted from DINOv2 for SOfA.
import copy

import torch
from torch import nn

from sofa.losses import canonical_slot_loss, dino_loss, koleo_loss, sinkhorn_knopp
from sofa.models.encoder import SOfAEncoder
from sofa.models.heads import PredictionHead


class SOfANetwork(nn.Module):
    """Student f_theta or teacher f_phi: encoder g, canonical head h_Cano and DINO head h_DINO."""

    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = SOfAEncoder(**encoder)
        self.canonical_head = PredictionHead(self.encoder.embed_dim, **head)
        self.dino_head = PredictionHead(self.encoder.embed_dim, **head)

    def forward(self, global_views, local_views=(), masked=False):
        """`global_views` is one batch of collate_views, `local_views` a list with one batch for each view length.

        Returns the class tokens of the global views, y_cls of all views and Y_c of the global views.
        """
        mask = global_views["mask"] if masked else None
        w_cls, w_c = self.encoder(global_views["x"], global_views["sensor"], mask=mask)
        w_local = [self.encoder(views["x"], views["sensor"], mask=views["mask"])[0] for views in local_views]
        return w_cls, self.dino_head(torch.cat((w_cls, *w_local))), self.canonical_head(w_c.flatten(0, 2))


class SOfA(nn.Module):
    """Teacher-student distillation with L_total = L_Cano + lambda * L_DINO (Eq. 6) and KoLeo regularization."""

    def __init__(self, encoder, head, dino_weight=1.0, koleo_weight=0.1):
        super().__init__()
        self.student = SOfANetwork(encoder, head)
        self.teacher = copy.deepcopy(self.student).requires_grad_(False)
        self.dino_weight = dino_weight
        self.koleo_weight = koleo_weight

    def forward(self, global_views, local_views, teacher_temperature, student=None):
        """`student` is the DistributedDataParallel wrapper of `self.student` in multi-GPU training."""
        batch_size = len(global_views["x"]) // 2
        with torch.no_grad():
            _, y_cls, y_c = self.teacher(global_views)
            p_cls = sinkhorn_knopp(y_cls, teacher_temperature).split(batch_size)
            p_c = sinkhorn_knopp(y_c, teacher_temperature)

        w_cls, y_cls, y_c = (student or self.student)(global_views, local_views, masked=True)
        losses = {
            "loss_cano": canonical_slot_loss(p_c, y_c),
            "loss_dino": dino_loss(p_cls, y_cls.split(batch_size)),
            "loss_koleo": sum(koleo_loss(view) for view in w_cls.split(batch_size)),
        }
        total = losses["loss_cano"] + self.dino_weight * losses["loss_dino"] + self.koleo_weight * losses["loss_koleo"]
        return total, losses

    @torch.no_grad()
    def update_teacher(self, momentum):
        """phi <- tau * phi + (1 - tau) * theta"""
        for teacher, student in zip(self.teacher.parameters(), self.student.parameters()):
            teacher.lerp_(student, 1 - momentum)
