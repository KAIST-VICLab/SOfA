# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0. Adapted from DINOv2 for SOfA.
import math

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import Sampler


class InfiniteSampler(Sampler):
    """Endless stream of shuffled indices, split between the GPUs."""

    def __init__(self, size, seed, rank, world_size):
        self.size, self.seed, self.rank, self.world_size = size, seed, rank, world_size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed)
        stop = self.size - self.size % self.world_size
        while True:
            yield from torch.randperm(self.size, generator=generator)[self.rank : stop : self.world_size].tolist()


def cosine_schedule(start, end, steps):
    return end + (start - end) * (1 + np.cos(np.pi * np.arange(steps) / steps)) / 2


def build_schedules(cfg):
    """Learning rate, weight decay, teacher momentum and teacher temperature for every iteration."""
    epoch = cfg.optim.iterations_per_epoch
    steps = cfg.optim.epochs * epoch
    warmup = cfg.optim.warmup_epochs * epoch
    if warmup > steps:
        raise ValueError("optim.warmup_epochs is larger than optim.epochs")
    lr = cfg.optim.base_lr * math.sqrt(cfg.optim.batch_size / 1024)
    temperature = np.linspace(*cfg.teacher.temperature, cfg.teacher.temperature_warmup_epochs * epoch)[:steps]
    schedules = {
        "lr": np.concatenate((np.linspace(0, lr, warmup), cosine_schedule(lr, cfg.optim.min_lr, steps - warmup))),
        "weight_decay": cosine_schedule(*cfg.optim.weight_decay, steps),
        "momentum": cosine_schedule(*cfg.teacher.momentum, steps),
        "temperature": np.pad(temperature, (0, steps - len(temperature)), mode="edge"),
    }
    return {name: values.tolist() for name, values in schedules.items()}


def build_optimizer(network, patch_embed_lr_scale):
    """AdamW without weight decay for biases and normalization layers."""
    groups = {}
    for name, parameter in network.named_parameters():
        key = (
            patch_embed_lr_scale if "patch_embed" in name else 1.0,
            0.0 if name.endswith("bias") or "norm" in name else 1.0,
            "prototypes" in name,
        )
        groups.setdefault(key, []).append(parameter)
    return torch.optim.AdamW(
        {"params": parameters, "lr_scale": lr_scale, "weight_decay_scale": wd_scale, "is_prototype": is_prototype}
        for (lr_scale, wd_scale, is_prototype), parameters in groups.items()
    )


def set_hyperparameters(optimizer, lr, weight_decay, freeze_prototypes):
    for group in optimizer.param_groups:
        group["lr"] = 0.0 if group["is_prototype"] and freeze_prototypes else lr * group["lr_scale"]
        group["weight_decay"] = weight_decay * group["weight_decay_scale"]


def train_step(model, student, views, optimizer, scaler, temperature, momentum, clip_grad, precision):
    """One update of the student and of the teacher. Returns the losses."""
    device = next(model.parameters()).device
    global_views, *local_views = (
        {key: value.to(device, non_blocking=True) for key, value in batch.items()} for batch in views
    )

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
    with torch.autocast(device.type, dtype=dtype, enabled=precision != "fp32"):
        loss, losses = model(global_views, local_views, temperature, student)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"The loss is {loss.item()}")

    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    for module in model.student.children():  # the encoder and each head separately
        clip_grad_norm_(module.parameters(), clip_grad)
    scaler.step(optimizer)
    scaler.update()
    model.update_teacher(momentum)
    return {"loss": loss.detach(), **{name: value.detach() for name, value in losses.items()}}
