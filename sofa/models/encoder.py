# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0. Adapted from DINOv2 for SOfA.
from pathlib import Path

import torch
from torch import nn
from torch.nn.init import trunc_normal_
from torch.utils.checkpoint import checkpoint

from sofa.models.layers import Block, TemporalRoPE
from sofa.skeletons import SENSOR_INDEX, SKELETONS

JOINT_TEXT_FILE = Path(__file__).parent / "joint_text_embeddings.pt"


class SemanticJointEmbedding(nn.Module):
    """Semantic Joint Embedding (SJE): text features of the joint names, projected to the token dimension.

    `joint_text` holds the T5 features of all sensors in `sofa.skeletons`, zero-padded to J_max joints.
    """

    def __init__(self, dim):
        super().__init__()
        joint_text = torch.load(JOINT_TEXT_FILE, map_location="cpu", weights_only=True)
        self.register_buffer("joint_text", joint_text, persistent=False)  # (sensors, J_max, 768)
        self.projection = nn.Linear(joint_text.shape[-1], dim)

    def forward(self, joint_text):
        return self.projection(joint_text.to(self.projection.weight.dtype))


class SOfAEncoder(nn.Module):
    """Encoder g: a ViT that fills Canonical Joint Slots (CJS) from the joints of any sensor."""

    def __init__(
        self, embed_dim=256, depth=8, num_heads=8, mlp_ratio=4.0, patch_frames=8, num_slots=5, num_registers=4
    ):
        super().__init__()
        self.config = {
            "embed_dim": embed_dim,
            "depth": depth,
            "num_heads": num_heads,
            "mlp_ratio": mlp_ratio,
            "patch_frames": patch_frames,
            "num_slots": num_slots,
            "num_registers": num_registers,
        }
        self.embed_dim = embed_dim
        self.patch_frames = patch_frames

        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=(patch_frames, 1), stride=(patch_frames, 1))
        self.semantic_joint_embedding = SemanticJointEmbedding(embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.register_tokens = nn.Parameter(torch.zeros(1, num_registers, embed_dim))
        self.canonical_joint_slots = nn.Parameter(torch.zeros(1, num_slots, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        self.register_buffer("num_joints", torch.tensor([s.num_joints for s in SKELETONS.values()]), persistent=False)

        self.rope = TemporalRoPE(embed_dim // num_heads)
        self.blocks = nn.ModuleList(Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth))
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.activation_checkpointing = False  # True saves memory in pre-training
        self.init_weights()

    def init_weights(self):
        nn.init.normal_(self.canonical_joint_slots, std=0.02)
        nn.init.normal_(self.cls_token, std=1e-6)
        nn.init.normal_(self.register_tokens, std=1e-6)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def _joint_text(self, sensor, joint_text, B, J):
        """Text features (B or 1, J, 768) and the mask of the joints that are not padding (B, J), or None."""
        if joint_text is not None:
            return joint_text.expand(1, J, -1), None
        if isinstance(sensor, str):
            sensor = torch.full((B,), SENSOR_INDEX[sensor], device=self.num_joints.device)
        is_joint = torch.arange(J, device=sensor.device) < self.num_joints[sensor, None]
        return self.semantic_joint_embedding.joint_text[sensor, :J], None if is_joint.all() else is_joint

    def forward(self, x, sensor=None, joint_text=None, mask=None):
        """
        x: joint coordinates in meters (B, T, J, 3). J may include zero-padded joints.
        sensor: name of the sensor, or one sensor index per sequence (B,).
        joint_text: T5 features of the joint names (J, 768), for a layout that is not in `sofa.skeletons`.
        mask: patch tokens to replace by the mask token (B, T / P_T, J).

        Returns the class token w_cls (B, D) and the canonical slots W_c (B, T / P_T, J_c, D).
        """
        B, T, J, _ = x.shape
        N_t = T // self.patch_frames
        joint_text, is_joint = self._joint_text(sensor, joint_text, B, J)

        # Condition tokens Z_p, in the order (time, joint)
        z_p = self.patch_embed(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        if mask is not None:
            z_p = torch.where(mask.unsqueeze(-1), self.mask_token.to(z_p.dtype), z_p)
        z_p = z_p + self.semantic_joint_embedding(joint_text).unsqueeze(1)

        # Canonical tokens Z_c: the slots repeated along the time axis
        z_c = self.canonical_joint_slots.unsqueeze(1).expand(B, N_t, -1, -1)
        J_c = z_c.shape[2]
        z_global = torch.cat((self.cls_token, self.register_tokens), dim=1).expand(B, -1, -1)
        z = torch.cat((z_global, z_c.flatten(1, 2), z_p.flatten(1, 2)), dim=1)

        # The class and register tokens stay at time 0, where the rotation is the identity
        N_g, N_c = z_global.shape[1], N_t * J_c
        time = torch.arange(N_t, device=x.device)
        time = torch.cat((time.new_zeros(N_g), time.repeat_interleave(J_c), time.repeat_interleave(J)))
        rope = self.rope(time)

        attn_mask = None
        if is_joint is not None:
            attn_mask = torch.cat((is_joint.new_ones(B, N_g + N_c), is_joint.repeat(1, N_t)), dim=1)[:, None, None]

        for block in self.blocks:
            if self.activation_checkpointing:
                z = checkpoint(block, z, rope, attn_mask, use_reentrant=False)
            else:
                z = block(z, rope, attn_mask)
        w = self.norm(z)
        return w[:, 0], w[:, N_g : N_g + N_c].unflatten(1, (N_t, -1))


def readout(w_cls, w_c):
    """Class token concatenated with the mean of all canonical tokens (Eq. 8)."""
    return torch.cat((w_cls, w_c.flatten(1, 2).mean(1)), dim=-1)


def load_encoder(path):
    """Load a released encoder, or one exported by scripts/pretrain.py."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    encoder = SOfAEncoder(**checkpoint["config"])
    encoder.load_state_dict(checkpoint["encoder"])
    return encoder.eval()
