# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0. Adapted from DINOv2 for SOfA.
"""Views of the pre-training sequences and the masks of the student."""

import numpy as np
import torch

from sofa.data.augmentations import augment, extend_short_sequence, temporal_crop
from sofa.skeletons import MAX_JOINTS


def limb_mask(skeleton, num_steps, ratio):
    """Binary mask (N_t, J) over `ratio` of the patch tokens.

    Adds blocks of consecutive patches on neighboring joints of one limb until the ratio is reached.
    """
    mask = np.zeros((num_steps, skeleton.num_joints), dtype=bool)
    target = int(mask.size * ratio)
    while (missing := target - mask.sum()) > 0:
        limb = skeleton.limbs[np.random.randint(len(skeleton.limbs))]
        width = np.random.randint(1, len(limb) + 1)
        left = np.random.randint(len(limb) - width + 1)
        area = num_steps + np.random.random() * (missing - num_steps)
        height = min(max(round(area / width), 1), num_steps)
        top = np.random.randint(num_steps - height + 1)
        block = np.ix_(range(top, top + height), limb[left : left + width])
        if height * width - mask[block].sum() <= missing:
            mask[block] = True
    return mask


class ViewGenerator:
    """Two global views and several shorter local views of one sequence (T, J, 3).

    Global views: seen by the teacher without mask, and by the student with `mask_ratio` of the tokens masked.
    Local views: seen by the student only, cut from the window of a global view and masked with probability `mask_p`.
    """

    def __init__(self, patch_frames, augmentation, global_views, local_views):
        self.patch_frames = patch_frames
        self.augmentation = augmentation
        self.global_views = global_views
        self.local_views = local_views

    def _view(self, x, skeleton, frames, scale, noise, mask_ratio, window=None):
        x, window = temporal_crop(x, frames, scale, window)
        x = augment(x, skeleton, noise=noise, **self.augmentation)
        mask = limb_mask(skeleton, frames // self.patch_frames, mask_ratio)
        return (x.astype(np.float32), mask), window

    def __call__(self, x, skeleton):
        """Returns lists of (view, mask): the global views, and the local views for each number of frames."""
        x = extend_short_sequence(x)
        settings = self.global_views
        views, windows = zip(
            *(
                self._view(x, skeleton, settings["frames"], settings["scale"], noise, settings["mask_ratio"])
                for noise in settings["noise"]
            )
        )

        groups = [views]
        settings = self.local_views
        for crop in settings["crops"]:
            views = []
            for window in windows:
                for _ in range(crop["count"]):
                    masked = np.random.random() < settings["mask_p"]
                    ratio = np.random.uniform(*settings["mask_ratio"]) if masked else 0.0
                    view, _ = self._view(x, skeleton, crop["frames"], crop["scale"], settings["noise"], ratio, window)
                    views.append(view)
            groups.append(views)
        return groups


def collate_views(samples):
    """One batch for the global views and one for each length of the local views, with the joints zero-padded to J_max.

    Each batch lists view 1 of all sequences, then view 2 of all sequences, and so on.
    """
    sensors = torch.tensor([sensor for sensor, _ in samples])
    batches = []
    for group in zip(*(groups for _, groups in samples)):
        views = [sequence[v] for v in range(len(group[0])) for sequence in group]
        frames, steps = len(views[0][0]), len(views[0][1])
        x = torch.zeros(len(views), frames, MAX_JOINTS, 3)
        mask = torch.zeros(len(views), steps, MAX_JOINTS, dtype=torch.bool)
        for i, (view, view_mask) in enumerate(views):
            x[i, :, : view.shape[1]] = torch.from_numpy(view)
            mask[i, :, : view.shape[1]] = torch.from_numpy(view_mask)
        batches.append({"x": x, "sensor": sensors.repeat(len(group[0])), "mask": mask})
    return batches
