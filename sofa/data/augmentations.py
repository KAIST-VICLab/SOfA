"""Temporal sampling and augmentation of skeleton sequences with shape (T, J, 3) or (T, M, J, 3)."""

import math
from functools import cache

import numpy as np
import torch
import torch.nn.functional as F


def _interpolate(x, frames):
    shape = x.shape[1:]
    x = torch.from_numpy(x.reshape(len(x), -1)).float().T[None]
    x = F.interpolate(x, size=frames, mode="linear", align_corners=False)
    return x[0].T.numpy().reshape(frames, *shape)


def temporal_crop(x, frames, scale, window=None):
    """Random window that covers a fraction `scale` of the sequence, resampled to `frames` frames.

    `window` restricts the crop to a part of the sequence. Returns the crop and the window it spans.
    """
    start, stop = window or (0, len(x))
    length = stop - start
    size = min(max(int(length * np.random.uniform(*scale)), min(frames, 16)), length)
    start += np.random.randint(length - size + 1)

    if size < frames:
        index = np.arange(size)
    elif size < 2 * frames:  # skip single frames at random positions
        skipped = np.zeros(frames + 1, dtype=int)
        skipped[np.random.choice(frames + 1, size - frames, replace=False)] = 1
        index = np.arange(frames) + np.cumsum(skipped)[:-1]
    else:  # one random frame in each of `frames` equal segments
        edges = np.arange(frames + 1) * size // frames
        index = edges[:-1] + np.random.randint(np.diff(edges))

    index += start
    crop = x[index]
    return crop if size >= frames else _interpolate(crop, frames), (int(index[0]), int(index[-1]) + 1)


def temporal_center_crop(x, frames, scale=0.95):
    """Deterministic counterpart of `temporal_crop` for testing."""
    length = len(x)
    size = min(max(int(length * scale), frames), length)
    index = np.arange(size) if size < frames else np.arange(frames) * size // frames
    index = np.minimum(index + int((1 - scale) * length / 2), length - 1)
    return x[index] if size >= frames else _interpolate(x[index], frames)


def extend_short_sequence(x, min_frames=16, frames=150):
    """Plays a sequence with fewer than `min_frames` frames forward and backward."""
    if len(x) >= min_frames:
        return x
    parts = [x]
    while sum(map(len, parts)) < frames:
        parts.append(parts[-1][::-1])
    return np.concatenate(parts)


def spatial_flip(x, skeleton):
    """Mirrors the body: exchanges the left and right joints and negates the x-axis."""
    return x[..., skeleton.mirror, :] * np.array([-1, 1, 1], dtype=x.dtype)


@cache
def _kinematic_chains(skeleton):
    """Matrix (J, J) that sums the bones between the root and each joint, the parent of each joint, and the root."""
    chains = np.zeros((skeleton.num_joints, skeleton.num_joints), dtype=np.float32)
    for joint in range(skeleton.num_joints):
        ancestor = joint
        while skeleton.parents[ancestor] != -1:
            chains[joint, ancestor] = 1
            ancestor = skeleton.parents[ancestor]
    root = skeleton.parents.index(-1)
    return chains, np.array([root if parent == -1 else parent for parent in skeleton.parents]), root


def random_scaling(x, skeleton, scale_range=(0.85, 1.15)):
    """Scales the bones of the torso, the arms and the legs by separate factors for each person."""
    chains, parents, root = _kinematic_chains(skeleton)
    torso, left_arm, right_arm, left_leg, right_leg = skeleton.limbs
    scale = np.empty(x.shape[1:-1] + (1,), dtype=x.dtype)
    for limb in (torso, left_arm + right_arm, left_leg + right_leg):
        scale[..., limb, :] = np.random.uniform(*scale_range, size=x.shape[1:-2] + (1, 1))
    bones = x - x[..., parents, :]
    return x[..., [root], :] + chains @ (bones * scale)


def random_rotation(x, max_tilt=0.3, max_yaw=math.pi):
    """Rotates about the vertical y-axis by up to `max_yaw` and about the x- and z-axis by up to `max_tilt`."""
    a, b, c = np.random.uniform(-1, 1, size=3) * (max_tilt, max_yaw, max_tilt)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return x @ (rz @ ry @ rx).T.astype(x.dtype)


def axis_dropout(x):
    """Sets one random coordinate axis to zero."""
    x = x.copy()
    x[..., np.random.randint(3)] = 0
    return x


def augment(x, skeleton, p=0.5, axis_dropout_p=0.0, noise=(0.0, 0.0)):
    """Spatial flip, scaling and rotation with probability `p`, Gaussian jitter and axis dropout.

    noise: standard deviation in meters and probability of the jitter.
    """
    if np.random.random() < p:
        x = spatial_flip(x, skeleton)
    if np.random.random() < p:
        x = random_scaling(x, skeleton)
    if np.random.random() < p:
        x = random_rotation(x)
    if np.random.random() < noise[1]:
        x = x + np.random.normal(0, noise[0], x.shape).astype(x.dtype)
    if np.random.random() < axis_dropout_p:
        x = axis_dropout(x)
    return x
