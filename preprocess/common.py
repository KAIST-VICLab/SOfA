"""Shared steps of the preprocessing scripts.

Every script writes the folder <out>/<dataset>/ with

    sequences.npy      joint coordinates in meters, float32 (N, T, M, J, 3): T = 300 frames, M people, zero-padded
    annotations.npz    one entry per sequence (N,)
        labels, names
        valid              False for empty sequences and for sequences with NaN, Inf or outliers
        pretraining        True for the sequences of the pre-training corpus
        train_<protocol>   True for the training split of an evaluation protocol
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sofa.skeletons import SENSOR_OF_DATASET, SKELETONS

NUM_FRAMES = 300
MAX_COORDINATE = 6.0  # meters from the origin
UNSEEN_DATASETS = ("sbu_inter", "florence")


def argument_parser(description):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data", help="root of the preprocessed datasets")
    return parser


def find_files(source, pattern):
    """The files below the folder `source` that match `pattern`, in sorted order."""
    files = sorted(Path(source).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files {pattern} in {source}")
    return files


def normalize(x, skeleton):
    """Moves the origin to the midpoint of the hips of the main actor in the first frame.

    Missing joints stay zero, and NaN stays NaN. A sequence without a person in the first frame is not moved
    (22 sequences of PKU-MMD and 1 of MSR-Action3D, which are part of the statistics in Table 21).
    """
    left, right = skeleton.hips
    origin = (x[0, 0, left] + x[0, 0, right]) / 2
    return np.where(np.abs(x).sum(axis=-1, keepdims=True) <= 1e-6, 0, x - origin)


def crop_or_pad(x):
    """Center crop or zero-padding to 300 frames."""
    start = max(len(x) - NUM_FRAMES, 0) // 2
    x = x[start : start + NUM_FRAMES]
    return np.concatenate((x, np.zeros((NUM_FRAMES - len(x), *x.shape[1:]), x.dtype)))


def is_valid(x):
    return bool(np.isfinite(x).all() and np.abs(x).sum() > 1e-5 and np.abs(x).max() <= MAX_COORDINATE)


def write_dataset(out, dataset, sequences, labels, names, train, pretraining=None):
    """
    sequences: iterable over the raw sequences (T, M, J, 3) in meters.
    train: training mask of each evaluation protocol.
    pretraining: mask of the pre-training corpus. By default, the sequences that all protocols use for training,
        and none for the unseen datasets.
    """
    if pretraining is None:
        pretraining = np.logical_and.reduce(list(train.values()))
        if dataset in UNSEEN_DATASETS:
            pretraining = np.zeros_like(pretraining)

    folder = Path(out) / dataset
    folder.mkdir(parents=True, exist_ok=True)
    skeleton = SKELETONS[SENSOR_OF_DATASET[dataset]]
    valid = np.zeros(len(names), dtype=bool)
    array = None
    for i, x in zip(range(len(names)), sequences, strict=True):
        x = normalize(crop_or_pad(np.asarray(x, dtype=np.float32)), skeleton)
        if array is None:
            array = np.lib.format.open_memmap(
                folder / "sequences.npy", mode="w+", dtype=np.float32, shape=(len(names), *x.shape)
            )
        valid[i] = is_valid(x)
        if valid[i]:
            array[i] = x
    array.flush()

    labels = np.unique(labels, return_inverse=True)[1]
    masks = {f"train_{protocol}": np.asarray(mask) for protocol, mask in train.items()}
    np.savez(folder / "annotations.npz", labels=labels, names=names, valid=valid, pretraining=pretraining, **masks)

    print(
        f"{dataset}: {len(names)} sequences, {valid.sum()} valid, {labels.max() + 1} classes, "
        f"{(valid & pretraining).sum()} in the pre-training corpus"
    )
    for protocol, mask in train.items():
        print(f"  {protocol}: {(valid & mask).sum()} train, {(valid & ~mask & ~pretraining).sum()} test")
