from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from sofa.data.augmentations import augment, temporal_center_crop, temporal_crop
from sofa.skeletons import SENSOR_INDEX, SENSOR_OF_DATASET, SKELETONS


class SkeletonData:
    """One preprocessed dataset, see preprocess/common.py."""

    def __init__(self, root, name):
        folder = Path(root) / name
        self.name = name
        self.sensor = SENSOR_OF_DATASET[name]
        self.file = folder / "sequences.npy"
        with np.load(folder / "annotations.npz") as annotations:
            self.annotations = dict(annotations)
        self.labels = self.annotations["labels"]
        self.valid = self.annotations["valid"]
        self.pretraining = self.annotations["pretraining"]  # sequences of the pre-training corpus

    def sequence(self, i):
        """Joint coordinates (T, M, J, 3). The file is mapped anew each time, so that workers never copy the array."""
        return np.array(np.load(self.file, mmap_mode="r")[i])

    def split(self, protocol, train):
        """Indices of the training or test sequences. Sequences seen in pre-training are removed from the test split."""
        is_train = self.annotations[f"train_{protocol}"]
        return np.flatnonzero(self.valid & (is_train if train else ~is_train & ~self.pretraining))


class PretrainingCorpus(Dataset):
    """Training sequences of the pre-training datasets, without labels. Returns the views of one random person."""

    def __init__(self, root, datasets, views):
        self.datasets = [SkeletonData(root, name) for name in datasets]
        self.index = [np.flatnonzero(data.valid & data.pretraining) for data in self.datasets]
        self.starts = np.cumsum([0] + [len(index) for index in self.index])
        for data, index in zip(self.datasets, self.index):
            if len(index) == 0:
                raise ValueError(f"{data.name} is not part of the pre-training corpus")
        self.views = views

    def __len__(self):
        return int(self.starts[-1])

    def __getitem__(self, i):
        d = int(np.searchsorted(self.starts, i, side="right")) - 1
        data = self.datasets[d]
        sequence = data.sequence(self.index[d][i - self.starts[d]])

        people = np.flatnonzero(np.abs(sequence).sum(axis=(0, 2, 3)) > 1e-5)
        x = sequence[:, np.random.choice(people)]
        x = x[np.abs(x).sum(axis=(1, 2)) > 1e-5]

        # The person is centered on the hips in the first frame, missing joints stay at zero
        left, right = SKELETONS[data.sensor].hips
        x = np.where(np.abs(x).sum(axis=-1, keepdims=True) > 1e-6, x - (x[0, left] + x[0, right]) / 2, 0)
        return SENSOR_INDEX[data.sensor], self.views(x, SKELETONS[data.sensor])


class ActionDataset(Dataset):
    """Labeled sequences of one split for downstream evaluation. Keeps both people."""

    def __init__(self, root, name, protocol, train, frames=64):
        self.data = SkeletonData(root, name)
        self.index = self.data.split(protocol, train)
        self.train = train
        self.frames = frames
        self.num_classes = int(self.data.labels.max()) + 1

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        """Returns the coordinates (M, T, J, 3), the mask of the people who are present (M,) and the label."""
        x = self.data.sequence(self.index[i])
        is_person = np.abs(x).sum(axis=(0, 2, 3)) > 1e-5
        x = x[np.abs(x).sum(axis=(1, 2, 3)) > 1e-5]
        if self.train:
            x, _ = temporal_crop(x, self.frames, scale=(0.5, 1.0))
            x = augment(x, SKELETONS[self.data.sensor], noise=(0.01, 0.5))
        else:
            x = temporal_center_crop(x, self.frames)
        return x.swapaxes(0, 1).astype(np.float32), is_person, int(self.data.labels[self.index[i]])
