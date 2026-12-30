"""PKU-MMD II.

    python preprocess/pku_mmd.py --skeletons skeleton --labels label --split Split/cross_subject_v2.txt

Every action instance in the label files becomes one sequence. X-Sub follows the official split file.
"""

import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from common import argument_parser, find_files, write_dataset


def read_video(paths):
    """Labels and sequences (T, 2, 25, 3) of all action instances of one video."""
    skeleton_file, label_file = paths
    video = np.loadtxt(skeleton_file, dtype=np.float32, ndmin=2).reshape(-1, 2, 25, 3)
    instances = []
    for line in Path(label_file).read_text().splitlines():
        action, start, end = (int(v) for v in re.findall(r"\d+", line)[:3])
        x = video[max(start - 1, 0) : end]
        if len(x) == 0:
            continue
        if np.abs(x[:, 0]).sum() < 0.1 < np.abs(x[:, 1]).sum():  # the only person was tracked as the second one
            x = x[:, ::-1]
        instances.append((action, x))
    return instances


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--skeletons", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    training, _ = re.split(r"Valid\w*", Path(args.split).read_text(), maxsplit=1)
    training = set(re.findall(r"A\d+N\d+-[LMR]", training))
    files = find_files(args.skeletons, "*.txt")
    with Pool(args.workers) as pool:
        videos = pool.map(read_video, [(file, Path(args.labels) / file.name) for file in files], chunksize=8)

    names = np.array([f"{file.stem}_{i:03d}" for file, video in zip(files, videos) for i in range(len(video))])
    actions, sequences = zip(*(instance for video in videos for instance in video))
    xsub = np.array([name[:-4] in training for name in names])
    write_dataset(args.out, "pku_mmd", sequences, actions, names, {"xsub": xsub})


if __name__ == "__main__":
    main()
