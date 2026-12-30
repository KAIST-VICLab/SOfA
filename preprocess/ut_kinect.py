"""UT-Kinect (UTKinect-Action3D).

The source holds actionLabel.txt and the folder joints/:

    python preprocess/ut_kinect.py --source UTKinect-Action3D

X-Sub trains on subjects 1 to 5 and tests on subjects 6 to 10.
"""

import re
from pathlib import Path

import numpy as np

from common import argument_parser, write_dataset


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()

    source = Path(args.source)
    sequences, actions, subjects, names = [], [], [], []
    for line in (source / "actionLabel.txt").read_text().split("\n"):
        key, *frames = line.replace(":", " ").split() or [""]
        if re.fullmatch(r"s\d+_e\d+", key):
            video = key
            rows = np.loadtxt(source / "joints" / f"joints_{video}.txt", dtype=np.float32)
        elif frames and "NaN" not in frames:  # one action has no frame numbers
            start, end = map(int, frames)
            x = rows[(rows[:, 0] >= start) & (rows[:, 0] <= end), 1:]
            sequences.append(x.reshape(-1, 1, 20, 3))
            actions.append(key)
            subjects.append(int(video[1:3]))
            names.append(f"{video}_{key}")

    write_dataset(args.out, "ut_kinect", sequences, actions, np.array(names), {"xsub": np.array(subjects) <= 5})


if __name__ == "__main__":
    main()
