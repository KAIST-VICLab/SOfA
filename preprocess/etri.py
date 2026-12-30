"""ETRI-Activity3D and ETRI-Activity3D-LivingLab.

The source is searched recursively for the joint files, e.g. A001_P001_G001_C001.csv. In LivingLab, they have names
like A001_P201_G001_H120.csv and A001_P001_C0li_C0li.csv:

    python preprocess/etri.py --dataset etri_act --source ETRI-Activity3D
    python preprocess/etri.py --dataset etri_livinglab --source ETRI-Activity3D-LivingLab

X-Sub uses every third subject (P003, P006, ...) for testing.
"""

import re
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import argument_parser, find_files, write_dataset

COORDINATES = [f"joint{j}_3d{axis}" for j in range(1, 26) for axis in "XYZ"]
COLUMNS = {"frameNum", "bodyindexID", *COORDINATES}


def read_sequence(path):
    """The first two tracked people of each frame (T, 2, 25, 3)."""
    # Two files have their own name instead of frameNum in the header, and some end with empty rows
    table = pd.read_csv(path, usecols=lambda column: column in COLUMNS or column == path.stem)
    table = table.rename(columns={path.stem: "frameNum"}).dropna(subset="frameNum")
    if table.empty:
        return np.zeros((1, 2, 25, 3), dtype=np.float32)
    table = table.sort_values(["frameNum", "bodyindexID"], kind="stable")
    frame = table["frameNum"].factorize()[0]
    person = table.groupby("frameNum").cumcount().to_numpy()
    joints = table[COORDINATES].to_numpy(np.float32).reshape(-1, 25, 3)
    x = np.zeros((frame.max() + 1, 2, 25, 3), dtype=np.float32)
    x[frame[person < 2], person[person < 2]] = joints[person < 2]
    return x


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--dataset", choices=("etri_act", "etri_livinglab"), required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    files = sorted(find_files(args.source, "**/A*_P*_*.csv"), key=lambda path: path.name)
    names = np.array([path.stem for path in files])
    # One LivingLab file has the action number 0, which gives 56 instead of 55 classes
    action, subject = np.array([[int(v) for v in re.match(r"A(\d+)_P(\d+)", name).groups()] for name in names]).T
    with Pool(args.workers) as pool:
        sequences = pool.imap(read_sequence, files, chunksize=32)
        write_dataset(args.out, args.dataset, sequences, action, names, {"xsub": subject % 3 != 0})


if __name__ == "__main__":
    main()
