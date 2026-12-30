"""SBU-Kinect-Interaction, an unseen dataset that is never used for pre-training.

The source holds the folders of the 21 pairs of subjects of the clean version of the dataset (282 sequences), e.g.
s01s02/01/001/skeleton_pos.txt:

    python preprocess/sbu_inter.py --source SBU-Kinect-Interaction/data

The protocols fold1 to fold5 are the official 5-fold cross-validation.
"""

import numpy as np

from common import argument_parser, find_files, write_dataset

TEST_PAIRS = (
    ("s01s02", "s03s04", "s05s02", "s06s04"),
    ("s02s03", "s02s07", "s03s05", "s05s03"),
    ("s01s03", "s01s07", "s07s01", "s07s03"),
    ("s02s01", "s02s06", "s03s02", "s03s06"),
    ("s04s02", "s04s03", "s04s06", "s06s02", "s06s03"),
)


def read_sequence(path):
    """Converts the normalized coordinates of the files to meters, as described in the dataset documentation."""
    x = np.genfromtxt(path, delimiter=",").reshape(-1, 91)[:, 1:].reshape(-1, 2, 15, 3)
    x = np.stack((1280 - x[..., 0] * 2560, 960 - x[..., 1] * 1920, x[..., 2] * 10000 / 7.8125), axis=-1)
    return x / 1000


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()

    files = find_files(args.source, "s*s*/*/*/skeleton_pos.txt")
    names = np.array(["_".join(file.parts[-4:-1]) for file in files])
    pairs = np.array([file.parts[-4] for file in files])
    actions = [int(file.parts[-3]) for file in files]
    folds = {f"fold{k}": ~np.isin(pairs, test) for k, test in enumerate(TEST_PAIRS, start=1)}
    write_dataset(args.out, "sbu_inter", map(read_sequence, files), actions, names, folds)


if __name__ == "__main__":
    main()
