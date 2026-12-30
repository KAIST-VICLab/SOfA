"""NTU RGB+D 60 and NTU RGB+D 120.

Run the preprocessing of CTR-GCN (https://github.com/Uason-Chen/CTR-GCN) first. The inputs are its cross-subject file
(x_train, y_train, x_test, y_test) and its list of sequence names:

    python preprocess/ntu.py --dataset ntu120 --npz NTU120_CSub.npz --names ntu120/statistics/skes_available_name.txt
    python preprocess/ntu.py --dataset ntu60 --npz NTU60_CS.npz --names ntu/statistics/skes_available_name.txt

NTU-120 contains all sequences of NTU-60. Only sequences that are training data in both NTU-120 protocols
(X-Sub and X-Set) belong to the pre-training corpus. The same sequences are marked in NTU-60, which removes them
from the X-View test split (X-View*).
"""

import re

import numpy as np

from common import argument_parser, write_dataset

# fmt: off
TRAIN_SUBJECTS = (
    1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38,  # NTU-60 and NTU-120
    45, 46, 47, 49, 50, 52, 53, 54, 55, 56, 57, 58, 59, 70, 74, 78, 80, 81, 82, 83, 84, 85, 86, 89, 91, 92, 93, 94,
    95, 97, 98, 100, 103,
)
# fmt: on


def read_sequence(x):
    """Sequence (T, 2, 25, 3). The NTU-120 script of CTR-GCN stores a single person twice, which is undone here."""
    x = x.reshape(-1, 2, 25, 3)
    if np.array_equal(x[:, 0], x[:, 1]):
        x[:, 1] = 0
    return x


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--dataset", choices=("ntu60", "ntu120"), required=True)
    parser.add_argument("--npz", required=True)
    parser.add_argument("--names", required=True)
    args = parser.parse_args()

    names = np.loadtxt(args.names, dtype=str)
    ids = np.array([[int(v) for v in re.fullmatch(r"S(\d+)C(\d+)P(\d+)R(\d+)A(\d+)", name).groups()] for name in names])
    xsub = np.isin(ids[:, 2], TRAIN_SUBJECTS)
    # Rows of the npz file: training subjects before test subjects, and grouped by subject
    order = np.lexsort((ids[:, 2], ~xsub))
    names, ids, xsub = names[order], ids[order], xsub[order]
    setup, camera, _, _, action = ids.T

    file = np.load(args.npz)
    labels = np.concatenate((file["y_train"].argmax(1), file["y_test"].argmax(1)))
    if len(file["y_train"]) != xsub.sum() or not np.array_equal(labels, action - 1):
        raise ValueError("The npz file does not match the list of sequence names")

    xset = setup % 2 == 0
    second = {"ntu60": {"xview": camera != 1}, "ntu120": {"xset": xset}}[args.dataset]
    sequences = (read_sequence(x) for split in ("x_train", "x_test") for x in file[split])
    write_dataset(args.out, args.dataset, sequences, labels, names, {"xsub": xsub, **second}, pretraining=xsub & xset)


if __name__ == "__main__":
    main()
