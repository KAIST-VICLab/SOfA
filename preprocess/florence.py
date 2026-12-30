"""Florence 3D Actions, an unseen dataset that is never used for pre-training.

    python preprocess/florence.py --source Florence_3d_actions/Florence_dataset_WorldCoordinates.txt

The protocols fold1 to fold10 are leave-one-actor-out cross-validation.
"""

import numpy as np

from common import argument_parser, write_dataset


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()

    rows = np.loadtxt(args.source, dtype=np.float32)  # video, actor, action and 15 joints in millimeters
    videos, first = np.unique(rows[:, 0], return_index=True)
    sequences = (rows[rows[:, 0] == video, 3:].reshape(-1, 1, 15, 3) / 1000 for video in videos)
    actors, actions = rows[first, 1].astype(int), rows[first, 2].astype(int)
    names = np.array([f"video{int(video):03d}" for video in videos])
    folds = {f"fold{actor}": actors != actor for actor in np.unique(actors)}
    write_dataset(args.out, "florence", sequences, actions, names, folds)


if __name__ == "__main__":
    main()
