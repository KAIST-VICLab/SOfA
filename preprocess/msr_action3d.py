"""MSR-Action3D (MSRAction3DSkeletonReal3D).

    python preprocess/msr_action3d.py --source MSRAction3DSkeletonReal3D

X-Sub trains on subjects 1, 3, 5, 7, 9 and tests on subjects 2, 4, 6, 8, 10.
"""

import re

import numpy as np

from common import NUM_FRAMES, argument_parser, find_files, write_dataset

# Position of each joint of sofa.skeletons.KINECT_V1 in the raw files
JOINT_ORDER = [6, 3, 2, 19, 0, 7, 9, 11, 1, 8, 10, 12, 4, 13, 15, 17, 5, 14, 16, 18]


def read_sequence(path):
    values = np.array(path.read_text().split(), dtype=np.float32)
    if len(values) == 0:
        return np.zeros((1, 1, 20, 3), dtype=np.float32)
    return values.reshape(-1, 1, 20, 4)[:NUM_FRAMES, :, JOINT_ORDER, :3]  # one long file ends with empty frames


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()

    files = find_files(args.source, "a*_s*_e*_skeleton3D.txt")
    names = np.array([file.stem for file in files])
    action, subject = np.array([[int(v) for v in re.match(r"a(\d+)_s(\d+)", name).groups()] for name in names]).T
    write_dataset(args.out, "msr_action3d", map(read_sequence, files), action, names, {"xsub": subject % 2 == 1})


if __name__ == "__main__":
    main()
