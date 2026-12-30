"""NW-UCLA.

The source holds one json file per sequence, e.g. a01_s01_e00_v01.json, as provided by CTR-GCN
(https://github.com/Uason-Chen/CTR-GCN):

    python preprocess/nw_ucla.py --source NW-UCLA/all_sqe

X-View trains on cameras 1 and 2 and tests on camera 3.
"""

import json
import re

import numpy as np

from common import argument_parser, find_files, write_dataset


def read_sequence(path):
    return np.array(json.loads(path.read_text())["skeletons"], dtype=np.float32).reshape(-1, 1, 20, 3)


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()

    files = find_files(args.source, "a*_s*_e*_v*.json")
    names = np.array([file.stem for file in files])
    action, view = np.array([[int(v) for v in re.match(r"a(\d+)_s\d+_e\d+_v(\d+)", name).groups()] for name in names]).T
    write_dataset(args.out, "nw_ucla", map(read_sequence, files), action, names, {"xview": view != 3})


if __name__ == "__main__":
    main()
