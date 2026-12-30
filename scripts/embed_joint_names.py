"""T5 features of the joint names in sofa/skeletons.py. The result is already part of the repository.

python scripts/embed_joint_names.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sofa.models import JointTextEncoder
from sofa.models.encoder import JOINT_TEXT_FILE
from sofa.skeletons import MAX_JOINTS, SKELETONS


def main():
    encode = JointTextEncoder()
    features = torch.zeros(len(SKELETONS), MAX_JOINTS, encode.model.config.d_model)
    for row, skeleton in zip(features, SKELETONS.values()):
        row[: skeleton.num_joints] = encode(skeleton.joint_names)
    torch.save(features, JOINT_TEXT_FILE)
    print(f"{JOINT_TEXT_FILE}: {tuple(features.shape)}")


if __name__ == "__main__":
    main()
