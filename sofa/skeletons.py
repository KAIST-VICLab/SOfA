"""Skeleton layouts of the sensors. All indices follow the joint order of the preprocessed data."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Skeleton:
    joint_names: tuple  # n_j in the prompt d_j (Sec. 3.2)
    parents: tuple  # parent of each joint, -1 for the root
    limbs: tuple  # torso, left arm, right arm, left leg, right leg

    @property
    def num_joints(self):
        return len(self.joint_names)

    @property
    def hips(self):
        """Left and right hip."""
        return self.limbs[3][0], self.limbs[4][0]

    @property
    def mirror(self):
        """Joint order after exchanging the left and the right side of the body."""
        order = list(range(self.num_joints))
        _, left_arm, right_arm, left_leg, right_leg = self.limbs
        for left, right in zip(left_arm + left_leg, right_arm + right_leg):
            order[left], order[right] = right, left
        return order


KINECT_V2 = Skeleton(
    joint_names=(
        "base of the spine, located at the center of the hips",
        "middle of the spine, representing the torso center",
        "neck, connecting the head and the upper body",
        "head, located at the top of the body",
        "left shoulder",
        "left elbow, connecting the upper arm and forearm",
        "left wrist, connecting the forearm and the hand",
        "left hand palm, located at the extremity of the arm",
        "right shoulder",
        "right elbow, connecting the upper arm and forearm",
        "right wrist, connecting the forearm and the hand",
        "right hand palm, located at the extremity of the arm",
        "left hip, connecting the leg to the pelvis",
        "left knee, connecting the thigh and the lower leg",
        "left ankle, connecting the lower leg and the foot",
        "left foot, supporting the body on the ground",
        "right hip, connecting the leg to the pelvis",
        "right knee, connecting the thigh and the lower leg",
        "right ankle, connecting the lower leg and the foot",
        "right foot, supporting the body on the ground",
        "upper spine, located between the shoulders",
        "tip of the left hand fingers",
        "left thumb",
        "tip of the right hand fingers",
        "right thumb",
    ),
    parents=(-1, 0, 20, 2, 20, 4, 5, 6, 20, 8, 9, 10, 0, 12, 13, 14, 0, 16, 17, 18, 1, 7, 7, 11, 11),
    limbs=((0, 1, 20, 2, 3), (4, 5, 6, 7, 21, 22), (8, 9, 10, 11, 23, 24), (12, 13, 14, 15), (16, 17, 18, 19)),
)

KINECT_V1 = Skeleton(
    joint_names=(
        "hip center, located at the base of the spine",
        "spine, located at the middle of the torso",
        "shoulder center, located between the shoulders",
        "head",
        "left shoulder",
        "left elbow",
        "left wrist",
        "left hand palm",
        "right shoulder",
        "right elbow",
        "right wrist",
        "right hand palm",
        "left hip",
        "left knee",
        "left ankle",
        "left foot",
        "right hip",
        "right knee",
        "right ankle",
        "right foot",
    ),
    parents=(-1, 0, 1, 2, 2, 4, 5, 6, 2, 8, 9, 10, 0, 12, 13, 14, 0, 16, 17, 18),
    limbs=((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15), (16, 17, 18, 19)),
)

_PARENTS_15 = (1, 2, -1, 1, 3, 4, 1, 6, 7, 2, 9, 10, 2, 12, 13)
_LIMBS_15 = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11), (12, 13, 14))

FLORENCE = Skeleton(
    joint_names=(
        "head",
        "neck, connecting the head and torso",
        "spine, representing the torso center",
        "left shoulder",
        "left elbow",
        "left wrist, connecting the arm and hand",
        "right shoulder",
        "right elbow",
        "right wrist, connecting the arm and hand",
        "left hip",
        "left knee",
        "left ankle, connecting the leg and foot",
        "right hip",
        "right knee",
        "right ankle, connecting the leg and foot",
    ),
    parents=_PARENTS_15,
    limbs=_LIMBS_15,
)

SBU = Skeleton(
    joint_names=(
        "head",
        "neck",
        "torso, representing the chest center",
        "left shoulder",
        "left elbow",
        "left hand, located at the extremity",
        "right shoulder",
        "right elbow",
        "right hand, located at the extremity",
        "left hip",
        "left knee",
        "left foot, located at the extremity",
        "right hip",
        "right knee",
        "right foot, located at the extremity",
    ),
    parents=_PARENTS_15,
    limbs=_LIMBS_15,
)

# The position in this dictionary is the sensor index of the model.
SKELETONS = {"kinect_v2": KINECT_V2, "kinect_v1": KINECT_V1, "florence": FLORENCE, "sbu": SBU}
SENSOR_INDEX = {sensor: index for index, sensor in enumerate(SKELETONS)}
MAX_JOINTS = max(skeleton.num_joints for skeleton in SKELETONS.values())  # J_max

SENSOR_OF_DATASET = {
    "ntu60": "kinect_v2",
    "ntu120": "kinect_v2",
    "pku_mmd": "kinect_v2",
    "etri_act": "kinect_v2",
    "etri_livinglab": "kinect_v2",
    "msr_action3d": "kinect_v1",
    "nw_ucla": "kinect_v1",
    "ut_kinect": "kinect_v1",
    "sbu_inter": "sbu",
    "florence": "florence",
}
