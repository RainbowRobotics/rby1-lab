# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Construction of the policy observation from the robot state."""

from __future__ import annotations

import numpy as np

from .contract import Contract, observation_term_size
from .geometry import pose_error_vector, pose_in_frame


class ObservationBuilder:
    """Builds the observation vector in the layout the policy was trained on.

    The bundle names the terms and their order. The terms this runtime can build are:

    * ``joint_pos``: positions of the commanded joints minus the trained posture [rad].
    * ``joint_vel``: velocities of the commanded joints [rad/s].
    * ``pose_command``: the target pose ``(x, y, z, qx, qy, qz, qw)`` in the policy frame.
    * ``actions``: the previous output of the policy, before it is clipped or scaled. It is zero
      on the first step, as after a reset in simulation.
    * ``pose_error``: the target pose relative to the pose of the commanded body: position
      difference [m] and rotation as an axis-angle vector [rad].
    * ``target_lead``: the joint position command that was sent last minus the measured joint
      positions [rad].
    """

    def __init__(self, contract: Contract):
        self._arm_ids = contract.arm_ids
        self._offset = contract.arm_default_position
        num_arm_joints = len(contract.arm_ids)
        self._slices = {}
        start = 0
        for term in contract.observation_terms:
            size = observation_term_size(term, num_arm_joints)
            self._slices[term] = slice(start, start + size)
            start += size
        self._observation = np.zeros(contract.observation_size, dtype=np.float32)

    def build(
        self,
        joint_position: np.ndarray,
        joint_velocity: np.ndarray,
        pose_command: np.ndarray,
        last_action: np.ndarray,
        body_pose: np.ndarray,
        arm_command: np.ndarray,
        policy_frame_pose: np.ndarray,
    ) -> np.ndarray:
        """Return the observation. The returned array is reused by the next call.

        Args:
            joint_position: Positions of all robot joints in robot order [rad].
            joint_velocity: Velocities of all robot joints in robot order [rad/s].
            pose_command: Target pose ``(x, y, z, qx, qy, qz, qw)`` in the command frame.
            last_action: Previous output of the policy.
            body_pose: Pose ``(x, y, z, qx, qy, qz, qw)`` of the commanded body in the command frame.
            arm_command: Joint position command of the commanded joints that was sent last [rad].
            policy_frame_pose: Pose ``(x, y, z, qx, qy, qz, qw)`` of the policy frame in the command frame.
        """
        observation, slices = self._observation, self._slices
        for term, where in slices.items():
            if term == "joint_pos":
                observation[where] = joint_position[self._arm_ids] - self._offset
            elif term == "joint_vel":
                observation[where] = joint_velocity[self._arm_ids]
            elif term == "pose_command":
                observation[where] = pose_in_frame(pose_command, policy_frame_pose)
            elif term == "actions":
                observation[where] = last_action
            elif term == "pose_error":
                observation[where] = pose_error_vector(body_pose, pose_command)
            elif term == "target_lead":
                observation[where] = arm_command - joint_position[self._arm_ids]
        return observation
