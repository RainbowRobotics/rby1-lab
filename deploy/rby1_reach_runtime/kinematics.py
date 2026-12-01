# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Forward kinematics and link clearance from the robot's own dynamics model."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .geometry import pose_from_matrix

_NUM_LINK_PAIRS = 64
"""Number of nearest link pairs requested from the collision model: more than it has."""


class RobotKinematics:
    """Poses of the commanded point and smallest distance between links for a joint configuration.

    The commanded point moves with a body (link) of the robot model, at a fixed offset in the body's frame
    (e.g. the tool centre point of a gripper on the wrist link); its orientation is the body's. Poses are
    available in two frames: the command frame, in which targets are given and results are reported, and
    the policy frame, in which the policy observes its target.

    Wraps an ``rby1_sdk.dynamics`` robot. On the robot it comes from ``robot.get_dynamics()``, so
    the kinematic and collision model are the ones the controller itself uses.
    """

    def __init__(
        self,
        dynamics,
        joint_names: Sequence[str],
        frame: str,
        body: str,
        policy_frame: str,
        moving_link_prefixes: Sequence[str] = (),
        body_offset: Sequence[float] = (0.0, 0.0, 0.0),
    ):
        link_names = dynamics.get_link_names()
        for link in (frame, body, policy_frame):
            if link not in link_names:
                raise ValueError(f"The robot model has no link '{link}'.")
        self._dynamics = dynamics
        self._state = dynamics.make_state([frame, body, policy_frame], list(joint_names))
        self._position = np.zeros(len(joint_names))
        self._moving_link_prefixes = tuple(moving_link_prefixes)
        self._body_offset = np.asarray(body_offset, dtype=np.float64).reshape(3)

    def pose(self, joint_position: np.ndarray) -> np.ndarray:
        """Return the pose ``(x, y, z, qx, qy, qz, qw)`` of the commanded point in the command frame."""
        self._update(joint_position)
        return pose_from_matrix(self._at_point(self._dynamics.compute_transformation(self._state, 0, 1)))

    def policy_frame_pose(self, joint_position: np.ndarray) -> np.ndarray:
        """Return the pose ``(x, y, z, qx, qy, qz, qw)`` of the policy frame in the command frame."""
        self._update(joint_position)
        return pose_from_matrix(self._dynamics.compute_transformation(self._state, 0, 2))

    def pose_in_policy_frame(self, joint_position: np.ndarray) -> np.ndarray:
        """Return the pose ``(x, y, z, qx, qy, qz, qw)`` of the commanded point in the policy frame."""
        self._update(joint_position)
        return pose_from_matrix(self._at_point(self._dynamics.compute_transformation(self._state, 2, 1)))

    def nearest_links(self, joint_position: np.ndarray) -> tuple[float, str, str]:
        """Return the smallest distance between two links [m] and their names.

        The distance is negative when the links overlap. Adjacent links are not compared. If the
        moving links are known, only pairs with one of them are considered: links that are held
        still keep their distance, however close they hang to each other at rest.
        """
        self._update(joint_position)
        results = self._dynamics.detect_collisions_or_nearest_links(self._state, _NUM_LINK_PAIRS)
        if self._moving_link_prefixes:
            prefixes = self._moving_link_prefixes
            results = [r for r in results if r.link1.startswith(prefixes) or r.link2.startswith(prefixes)]
        if not results:
            return float("inf"), "", ""
        nearest = min(results, key=lambda result: result.distance)
        return float(nearest.distance), nearest.link1, nearest.link2

    def position_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the lower and upper joint position limits of the robot model [rad]."""
        lower = np.asarray(self._dynamics.get_limit_q_lower(self._state), dtype=np.float64).reshape(-1)
        upper = np.asarray(self._dynamics.get_limit_q_upper(self._state), dtype=np.float64).reshape(-1)
        return lower, upper

    def _at_point(self, body_transform: np.ndarray) -> np.ndarray:
        """Move a body transform (4x4) from the body origin to the commanded point."""
        transform = np.array(body_transform, dtype=np.float64)
        transform[:3, 3] += transform[:3, :3] @ self._body_offset
        return transform

    def _update(self, joint_position: np.ndarray) -> None:
        self._position[:] = joint_position
        self._state.set_q(self._position)
        self._dynamics.compute_forward_kinematics(self._state)
