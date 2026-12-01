# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The set of poses the policy was trained to reach."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .geometry import canonical_quaternion, rotation_angle


class Workspace:
    """Reachable pose bank of the training environment.

    Pose commands in training were drawn from this bank, so a target is inside what the policy has
    seen only if the bank has a pose close to it. The bank was built from joint configurations
    inside the joint limits and clear of self-collision; a target far from every bank pose may be
    out of reach or may need a configuration close to a collision.

    The bank of a bundle is expressed in the policy frame, the link the commanded arm is mounted on,
    and so are the poses passed to and returned by the methods of this class. What the arm can
    reach relative to that link does not depend on the posture of the torso or on the robot model.
    """

    def __init__(self, path: str | Path):
        with np.load(path, allow_pickle=False) as data:
            self.positions = data["position"].astype(np.float64)
            self.quaternions = data["quaternion_xyzw"].astype(np.float64)
            self.voxel_origin = data["voxel_origin"].astype(np.float64)
            self.voxel_size = float(data["voxel_size"])
            self.voxel_occupancy = data["voxel_occupancy"].astype(bool)
            self.nominal_quaternion = canonical_quaternion(data["nominal_quaternion_xyzw"])
            self.max_orientation_angle = float(data["max_orientation_angle"])

    def nearest(self, pose: np.ndarray, radius: float) -> tuple[int, float, float]:
        """Return the bank pose within a distance of a pose whose orientation is closest to it.

        Returns:
            Index of the bank pose, its distance [m] and its rotation angle [rad] to the given pose.
            The index is -1 if the bank has no pose within the radius.
        """
        distance = np.linalg.norm(self.positions - pose[:3], axis=1)
        nearby = np.flatnonzero(distance <= radius)
        if nearby.size == 0:
            return -1, float(distance.min()), float("inf")
        angle = 2.0 * np.arccos(np.clip(np.abs(self.quaternions[nearby] @ pose[3:]), 0.0, 1.0))
        best = int(angle.argmin())
        return int(nearby[best]), float(distance[nearby[best]]), float(angle[best])

    def check(self, pose: np.ndarray, radius: float = 0.075, orientation_tolerance: float = 0.4) -> str:
        """Return why a target pose is outside the trained range, or an empty string if it is inside.

        A pose is inside if its position is in a reachable cell of the bank, its orientation is in
        the cone the bank covers, and a bank pose nearby has a similar orientation. The defaults
        of the last test are the spacing of the bank itself: for every bank pose, another one
        within 0.075 m is less than 0.4 rad away.

        Args:
            pose: Target pose ``(x, y, z, qx, qy, qz, qw)`` in the policy frame.
            radius: Distance within which a bank pose counts as nearby [m].
            orientation_tolerance: Largest rotation angle to the most similar nearby bank pose [rad].
        """
        if not np.all(np.isfinite(pose)):
            return "the pose is not finite"
        cell = np.floor((pose[:3] - self.voxel_origin) / self.voxel_size).astype(int)
        if np.any(cell < 0) or np.any(cell >= self.voxel_occupancy.shape) or not self.voxel_occupancy[tuple(cell)]:
            return f"position {np.round(pose[:3], 3).tolist()} is outside the reachable region of the bank"
        deviation = rotation_angle(pose[3:], self.nominal_quaternion)
        if deviation > self.max_orientation_angle:
            return (
                f"orientation is {deviation:.2f} rad from the nominal orientation,"
                f" the bank covers {self.max_orientation_angle:.2f} rad"
            )
        index, _, angle = self.nearest(pose, radius)
        if index < 0 or angle > orientation_tolerance:
            return (
                f"no trained pose within {radius * 100:.1f} cm has an orientation closer than"
                f" {orientation_tolerance:.2f} rad (closest: {angle:.2f} rad)"
            )
        return ""

    def sample(
        self,
        rng: np.random.Generator,
        count: int,
        center: np.ndarray,
        radius: float,
        max_tilt: float,
    ) -> np.ndarray:
        """Return bank poses within a distance and rotation angle of a center pose. Shape is (count, 7)."""
        distance = np.linalg.norm(self.positions - center[:3], axis=1)
        angle = 2.0 * np.arccos(np.clip(np.abs(self.quaternions @ center[3:]), 0.0, 1.0))
        candidates = np.flatnonzero((distance <= radius) & (angle <= max_tilt))
        if candidates.size == 0:
            raise ValueError(f"The bank has no pose within {radius:.2f} m and {max_tilt:.2f} rad of the center.")
        index = rng.choice(candidates, size=count, replace=candidates.size < count)
        return np.concatenate([self.positions[index], self.quaternions[index]], axis=1)
