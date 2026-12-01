# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pose targets for a run.

Targets change in steps and are held, as the pose commands in training were. Every target is
checked against the trained range before the run starts.

Targets are poses in the command frame, the root link of the robot. The trained range is known in
the policy frame, the link the arm is mounted on, so the pose of that link is needed to check them.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .geometry import canonical_quaternion, pose_from_frame, pose_in_frame
from .workspace import Workspace

TARGET_KINDS = ("current", "center", "offset", "square", "random", "pose", "sequence")
"""Names of the available target schedules."""


def load_sequence(
    path: str | Path,
    command_frame: str,
    policy_frame: str,
    policy_frame_pose: np.ndarray,
    body: str | None = None,
    body_offset: np.ndarray | None = None,
) -> np.ndarray:
    """Return the poses of a target sequence file in the command frame. Shape is (count, 7).

    The file is written by ``tools/workspace/build_reach_sequence.py`` of rby1_lab and names the
    frame of its poses and the point they are for. Poses in the policy frame are the same targets for
    the arm on any robot model and with any torso posture; they are converted with the pose of the
    policy frame.

    Args:
        path: The sequence file.
        command_frame: Name of the command frame.
        policy_frame: Name of the policy frame.
        policy_frame_pose: Pose ``(x, y, z, qx, qy, qz, qw)`` of the policy frame in the command frame.
        body: Link the bundle's commanded point moves with. If given, the file must be for the same point.
        body_offset: Offset of the bundle's commanded point in the frame of ``body`` [m]. Defaults to zero.

    Raises:
        ValueError: If the file's poses are for another point than the bundle's, e.g. the wrist instead
            of the gripper's tool centre point, or in an unknown frame.
    """
    with np.load(path, allow_pickle=False) as data:
        poses = np.concatenate([data["position"], data["quaternion_xyzw"]], axis=1).astype(np.float64)
        metadata = json.loads(str(data["metadata"]))
    frame = metadata["frame"]
    if body is not None:
        # files written before the tool offset existed are for the origin of their link
        file_offset = np.array(metadata.get("tool_offset", (0.0, 0.0, 0.0)), dtype=np.float64)
        offset = np.zeros(3) if body_offset is None else np.asarray(body_offset, dtype=np.float64)
        if metadata.get("ee_link", body) != body or not np.allclose(file_offset, offset, atol=1.0e-4):
            raise ValueError(
                f"The poses of {path} are for the point {file_offset.tolist()} of '{metadata.get('ee_link')}',"
                f" the bundle commands the point {offset.tolist()} of '{body}'."
            )
    if frame == policy_frame:
        return np.array([pose_from_frame(pose, policy_frame_pose) for pose in poses])
    if frame != command_frame:
        raise ValueError(
            f"The poses of {path} are in the frame '{frame}', not in '{command_frame}' or '{policy_frame}'."
        )
    return poses


class TargetSchedule:
    """A sequence of poses, each held for a fixed time. The last pose is held until the run ends."""

    def __init__(self, poses: np.ndarray, hold_time: float):
        poses = np.atleast_2d(np.asarray(poses, dtype=np.float64))
        self.poses = np.concatenate([poses[:, :3], [canonical_quaternion(pose[3:]) for pose in poses]], axis=1)
        self.hold_time = float(hold_time)

    def index_at(self, time: float) -> int:
        """Return the index of the pose that is active at a time since the start of the run [s]."""
        return min(int(max(time, 0.0) // self.hold_time), len(self.poses) - 1)

    def pose_at(self, time: float) -> np.ndarray:
        """Return the pose ``(x, y, z, qx, qy, qz, qw)`` that is active at a time [s]."""
        return self.poses[self.index_at(time)]

    @property
    def duration(self) -> float:
        """Time needed to hold every pose once [s]."""
        return len(self.poses) * self.hold_time


def make_targets(
    kind: str,
    *,
    hold_time: float,
    current_pose: np.ndarray,
    center_pose: np.ndarray,
    policy_frame_pose: np.ndarray,
    workspace: Workspace,
    offset: Sequence[float] = (0.0, 0.0, 0.0),
    size: float = 0.03,
    radius: float = 0.05,
    max_tilt: float = 0.2,
    count: int = 4,
    seed: int = 0,
    pose: Sequence[float] | None = None,
    sequence: np.ndarray | None = None,
) -> TargetSchedule:
    """Return the target schedule of a run. Poses are in the command frame.

    Args:
        kind: One of :data:`TARGET_KINDS`:

            * ``current``: the pose the body has now.
            * ``center``: the pose of the body at the trained start posture.
            * ``offset``: the center moved by ``offset``, with the center orientation.
            * ``square``: the corners of a square of half-width ``size`` around the center in the
              y-z plane, then the center, with the center orientation.
            * ``random``: ``count`` trained poses within ``radius`` and ``max_tilt`` of the center.
            * ``pose``: the given ``pose``.
            * ``sequence``: the given ``sequence`` of poses, in order.
        hold_time: Time each pose is held [s].
        current_pose: Pose of the body now.
        center_pose: Pose of the body at the trained start posture.
        policy_frame_pose: Pose of the policy frame in the command frame.
        workspace: The trained range, in the policy frame. Every target has to be inside it.
        offset: Translation for ``offset`` [m].
        size: Half-width of the square for ``square`` [m].
        radius: Largest distance from the center for ``random`` [m].
        max_tilt: Largest rotation angle from the center orientation for ``random`` [rad].
        count: Number of poses for ``random``.
        seed: Seed of the random selection for ``random``.
        pose: Pose ``(x, y, z, qx, qy, qz, qw)`` for ``pose``.
        sequence: Poses for ``sequence``, e.g. from :func:`load_sequence`. Shape is (count, 7).
    """
    if kind == "current":
        poses = np.array([current_pose])
    elif kind == "center":
        poses = np.array([center_pose])
    elif kind == "offset":
        poses = np.array([center_pose])
        poses[0, :3] += np.asarray(offset, dtype=np.float64)
    elif kind == "square":
        corners = np.array([[0, -1, -1], [0, 1, -1], [0, 1, 1], [0, -1, 1], [0, 0, 0]], dtype=np.float64) * size
        poses = np.repeat(np.array([center_pose]), len(corners), axis=0)
        poses[:, :3] += corners
    elif kind == "random":
        center = pose_in_frame(np.asarray(center_pose, dtype=np.float64), policy_frame_pose)
        sampled = workspace.sample(np.random.default_rng(seed), count, center, radius, max_tilt)
        poses = np.array([pose_from_frame(pose, policy_frame_pose) for pose in sampled])
    elif kind == "pose":
        if pose is None or len(pose) != 7:
            raise ValueError("Target kind 'pose' needs a pose of seven numbers: x y z qx qy qz qw.")
        poses = np.array([pose], dtype=np.float64)
    elif kind == "sequence":
        if sequence is None or len(sequence) == 0:
            raise ValueError("Target kind 'sequence' needs a file of poses: --target-file.")
        poses = np.asarray(sequence, dtype=np.float64)
    else:
        raise ValueError(f"Unknown target kind '{kind}'. Available: {TARGET_KINDS}.")

    schedule = TargetSchedule(poses, hold_time)
    for index, target in enumerate(schedule.poses):
        reason = workspace.check(pose_in_frame(target, policy_frame_pose))
        if reason:
            raise ValueError(f"Target {index} of '{kind}' is outside the trained range: {reason}.")
    return schedule
