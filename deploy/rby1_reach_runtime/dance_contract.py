# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The contract of a dance bundle (schema 4) and the reference motion it plays.

A dance bundle holds ``contract.json``, the reference motion ``motion.npz`` and, for closed-loop
control, the policy. A bundle without a policy can only be played back. The motion file has the format
the rby1_lab dance task trains on (Isaac Lab ``MotionLoader`` keys, planar base as ``base_x``,
``base_y``, ``base_yaw``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contract import ContractError

DANCE_SCHEMA_VERSION = 4
BASE_DOF_NAMES = ("base_x", "base_y", "base_yaw")
JOINT_GROUPS = ("torso", "right_arm", "left_arm", "head")
"""Joint groups a dance commands, as the SDK names them."""


class DanceMotion:
    """Reference motion: joint positions and base pose interpolated at any time of the motion."""

    def __init__(self, path: str | Path, joint_names: tuple[str, ...]):
        with np.load(path, allow_pickle=False) as data:
            self.fps = float(data["fps"])
            names = [str(name) for name in data["dof_names"]]
            positions = data["dof_positions"].astype(np.float64)
            # recorded rollouts carry positions only; differentiate them then
            if "dof_velocities" in data.files:
                velocities = data["dof_velocities"].astype(np.float64)
            else:
                velocities = np.gradient(positions, 1.0 / self.fps, axis=0)
            self.metadata = json.loads(str(data["metadata"])) if "metadata" in data.files else {}
        missing = [name for name in (*joint_names, *BASE_DOF_NAMES) if name not in names]
        if missing:
            raise ContractError(f"The motion {path} lacks {missing}.")
        joints = [names.index(name) for name in joint_names]
        base = [names.index(name) for name in BASE_DOF_NAMES]
        self.joint_pos = positions[:, joints]
        self.joint_vel = velocities[:, joints]
        self.base_pose = positions[:, base]
        self.base_vel_w = velocities[:, base]
        yaw = self.base_pose[:, 2]
        cos, sin = np.cos(yaw), np.sin(yaw)
        vw = self.base_vel_w
        self.base_vel_b = np.stack(
            (cos * vw[:, 0] + sin * vw[:, 1], -sin * vw[:, 0] + cos * vw[:, 1], vw[:, 2]), axis=1
        )
        self.dt = 1.0 / self.fps
        self.duration = self.dt * (len(positions) - 1)

    def sample(self, buffer: np.ndarray, t: float) -> np.ndarray:
        """Linear interpolation of a per-frame buffer at motion time ``t`` [s], clipped to the motion."""
        scaled = min(max(t / self.dt, 0.0), len(buffer) - 1.0)
        lower = min(int(scaled), len(buffer) - 2)
        blend = scaled - lower
        return buffer[lower] * (1.0 - blend) + buffer[lower + 1] * blend


@dataclass
class DancePolicySpec:
    """What a closed-loop dance policy observes and how its actions map to commands."""

    files: dict[str, str]
    default_backend: str
    observation_terms: tuple[tuple[str, int], ...]
    observation_size: int
    reference_offsets: tuple[float, ...]
    joint_scale: float
    base_scale: np.ndarray


@dataclass
class DanceContract:
    """Settings of a dance bundle. Joint arrays are in :attr:`joint_names` order (the policy's order)."""

    directory: Path
    sha256: str
    task: str
    robot_model: str
    joint_names: tuple[str, ...]
    default_joint_position: np.ndarray
    velocity_limit: np.ndarray
    """Velocity limit sent with every joint command [rad/s]."""
    urdf_velocity_limit: np.ndarray
    """The robot's velocity limits [rad/s]; the speed check stops a dance above a multiple of these. Bundles
    without them (before 2026-11-19) sent 0.9 times them, so they are the command limits / 0.9."""
    acceleration_limit: np.ndarray
    minimum_time: float
    cutoff_frequency: float | None
    control_hold_time: float
    max_target_lead: float
    rate: float
    decision_rate: float
    se2_velocity_limit: np.ndarray
    se2_acceleration_limit: np.ndarray
    se2_minimum_time: float
    se2_hold_time: float
    motion_file: str
    policy: DancePolicySpec | None
    raw: dict
    target_interpolation: str = "hold"
    """Control: "hold" keeps a decision's joint targets until the next decision (bundles before 2026-11-04);
    "smooth" streams the reference one decision ahead plus the correction interpolated between decisions."""
    se2_reference_interpolation: str = "hold"
    """Control: "hold" keeps a decision's base velocity command until the next decision (bundles before
    2026-11-10); "smooth" streams the reference velocity of each step plus the correction interpolated
    between decisions."""

    def path(self, name: str) -> Path:
        return self.directory / name

    def load_motion(self) -> DanceMotion:
        return DanceMotion(self.path(self.motion_file), self.joint_names)


def load_dance_contract(bundle_dir: str | Path) -> DanceContract:
    """Read and check a dance bundle."""
    directory = Path(bundle_dir)
    contract_path = directory / "contract.json"
    if not contract_path.is_file():
        raise ContractError(f"No contract.json in {directory}.")
    text = contract_path.read_bytes()
    raw = json.loads(text)
    if raw.get("schema_version") != DANCE_SCHEMA_VERSION:
        raise ContractError(f"{contract_path} is not a dance contract (schema {raw.get('schema_version')}).")
    for name, expected in raw.get("sha256", {}).items():
        path = directory / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ContractError(f"Bundle file does not match its checksum: {path}")
    control, se2 = raw["control"], raw["control"]["se2"]
    joint_names = tuple(control["joint_names"])
    arrays = {
        key: np.asarray(control[key], dtype=np.float64)
        for key in ("default_joint_position", "velocity_limit", "acceleration_limit")
    }
    arrays["urdf_velocity_limit"] = (
        np.asarray(control["urdf_velocity_limit"], dtype=np.float64)
        if "urdf_velocity_limit" in control
        else arrays["velocity_limit"] / 0.9
    )
    for key, value in arrays.items():
        if value.shape != (len(joint_names),):
            raise ContractError(f"control.{key} needs one value per joint ({len(joint_names)}).")
    if np.any(arrays["velocity_limit"] > arrays["urdf_velocity_limit"] + 1e-6):
        raise ContractError(f"{contract_path}: control.velocity_limit exceeds the URDF velocity limits.")
    policy = None
    if raw.get("policy"):
        spec = raw["policy"]
        terms = tuple((term["name"], int(term["size"])) for term in spec["observation"]["terms"])
        policy = DancePolicySpec(
            files=spec["files"],
            default_backend=spec.get("default_backend", "numpy"),
            observation_terms=terms,
            observation_size=sum(size for _, size in terms),
            reference_offsets=tuple(spec["observation"]["reference_offsets"]),
            joint_scale=float(spec["action"]["joint_scale"]),
            base_scale=np.asarray(spec["action"]["base_scale"], dtype=np.float64),
        )
    return DanceContract(
        directory=directory,
        sha256=hashlib.sha256(text).hexdigest(),
        task=raw.get("task", ""),
        robot_model=raw["robot"]["model"],
        joint_names=joint_names,
        default_joint_position=arrays["default_joint_position"],
        velocity_limit=arrays["velocity_limit"],
        urdf_velocity_limit=arrays["urdf_velocity_limit"],
        acceleration_limit=arrays["acceleration_limit"],
        minimum_time=float(control["minimum_time"]),
        cutoff_frequency=None if control.get("cutoff_frequency") is None else float(control["cutoff_frequency"]),
        control_hold_time=float(control.get("control_hold_time", 1.0)),
        max_target_lead=float(control["max_target_lead"]),
        target_interpolation=str(control.get("target_interpolation", "hold")),
        rate=float(control["rate"]),
        decision_rate=float(control["decision_rate"]),
        se2_velocity_limit=np.asarray(se2["velocity_limit"], dtype=np.float64),
        se2_acceleration_limit=np.asarray(se2["acceleration_limit"], dtype=np.float64),
        se2_minimum_time=float(se2["minimum_time"]),
        se2_hold_time=float(se2["hold_time"]),
        se2_reference_interpolation=str(se2.get("reference_interpolation", "hold")),
        motion_file=raw["motion"]["file"],
        policy=policy,
        raw=raw,
    )
