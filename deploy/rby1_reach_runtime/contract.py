# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Loading and checking of a policy bundle.

A bundle is written by ``scripts/export_policy.py`` of rby1_lab. Its ``contract.json`` fixes every
value that simulation and robot must share. Nothing here is edited by hand on the robot: a bundle
whose files do not match their recorded checksums is rejected.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 5
"""Newest version of the ``contract.json`` layout this runtime understands."""

SUPPORTED_SCHEMA_VERSIONS = (2, 3, 5)
"""Layouts this runtime reads. Version 2 bundles have no controller mode and run in joint position mode.
Versions 2 and 3 command the origin of the commanded body; version 5 names the commanded point in the body's
frame (``command.body_offset``), e.g. the tool centre point of a gripper on the wrist link. Version 4 is the
dance bundle's contract (``dance_contract.py``)."""

CONTROLLER_MODES = ("position", "impedance")
"""Robot controllers a bundle can be trained for."""

ARM_TORQUE_LIMITS = (136.5, 136.5, 136.5, 78.0, 44.0, 44.0, 44.0)
"""Largest impedance torque limits a bundle may ask for per arm joint 0..6 [N*m]: the drive torque limits of the
public RB-Y1 simulator's v1.2 USD files (rby1-sim-isaac 4bb8828: arm_0-2 136.52, arm_3 78, arm_6 21.76), with
arm_4-5 taken as arm_6.

The arm_6 value is in the unit of rby1 cores before dev 4cea75c (2026-11-30), which report arm_6 torque 2.02 times too
high: 44 is 21.76 N*m in today's unit (x0.4946). These are not gear ratings. The URDF effort of the rby1-sdk
release the robots are assumed to run (300a585; not read from the robots) is 70/40/10/8 (arm_0-2/arm_3/arm_4-5/arm_6).
The measured-mass URDF of this repository (rby1-sdk dev 1ac54c7, since 2026-11-27) gives the gears' momentary ratings
110/54/31, below these values on every arm joint (1.24, 1.44 and 1.42 times), and the drives deliver
141.4/90.9/38.5 N*m (arm_6 33.1) at their current limits (``tools/dance/motion_io.DRIVE_PEAK_TORQUE``), so the
wrist ceiling 44 is above what the wrist drives deliver. Lowering the ceiling waits for an owner decision; the shipped
impedance bundles ask for 70/70/70/40/15/15/20."""

OBSERVATION_TERMS = ("joint_pos", "joint_vel", "pose_command", "actions", "pose_error", "target_lead")
"""Observation terms this runtime can build. A bundle uses a subset of them in its own order."""


ACTION_MODE = "offset_from_default"
"""Action mode this runtime implements: joint position target = trained posture + scale * action."""


def observation_term_size(name: str, num_arm_joints: int) -> int:
    """Return the size of an observation term."""
    return {"pose_command": 7, "pose_error": 6}.get(name, num_arm_joints)


class ContractError(RuntimeError):
    """Raised when a bundle is damaged or does not fit this runtime or the connected robot."""


@dataclass(frozen=True)
class ImpedanceSettings:
    """What the runtime sends with every joint impedance command of the commanded arm."""

    stiffness: np.ndarray
    """Joint stiffness per commanded joint [N*m/rad]."""
    damping_ratio: float
    """Damping ratio of the controller's law [-]."""
    torque_limit: np.ndarray
    """Torque limit per commanded joint [N*m]."""
    training: dict
    """Values the training environment used (realized stiffness, delay, ...), for analysis only."""


@dataclass(frozen=True)
class Contract:
    """The values shared by the training environment and the robot."""

    directory: Path
    """Directory of the bundle."""
    sha256: str
    """Checksum of ``contract.json``. Recorded in every run log."""
    task: str
    """Name of the training task."""
    robot_model: str
    """Robot model the policy was trained for, e.g. ``"M"``."""
    joint_names: tuple[str, ...]
    """Names of all robot joints in the order of the rby1-sdk robot state."""
    default_joint_position: np.ndarray
    """Posture of all joints the policy was trained around [rad]. Shape is (num_joints,)."""
    arm_joint_names: tuple[str, ...]
    """Joints the policy commands."""
    arm_ids: np.ndarray
    """Indices of the commanded joints in :attr:`joint_names`."""
    arm_default_position: np.ndarray
    """Posture of the commanded joints the policy was trained around [rad]."""
    action_scale: float
    """Offset of a joint position target from the trained posture for a unit action [rad]."""
    lower_limit: np.ndarray
    """Lowest joint position targets used in training [rad]."""
    upper_limit: np.ndarray
    """Highest joint position targets used in training [rad]."""
    command_frame: str
    """Link in whose frame targets are given and poses are reported: the root link of the robot."""
    policy_frame: str
    """Link in whose frame the policy observes the pose command: the one the commanded arm is mounted on.

    For given positions of the commanded joints, the commanded body has the same pose in this frame
    whatever the posture of the joints before it and whichever robot model carries the arm.
    """
    command_body: str
    """Link the commanded point moves with."""
    command_body_offset: np.ndarray
    """Position of the commanded point in the frame of :attr:`command_body` [m]; zero for its origin.

    The commanded pose is this point's position with the body's orientation.
    """
    command_hold_time: float
    """Time a pose command was held in training [s]."""
    rate: float
    """Rate at which the policy is evaluated and commands are streamed [Hz]."""
    trace_rate: float
    """Rate of the steps of the recorded simulation trace [Hz]."""
    controller_period: float
    """Control period of the robot controller assumed in training [s]."""
    minimum_time: float
    """Minimum time sent with every joint position command [s]."""
    velocity_limit: float
    """Velocity limit sent with every joint position command [rad/s]."""
    acceleration_limit: float
    """Acceleration limit sent with every joint position command [rad/s^2]."""
    cutoff_frequency: float | None
    """Robot parameter ``joint_position_command.cutoff_frequency`` assumed in training [Hz].

    None in joint impedance mode, which has no reference filter.
    """
    control_hold_time: float
    """Time the robot keeps executing the last streamed command before it holds position [s]."""
    max_target_lead: float
    """Largest distance between a joint position target and the measured position in training [rad]."""
    observation_terms: tuple[str, ...]
    """Names of the observation terms in the order of the observation vector."""
    observation_size: int
    """Size of the observation vector."""
    policy_files: dict[str, str]
    """Policy file name per inference backend."""
    default_backend: str
    """Inference backend used unless another one is requested."""
    workspace_file: str
    """File with the reachable pose bank, in the policy frame."""
    kinematics_check: tuple[tuple[np.ndarray, np.ndarray], ...]
    """Pairs of joint positions and the body pose in the policy frame that simulation measured for them."""
    raw: dict
    """The complete content of ``contract.json``."""
    controller: str = "position"
    """Robot controller the policy was trained with: ``"position"`` or ``"impedance"``."""
    impedance: ImpedanceSettings | None = None
    """Impedance command settings of the commanded arm (impedance mode only)."""

    def path(self, name: str) -> Path:
        """Return the path of a file in the bundle."""
        return self.directory / name

    def for_robot(self, robot_model: str, joint_names: Sequence[str]) -> Contract:
        """Return the contract with its joint arrays in the joint order of another robot model.

        The policy commands one arm, and holds torso and other arm. A robot model that has these
        joints under the same names can run the policy, whatever else differs. Joints the bundle
        does not know, e.g. other wheels, get a default position of zero; they are not commanded.
        """
        joint_names = tuple(joint_names)
        missing = [name for name in self.arm_joint_names if name not in joint_names]
        if missing:
            raise ContractError(f"Robot model {robot_model} has no joints {missing}.")
        source = {name: i for i, name in enumerate(self.joint_names)}

        def reorder(values: np.ndarray) -> np.ndarray:
            return np.array([values[source[name]] if name in source else 0.0 for name in joint_names])

        return replace(
            self,
            robot_model=robot_model,
            joint_names=joint_names,
            default_joint_position=reorder(self.default_joint_position),
            arm_ids=np.array([joint_names.index(name) for name in self.arm_joint_names]),
            kinematics_check=tuple((reorder(q), pose) for q, pose in self.kinematics_check),
        )


def load_contract(directory: str | Path, verify_files: bool = True) -> Contract:
    """Load ``contract.json`` of a bundle and check it against the files next to it."""
    directory = Path(directory)
    contract_path = directory / "contract.json"
    if not contract_path.is_file():
        raise ContractError(f"Not a policy bundle (no contract.json): {directory}")
    text = contract_path.read_bytes()
    raw = json.loads(text)

    if raw.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ContractError(
            f"Bundle has contract version {raw.get('schema_version')}, this runtime reads versions"
            f" {SUPPORTED_SCHEMA_VERSIONS}."
        )
    if verify_files:
        for name, expected in raw["sha256"].items():
            path = directory / name
            if not path.is_file():
                raise ContractError(f"Bundle file is missing: {path}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ContractError(f"Bundle file does not match its checksum: {path}")

    terms = tuple(term["name"] for term in raw["observation"]["terms"])
    unknown = [term for term in terms if term not in OBSERVATION_TERMS]
    if unknown or len(set(terms)) != len(terms):
        raise ContractError(f"Bundle observes {terms}, this runtime can build {OBSERVATION_TERMS}.")

    joint_names = tuple(raw["robot"]["joint_names"])
    arm_joint_names = tuple(raw["action"]["joint_names"])
    missing = [name for name in arm_joint_names if name not in joint_names]
    if missing:
        raise ContractError(f"Commanded joints are not robot joints: {missing}")
    arm_ids = np.array([joint_names.index(name) for name in arm_joint_names])
    if raw["action"]["mode"] != ACTION_MODE:
        raise ContractError(
            f"Bundle uses action mode '{raw['action']['mode']}', this runtime implements '{ACTION_MODE}'."
        )
    default_joint_position = np.array(raw["robot"]["default_joint_position"], dtype=np.float64)
    num_arm_joints = len(arm_joint_names)

    sizes = [term["size"] for term in raw["observation"]["terms"]]
    expected_sizes = [observation_term_size(term, num_arm_joints) for term in terms]
    if sizes != expected_sizes or sum(sizes) != raw["observation"]["size"]:
        raise ContractError(f"Unexpected observation term sizes: {sizes}")
    if len(default_joint_position) != len(joint_names):
        raise ContractError("Joint arrays of the bundle do not match its joint names.")

    control = raw["control"]
    controller = control.get("mode", "position")
    if controller not in CONTROLLER_MODES:
        raise ContractError(f"Bundle uses controller mode '{controller}', this runtime knows {CONTROLLER_MODES}.")
    impedance = None
    if controller == "impedance":
        impedance = _impedance_settings(raw.get("impedance"), arm_joint_names)
        if control.get("cutoff_frequency") is not None:
            raise ContractError("An impedance bundle must not set a reference filter (cutoff_frequency).")
    elif control.get("cutoff_frequency") is None:
        raise ContractError("A joint position bundle needs the cutoff frequency it was trained with.")
    cutoff = control.get("cutoff_frequency")
    if raw["schema_version"] >= 5:
        if "body_offset" not in raw["command"]:
            raise ContractError("A version 5 bundle names the offset of its commanded point (command.body_offset).")
        body_offset = np.array(raw["command"]["body_offset"], dtype=np.float64)
    else:
        body_offset = np.zeros(3)
    if body_offset.shape != (3,) or not np.all(np.isfinite(body_offset)):
        raise ContractError(f"The commanded point offset must be three finite numbers: {raw['command']['body_offset']}")
    return Contract(
        directory=directory,
        sha256=hashlib.sha256(text).hexdigest(),
        task=raw["task"],
        robot_model=raw["robot"]["model"],
        joint_names=joint_names,
        default_joint_position=default_joint_position,
        arm_joint_names=arm_joint_names,
        arm_ids=arm_ids,
        arm_default_position=default_joint_position[arm_ids],
        action_scale=float(raw["action"]["scale"]),
        lower_limit=np.array(raw["action"]["lower_limit"], dtype=np.float64),
        upper_limit=np.array(raw["action"]["upper_limit"], dtype=np.float64),
        command_frame=raw["command"]["frame"],
        policy_frame=raw["command"]["policy_frame"],
        command_body=raw["command"]["body"],
        command_body_offset=body_offset,
        command_hold_time=float(raw["command"]["resampling_time"]),
        rate=float(control["rate"]),
        trace_rate=float(control["training_rate"]),
        controller_period=float(control["controller_period"]),
        minimum_time=float(control["minimum_time"]),
        velocity_limit=float(control["velocity_limit"]),
        acceleration_limit=float(control["acceleration_limit"]),
        cutoff_frequency=None if cutoff is None else float(cutoff),
        control_hold_time=float(control["control_hold_time"]),
        max_target_lead=float(control["max_target_lead"]),
        observation_terms=terms,
        observation_size=int(raw["observation"]["size"]),
        policy_files=dict(raw["policy"]["files"]),
        default_backend=raw["policy"]["default_backend"],
        workspace_file=raw["workspace"]["file"],
        kinematics_check=tuple(
            (
                np.array(item["joint_position"], dtype=np.float64),
                np.array(item["pose_in_policy_frame"], dtype=np.float64),
            )
            for item in raw["kinematics_check"]
        ),
        raw=raw,
        controller=controller,
        impedance=impedance,
    )


def _impedance_settings(block: dict | None, arm_joint_names: tuple[str, ...]) -> ImpedanceSettings:
    """Check and return the ``impedance`` block of a contract."""
    if not block:
        raise ContractError("An impedance bundle needs an 'impedance' block.")
    if tuple(block.get("joint_names", ())) != arm_joint_names:
        raise ContractError("The impedance block must list the commanded joints in their order.")
    count = len(arm_joint_names)
    stiffness = np.array(block["stiffness"], dtype=np.float64)
    torque_limit = np.array(block["torque_limit"], dtype=np.float64)
    damping_ratio = float(block["damping_ratio"])
    if stiffness.shape != (count,) or torque_limit.shape != (count,):
        raise ContractError("Impedance stiffness and torque limit need one value per commanded joint.")
    if not (np.all(np.isfinite(stiffness)) and np.all(stiffness > 0)):
        raise ContractError("Impedance stiffness must be finite and positive.")
    if not 0.0 < damping_ratio <= 2.0:
        raise ContractError("Impedance damping ratio must be in (0, 2].")
    limits = np.array([ARM_TORQUE_LIMITS[int(name.rsplit("_", 1)[-1])] for name in arm_joint_names])
    if not (np.all(torque_limit > 0) and np.all(torque_limit <= limits)):
        raise ContractError(f"Impedance torque limits must be positive and at most {limits.tolist()}.")
    return ImpedanceSettings(
        stiffness=stiffness,
        damping_ratio=damping_ratio,
        torque_limit=torque_limit,
        training=dict(block.get("training", {})),
    )
