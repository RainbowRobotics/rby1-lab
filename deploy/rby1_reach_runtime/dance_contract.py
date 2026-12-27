# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The contract of a dance bundle (schema 4) and the reference motion it plays.

A dance bundle holds ``contract.json``, the reference motion ``motion.npz`` and, for closed-loop
control, the policy. A bundle without a policy can only be played back. The motion file has the format
the rby1_lab dance task trains on (Isaac Lab ``MotionLoader`` keys, planar base as ``base_x``,
``base_y``, ``base_yaw``).

The loader refuses, before anything connects to a robot, what the runtime would otherwise run differently from
training or stop on in the middle of a dance: a motion or policy file without a checksum (and a policy backend without
a listed file, see :meth:`DanceContract.policy_file`), an interpolation it does not implement, a non-positive limit,
a stream rate that is not a whole multiple of the decision rate, an observation layout it cannot build, a motion with
non-finite values. Each refusal is a :class:`ContractError` that names the
file and the key. ``robot.model_version`` is optional within schema 4: it names the hardware version the bundle was
made for, and a bundle without it is a v1.2 one (:data:`LEGACY_ROBOT_MODEL_VERSION`). Keys it does not read stay in
:attr:`DanceContract.raw` and are ignored, among them the provenance blocks ``training``, ``assets`` and
``control_source`` that the bundle tools may write.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .contract import ContractError

DANCE_SCHEMA_VERSION = 4
BASE_DOF_NAMES = ("base_x", "base_y", "base_yaw")
JOINT_GROUPS = ("torso", "right_arm", "left_arm", "head")
"""Joint groups a dance commands, as the SDK names them."""

INTERPOLATIONS = ("hold", "smooth")
"""How control streams joint targets and base commands between decisions (:attr:`DanceContract.target_interpolation`,
:attr:`DanceContract.se2_reference_interpolation`). Any other value is refused: run as "hold", it would stream other
commands than training did."""

LEGACY_COMMAND_VELOCITY_FRACTION = 0.9
"""Bundles without ``control.urdf_velocity_limit`` (before 2026-11-19) commanded this fraction of the URDF limits."""

BASE_VELOCITY_SOURCES = ("pose_difference", "instantaneous")
"""The base velocity a bundle's policy observes (``policy.observation.base_velocity_source``): the base pose
difference over one decision, which the runtime computes and a bundle without the key means, or the simulator's
instantaneous velocity. A policy trained on one of them names it. Policies trained before the key existed (v15 and
older) observed the instantaneous velocity and run on the pose difference, as v15 did on the robot on 2026-11-24:
their bundles leave the key out or, re-exported, name ``pose_difference`` and keep the trained source in
``training.base_velocity_source``. The loader carries the value without judging it: only a control run feeds the
term to the policy, so a bundle with another source still plays back."""

LEGACY_ROBOT_MODEL_VERSION = "v1.2"
"""Hardware version of a bundle without ``robot.model_version`` (exported before 2026-12-27): every dance until then
was made for a v1.2 robot."""

UNVERSIONED_ROBOT_REPORTS = ("", "v1.0")
"""What a robot whose core was built without a hardware version reports as its version (simulator images, development
builds): it says nothing about the hardware, so the operator names the version (``run_dance.py
--robot-model-version``)."""

_HARDWARE_VERSION = re.compile(r"[vV]?(\d+)\.(\d+)(?:\.\d+)?")


def hardware_version(text: str) -> tuple[int, int] | None:
    """``(major, minor)`` of a hardware version such as ``v1.3``, or None for text that is none.

    Wrist, link lengths and ratings change with the minor version, so two robots are the same hardware for a dance
    when these two numbers are equal.
    """
    match = _HARDWARE_VERSION.fullmatch(text.strip())
    return (int(match.group(1)), int(match.group(2))) if match else None


def motion_hardware_version(metadata: object) -> str | None:
    """Hardware version a motion's metadata names (``robot_model.version``, which the retargeter writes since
    2026-12-27), or None for a motion that names none. The loader accepts any JSON as metadata, so anything else
    than that entry reads as none."""
    record = metadata.get("robot_model") if isinstance(metadata, dict) else None
    version = record.get("version") if isinstance(record, dict) else None
    return version if isinstance(version, str) and hardware_version(version) is not None else None


RATE_RATIO_TOLERANCE = 1e-6
"""How far ``rate / decision_rate`` may be from a whole number (both are written as floats)."""

_REQUIRED = object()


def dance_action_size(num_joints: int) -> int:
    """Size of a dance policy's action: one correction per joint, then the base velocity correction."""
    return num_joints + len(BASE_DOF_NAMES)


def dance_observation_term_sizes(num_joints: int, num_offsets: int) -> dict[str, int]:
    """Size of every observation term the runtime builds (``DanceObservationBuilder``), for a bundle's joint count and
    number of reference offsets; the layout of training (``tasks/dance/mdp/observations.py``)."""
    return {
        "phase": 3,
        "reference_joints": num_joints * num_offsets,
        "base_pose_error": 4,
        "base_velocity": len(BASE_DOF_NAMES),
        "reference_base_velocity": len(BASE_DOF_NAMES) * num_offsets,
        "actions": dance_action_size(num_joints),
    }


DANCE_OBSERVATION_TERMS = tuple(dance_observation_term_sizes(0, 0))
"""Observation terms this runtime can build. A bundle uses each at most once, in its own order."""

_REFERENCE_TERMS = ("reference_joints", "reference_base_velocity")
"""Terms that sample the motion at every ``policy.observation.reference_offsets``; without an offset they are empty."""


def _is_number(value: Any) -> bool:
    # JSON true and false would pass as 1 and 0
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class DanceMotion:
    """Reference motion: joint positions and base pose interpolated at any time of the motion.

    The per-frame buffers are read-only: a contract keeps one motion that every session of it shares.
    """

    def __init__(self, path: str | Path, joint_names: tuple[str, ...]):
        try:
            with np.load(path, allow_pickle=False) as data:
                fps = np.asarray(data["fps"], dtype=np.float64)
                names = [str(name) for name in data["dof_names"]]
                positions = np.asarray(data["dof_positions"], dtype=np.float64)
                velocities = (
                    np.asarray(data["dof_velocities"], dtype=np.float64) if "dof_velocities" in data.files else None
                )
                self.metadata = json.loads(str(data["metadata"])) if "metadata" in data.files else {}
        except (OSError, EOFError, KeyError, TypeError, ValueError, zipfile.BadZipFile) as error:
            # np.load opens any file: a text or empty file fails here, an archive without a key on access
            raise ContractError(f"The motion {path} cannot be read: {type(error).__name__}: {error}") from error
        self.fps = float(fps.reshape(())) if fps.size == 1 else math.nan
        if not math.isfinite(self.fps) or self.fps <= 0.0:
            raise ContractError(f"The motion {path} needs one finite fps > 0, not {fps.tolist()}.")
        if positions.ndim != 2 or positions.shape[1] != len(names):
            raise ContractError(
                f"The motion {path} has dof_positions of shape {positions.shape} for {len(names)} dof_names."
            )
        if len(positions) < 2:
            raise ContractError(f"The motion {path} has {len(positions)} frame(s); interpolation needs at least 2.")
        # recorded rollouts carry positions only; differentiate them then
        if velocities is None:
            velocities = np.gradient(positions, 1.0 / self.fps, axis=0)
        elif velocities.shape != positions.shape:
            raise ContractError(
                f"The motion {path} has dof_velocities of shape {velocities.shape}, dof_positions {positions.shape}."
            )
        missing = [name for name in (*joint_names, *BASE_DOF_NAMES) if name not in names]
        if missing:
            raise ContractError(f"The motion {path} lacks {missing}.")
        joints = [names.index(name) for name in joint_names]
        base = [names.index(name) for name in BASE_DOF_NAMES]
        self.joint_pos = positions[:, joints]
        self.joint_vel = velocities[:, joints]
        self.base_pose = positions[:, base]
        self.base_vel_w = velocities[:, base]
        for kind, buffer, columns in (
            ("positions", self.joint_pos, joint_names),
            ("velocities", self.joint_vel, joint_names),
            ("positions", self.base_pose, BASE_DOF_NAMES),
            ("velocities", self.base_vel_w, BASE_DOF_NAMES),
        ):
            bad = ~np.isfinite(buffer)
            if bad.any():
                frame, column = (int(i) for i in np.argwhere(bad)[0])
                raise ContractError(
                    f"The motion {path} has non-finite {kind} of {columns[column]} from frame {frame}"
                    f" ({int(bad.any(axis=1).sum())} of {len(buffer)} frames)."
                )
        yaw = self.base_pose[:, 2]
        cos, sin = np.cos(yaw), np.sin(yaw)
        vw = self.base_vel_w
        self.base_vel_b = np.stack(
            (cos * vw[:, 0] + sin * vw[:, 1], -sin * vw[:, 0] + cos * vw[:, 1], vw[:, 2]), axis=1
        )
        for buffer in (self.joint_pos, self.joint_vel, self.base_pose, self.base_vel_w, self.base_vel_b):
            buffer.flags.writeable = False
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
    base_velocity_source: str = "pose_difference"
    """``policy.observation.base_velocity_source``, see :data:`BASE_VELOCITY_SOURCES`."""


@dataclass
class DanceContract:
    """Settings of a dance bundle. Joint arrays are in :attr:`joint_names` order (the policy's order)."""

    directory: Path
    sha256: str
    task: str
    robot_model: str
    robot_model_version: str
    """Hardware version of the robot the motion and the policy were made for (``robot.model_version``, e.g.
    ``v1.3``); :data:`LEGACY_ROBOT_MODEL_VERSION` for a bundle without it. A robot of another version is refused when
    the runtime connects."""
    joint_names: tuple[str, ...]
    default_joint_position: np.ndarray
    velocity_limit: np.ndarray
    """Velocity limit sent with every joint command [rad/s]."""
    urdf_velocity_limit: np.ndarray
    """The robot's velocity limits [rad/s]; the speed check stops a dance above a multiple of these. Bundles
    without them (before 2026-11-19) sent :data:`LEGACY_COMMAND_VELOCITY_FRACTION` times them, so they are the
    command limits divided by it."""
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
    motion: DanceMotion = field(repr=False)
    """The reference motion, read and checked once by the loader."""
    policy: DancePolicySpec | None
    raw: dict
    target_interpolation: str = "hold"
    """Control: "hold" keeps a decision's joint targets until the next decision (bundles before 2026-11-04);
    "smooth" streams the reference one decision ahead plus the correction interpolated between decisions."""
    se2_reference_interpolation: str = "hold"
    """Control: "hold" keeps a decision's base velocity command until the next decision (bundles before
    2026-11-10); "smooth" streams the reference velocity of each step plus the correction interpolated
    between decisions."""
    joint_torque_limits: dict[str, np.ndarray] = field(default_factory=dict)
    """Optional ``control.joint_torque_limits``: torque limits [N*m] by kind (e.g. ``gear_peak``), one per joint;
    empty for every bundle written so far."""

    def path(self, name: str) -> Path:
        return self.directory / name

    def load_motion(self) -> DanceMotion:
        """The reference motion; the same object for every caller, read once by the loader."""
        return self.motion

    def policy_file(self, backend: str) -> str:
        """The policy file of ``backend``, one that ``policy.files`` lists and so the loader checked against its
        checksum. Pass only this file to ``load_policy``: for a backend not listed it falls back to ``policy.npz`` or
        ``policy.onnx``, which no checksum covers."""
        contract_path = self.path("contract.json")
        if self.policy is None:
            raise ContractError(f"{contract_path} has no policy section; the bundle can only be played back.")
        if backend not in self.policy.files:
            raise ContractError(
                f"{contract_path}: policy.files has no file for the {backend} backend; it lists"
                f" {sorted(self.policy.files)}."
            )
        return self.policy.files[backend]


@dataclass(frozen=True)
class _Section:
    """One JSON object of ``contract.json`` with its dotted path, so that every refusal names the file and the key."""

    file: Path
    data: dict
    prefix: str = ""

    def key(self, name: str) -> str:
        return f"{self.prefix}{name}"

    def error(self, name: str, problem: str) -> ContractError:
        return ContractError(f"{self.file}: {self.key(name)} {problem}.")

    def get(self, name: str, default: Any = _REQUIRED) -> Any:
        if name in self.data:
            return self.data[name]
        if default is _REQUIRED:
            raise self.error(name, "is missing")
        return default

    def section(self, name: str) -> _Section:
        value = self.get(name)
        if not isinstance(value, dict):
            raise self.error(name, f"must be an object, not {value!r}")
        return _Section(self.file, value, f"{self.key(name)}.")

    def text(self, name: str, default: Any = _REQUIRED) -> str:
        value = self.get(name, default)
        if not isinstance(value, str):
            raise self.error(name, f"must be a string, not {value!r}")
        return value

    def choice(self, name: str, choices: tuple[str, ...], default: str) -> str:
        value = self.get(name, default)
        if value not in choices:
            raise self.error(name, f"is {value!r}; this runtime implements {choices}")
        return value

    def number(self, name: str, default: Any = _REQUIRED) -> float:
        value = self.get(name, default)
        if _is_number(value):
            try:
                number = float(value)
            except OverflowError:  # a JSON integer beyond the float range
                number = math.inf
            if math.isfinite(number):
                return number
        raise self.error(name, f"must be a finite number, not {value!r}")

    def positive(self, name: str, default: Any = _REQUIRED) -> float:
        value = self.number(name, default)
        if value <= 0.0:
            raise self.error(name, f"must be > 0, not {value:g}")
        return value

    def array(self, name: str, size: int | None, positive: bool = False) -> np.ndarray:
        """A list of finite numbers, ``size`` of them unless None."""
        value = self.get(name)
        # numpy would also read numeric strings and nested lists
        if not isinstance(value, list) or not all(_is_number(item) for item in value):
            raise self.error(name, f"must be a list of numbers, not {value!r}")
        if size is not None and len(value) != size:
            raise self.error(name, f"needs {size} values, not {value!r}")
        try:
            array = np.asarray(value, dtype=np.float64)
        except OverflowError:  # a JSON integer beyond the float range
            array = np.full(len(value), np.inf)
        if not np.isfinite(array).all():
            raise self.error(name, f"must be finite, not {value!r}")
        if positive and not (array > 0.0).all():
            raise self.error(name, f"must be > 0, not {value!r}")
        return array


def load_dance_contract(bundle_dir: str | Path) -> DanceContract:
    """Read and check a dance bundle and its reference motion; raise :class:`ContractError` on anything wrong."""
    directory = Path(bundle_dir)
    contract_path = directory / "contract.json"
    if not contract_path.is_file():
        raise ContractError(f"No contract.json in {directory}.")
    text = contract_path.read_bytes()
    try:
        raw = json.loads(text)
    except ValueError as error:
        raise ContractError(f"{contract_path} is not valid JSON: {error}") from error
    if not isinstance(raw, dict) or raw.get("schema_version") != DANCE_SCHEMA_VERSION:
        schema = raw.get("schema_version") if isinstance(raw, dict) else None
        raise ContractError(f"{contract_path} is not a dance contract (schema {schema}).")
    root = _Section(contract_path, raw)
    try:
        control = root.section("control")
        joint_names = _joint_names(control)
        motion_file = root.section("motion").text("file")
        policy = _policy_spec(root.section("policy"), len(joint_names)) if raw.get("policy") else None
        _check_files(root, directory, motion_file, policy)
        return _contract(root, control, joint_names, directory, text, motion_file, policy)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        # a value of an unexpected type that no check above names
        raise ContractError(f"{contract_path}: {type(error).__name__}: {error}") from error


def check_dance_policy(contract: DanceContract, policy) -> None:
    """Refuse a policy whose input or output size is not what the contract builds and maps.

    Run before connecting: otherwise the first decision fails after the posture move, with the stream open.
    """
    contract_path = contract.path("contract.json")
    if contract.policy is None:
        raise ContractError(f"{contract_path} has no policy section; the bundle can only be played back.")
    num_joints = len(contract.joint_names)
    for kind, actual, needed, basis in (
        ("observation", policy.observation_dim, contract.policy.observation_size, "policy.observation.terms"),
        ("action", policy.action_dim, dance_action_size(num_joints), f"{num_joints} joints and 3 base axes"),
    ):
        if actual != needed:
            raise ContractError(
                f"The policy of {contract.directory} has {actual} {kind} values; {contract_path} needs {needed}"
                f" ({basis})."
            )


def _joint_names(control: _Section) -> tuple[str, ...]:
    names = control.get("joint_names")
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        raise control.error("joint_names", f"must be a list of joint names, not {names!r}")
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise control.error("joint_names", f"repeats {repeated}")
    return tuple(names)


def _check_files(root: _Section, directory: Path, motion_file: str, policy: DancePolicySpec | None) -> None:
    """Every listed file must match its checksum, and every file the runtime reads must be listed."""
    checksums = root.get("sha256", {})
    if not isinstance(checksums, dict):
        raise root.error("sha256", f"must be an object, not {checksums!r}")
    for name, expected in checksums.items():
        path = directory / name
        if not path.is_file():
            raise ContractError(f"Bundle file is missing: {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ContractError(f"Bundle file does not match its checksum: {path}")
    for name in (motion_file, *(policy.files.values() if policy is not None else ())):
        if name not in checksums:
            raise root.error(
                "sha256",
                f"has no checksum for {name}; every motion and policy file needs one. Export the bundle again,"
                " or make a playback bundle with tools/make_playback_bundle.py",
            )


def _policy_spec(spec: _Section, num_joints: int) -> DancePolicySpec:
    # empty: the caller supplies the policy (the session tests); run_dance then has none, and control refuses to start
    files = spec.get("files")
    if not isinstance(files, dict) or not all(isinstance(name, str) for name in files.values()):
        raise spec.error("files", f"must map backend names to file names, not {files!r}")
    default_backend = spec.text("default_backend", "numpy")
    if files and default_backend not in files:
        raise spec.error("default_backend", f"is {default_backend!r}; policy.files has no file for it")
    observation = spec.section("observation")
    offsets = tuple(observation.array("reference_offsets", None).tolist())
    sizes = dance_observation_term_sizes(num_joints, len(offsets))
    entries = observation.get("terms")
    if not isinstance(entries, list):
        raise observation.error("terms", f"must be a list, not {entries!r}")
    terms: list[tuple[str, int]] = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise observation.error(f"terms[{i}]", f"must be an object, not {entry!r}")
        term = _Section(observation.file, entry, f"{observation.key('terms')}[{i}].")
        name, size = term.text("name"), term.get("size")
        if name not in sizes:
            raise term.error("name", f"is {name!r}; this runtime builds {DANCE_OBSERVATION_TERMS}")
        if name in dict(terms):
            raise term.error("name", f"repeats {name!r}")
        if isinstance(size, bool) or size != sizes[name]:
            raise term.error("size", f"is {size!r}; {name} has {sizes[name]} values for this bundle")
        terms.append((name, sizes[name]))
    sampled = [name for name, _ in terms if name in _REFERENCE_TERMS]
    if sampled and not offsets:
        raise observation.error("reference_offsets", f"is empty; {sampled} need at least one offset")
    action = spec.section("action")
    return DancePolicySpec(
        files=dict(files),
        default_backend=default_backend,
        observation_terms=tuple(terms),
        observation_size=sum(size for _, size in terms),
        reference_offsets=offsets,
        joint_scale=action.number("joint_scale"),
        base_scale=action.array("base_scale", len(BASE_DOF_NAMES)),
        base_velocity_source=observation.text("base_velocity_source", "pose_difference"),
    )


def _contract(
    root: _Section,
    control: _Section,
    joint_names: tuple[str, ...],
    directory: Path,
    text: bytes,
    motion_file: str,
    policy: DancePolicySpec | None,
) -> DanceContract:
    se2 = control.section("se2")
    n = len(joint_names)
    velocity_limit = control.array("velocity_limit", n, positive=True)
    urdf_velocity_limit = (
        control.array("urdf_velocity_limit", n, positive=True)
        if "urdf_velocity_limit" in control.data
        else velocity_limit / LEGACY_COMMAND_VELOCITY_FRACTION
    )
    if np.any(velocity_limit > urdf_velocity_limit + 1e-6):
        raise control.error("velocity_limit", "exceeds the URDF velocity limits")
    rate, decision_rate = control.positive("rate"), control.positive("decision_rate")
    ratio = rate / decision_rate
    if round(ratio) < 1 or abs(ratio - round(ratio)) > RATE_RATIO_TOLERANCE:
        raise control.error(
            "decision_rate", f"{decision_rate:g} Hz does not divide control.rate {rate:g} Hz into whole stream steps"
        )
    cutoff = control.get("cutoff_frequency", None)
    # null or 0 means no wheel speed limit; a limit needs the wheel geometry it is converted with
    if se2.get("wheel_speed_limit", None) not in (None, 0):
        for key in ("wheel_speed_limit", "wheel_radius", "mecanum_lever"):
            se2.positive(key)
    torque_limits = control.get("joint_torque_limits", {})
    if not isinstance(torque_limits, dict):
        raise control.error("joint_torque_limits", f"must be an object, not {torque_limits!r}")
    torque_section = _Section(control.file, torque_limits, f"{control.key('joint_torque_limits')}.")
    robot = root.section("robot")
    robot_model_version = robot.text("model_version", LEGACY_ROBOT_MODEL_VERSION)
    if hardware_version(robot_model_version) is None:
        raise robot.error("model_version", f"is {robot_model_version!r}, not a hardware version such as 'v1.2'")
    motion = DanceMotion(directory / motion_file, joint_names)
    # a motion that names its hardware version must be the bundle's: one of them was put together by hand otherwise
    motion_version = motion_hardware_version(motion.metadata)
    if motion_version is not None and hardware_version(motion_version) != hardware_version(robot_model_version):
        raise robot.error(
            "model_version",
            f"is {robot_model_version!r} (a contract without it is {LEGACY_ROBOT_MODEL_VERSION}), but the motion"
            f" {motion_file} was retargeted for {motion_version}",
        )
    return DanceContract(
        directory=directory,
        sha256=hashlib.sha256(text).hexdigest(),
        task=root.text("task", ""),
        robot_model=robot.text("model"),
        robot_model_version=robot_model_version,
        joint_names=joint_names,
        default_joint_position=control.array("default_joint_position", n),
        velocity_limit=velocity_limit,
        urdf_velocity_limit=urdf_velocity_limit,
        acceleration_limit=control.array("acceleration_limit", n, positive=True),
        minimum_time=control.positive("minimum_time"),
        cutoff_frequency=None if cutoff is None else control.positive("cutoff_frequency"),
        control_hold_time=control.positive("control_hold_time", 1.0),
        max_target_lead=control.positive("max_target_lead"),
        target_interpolation=control.choice("target_interpolation", INTERPOLATIONS, "hold"),
        rate=rate,
        decision_rate=decision_rate,
        se2_velocity_limit=se2.array("velocity_limit", 3, positive=True),
        se2_acceleration_limit=se2.array("acceleration_limit", 3, positive=True),
        se2_minimum_time=se2.positive("minimum_time"),
        se2_hold_time=se2.positive("hold_time"),
        se2_reference_interpolation=se2.choice("reference_interpolation", INTERPOLATIONS, "hold"),
        motion_file=motion_file,
        motion=motion,
        policy=policy,
        raw=root.data,
        joint_torque_limits={kind: torque_section.array(kind, n, positive=True) for kind in sorted(torque_limits)},
    )
