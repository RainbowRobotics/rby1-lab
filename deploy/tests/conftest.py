# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared fixtures: the bundle under test and the robot model the fake robot uses.

The tests run against a real exported bundle. Set ``RBY1_REACH_BUNDLE`` to choose one; otherwise
the bundle under ``bundles/`` that was exported last (contract ``created``) is used. Tests that need a
bundle are skipped without one, and tests that need the robot description are skipped outside the
rby1_lab repository.

The dance tests use a playback bundle made from the repository's test motion (``dance_bundle``), the
Model M and Model A robot models (``dance_dynamics``, ``dance_dynamics_a``) and the writers of synthetic
bundle files (``dance_files``).
"""

import calendar
import datetime
import functools
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rby1_reach_runtime.contract import SUPPORTED_SCHEMA_VERSIONS, load_contract
from rby1_reach_runtime.kinematics import RobotKinematics
from rby1_reach_runtime.policy import load_policy
from rby1_reach_runtime.workspace import Workspace

DEPLOY_DIR = Path(__file__).resolve().parents[1]
URDF_PATH = DEPLOY_DIR.parent / "src/rby1_lab/assets/data/robots/rby1/urdf/rby1_m_v1.2.urdf"
URDF_PATH_A = DEPLOY_DIR.parent / "src/rby1_lab/assets/data/robots/rby1/urdf/rby1_a_v1.2.urdf"
DANCE_MOTION = DEPLOY_DIR.parent / "src/rby1_lab/assets/data/motions/test_groove.npz"


def _bundle_mode(path: Path) -> str | None:
    """Controller mode of a bundle this runtime reads, or None for other contract versions."""
    raw = json.loads((path / "contract.json").read_text())
    if raw.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        return None
    return raw.get("control", {}).get("mode", "position")


def _bundle_created(path: Path) -> float:
    """Export time of a bundle [s since the epoch, UTC], from its contract's ``created`` (a time without an offset
    is read as UTC); a contract without one sorts before every other."""
    try:
        created = datetime.datetime.fromisoformat(str(json.loads((path / "contract.json").read_text())["created"]))
    except (KeyError, ValueError):
        return -math.inf
    return float(calendar.timegm(created.utctimetuple()))


def find_bundle() -> Path | None:
    """Return the bundle directory to test against.

    ``RBY1_REACH_BUNDLE`` names one; otherwise the bundle of the controller mode in ``RBY1_REACH_BUNDLE_MODE``
    (default ``position``) that was exported last is used: the contract's ``created``, not the directory's
    modification time, which is the checkout time for every bundle of a fresh clone.
    """
    if os.environ.get("RBY1_REACH_BUNDLE"):
        return Path(os.environ["RBY1_REACH_BUNDLE"])
    mode = os.environ.get("RBY1_REACH_BUNDLE_MODE", "position")
    bundles = [
        path
        for path in (DEPLOY_DIR / "bundles").glob("*")
        if (path / "contract.json").is_file() and _bundle_mode(path) == mode
    ]
    return max(bundles, key=lambda path: (_bundle_created(path), path.name)) if bundles else None


@pytest.fixture(scope="session")
def bundle_dir() -> Path:
    path = find_bundle()
    if path is None:
        pytest.skip("no policy bundle: export one or set RBY1_REACH_BUNDLE")
    return path


@pytest.fixture(scope="session")
def contract(bundle_dir):
    return load_contract(bundle_dir)


@pytest.fixture(scope="session")
def trace(contract):
    with np.load(contract.path("trace.npz")) as data:
        return {key: data[key] for key in data.files}


@pytest.fixture(scope="session")
def workspace(contract):
    return Workspace(contract.path(contract.workspace_file))


@pytest.fixture()
def policy(contract):
    return load_policy(contract.directory, "numpy", contract.policy_files)


@pytest.fixture(scope="session")
def dynamics(contract):
    rby1_sdk = pytest.importorskip("rby1_sdk")
    if not URDF_PATH.is_file():
        pytest.skip(f"robot description not found: {URDF_PATH}")
    robot_class = getattr(rby1_sdk.dynamics, f"Robot_{len(contract.joint_names)}")
    return robot_class(rby1_sdk.dynamics.load_robot_from_urdf(str(URDF_PATH), contract.command_frame))


@pytest.fixture()
def kinematics(contract, dynamics):
    return RobotKinematics(
        dynamics,
        contract.joint_names,
        contract.command_frame,
        contract.command_body,
        contract.policy_frame,
        body_offset=contract.command_body_offset,
    )


@pytest.fixture()
def position_bundle(contract):
    """Skip a test that describes the joint position controller when the bundle under test is an impedance one."""
    if contract.controller != "position":
        pytest.skip("describes the joint position controller; the bundle under test runs the impedance controller")


@pytest.fixture(scope="session")
def dance_bundle(tmp_path_factory) -> Path:
    """Playback bundle (no policy) of the test motion, made by the tool users run."""
    if not DANCE_MOTION.is_file():
        pytest.skip(f"no test motion: {DANCE_MOTION}")
    out = tmp_path_factory.mktemp("dance_bundle") / "dance"
    tool = DEPLOY_DIR / "tools/make_playback_bundle.py"
    subprocess.run(
        [sys.executable, str(tool), "--motion", str(DANCE_MOTION), "--output", str(out)],
        check=True,
        capture_output=True,
    )
    return out


@pytest.fixture(scope="session")
def dance_dynamics():
    """Model M robot model, whole body, in the base frame."""
    rby1_sdk = pytest.importorskip("rby1_sdk")
    if not URDF_PATH.is_file():
        pytest.skip(f"robot description not found: {URDF_PATH}")
    return rby1_sdk.dynamics.Robot_26(rby1_sdk.dynamics.load_robot_from_urdf(str(URDF_PATH), "base"))


@pytest.fixture(scope="session")
def dance_dynamics_a():
    """Model A robot model, whole body, in the base frame."""
    rby1_sdk = pytest.importorskip("rby1_sdk")
    if not URDF_PATH_A.is_file():
        pytest.skip(f"robot description not found: {URDF_PATH_A}")
    return rby1_sdk.dynamics.Robot_24(rby1_sdk.dynamics.load_robot_from_urdf(str(URDF_PATH_A), "base"))


DANCE_JOINT_NAMES = (
    *(f"torso_{i}" for i in range(6)),
    *(f"right_arm_{i}" for i in range(7)),
    *(f"left_arm_{i}" for i in range(7)),
    "head_0",
    "head_1",
)
"""Joints of a Model M dance bundle, in the order the bundle tools write them."""


def dance_motion_arrays(
    frames: int = 50, fps: float = 50.0, joint_names=DANCE_JOINT_NAMES, metadata: dict | None = None
) -> dict[str, np.ndarray]:
    """Arrays of a short, smooth motion in the dance task's format: the joints, then base_x, base_y, base_yaw.

    Each column swings 0.1 rad (or m) at 0.5 Hz with its own phase, so that no two columns are equal.
    """
    names = [*joint_names, "base_x", "base_y", "base_yaw"]
    t = np.arange(frames)[:, None] / fps
    positions = 0.1 * np.sin(np.pi * t + np.arange(len(names)))
    arrays = {
        "fps": np.array(fps, dtype=np.float32),
        "dof_names": np.array(names),
        "dof_positions": positions.astype(np.float32),
        "dof_velocities": (0.1 * np.pi * np.cos(np.pi * t + np.arange(len(names)))).astype(np.float32),
    }
    if metadata is not None:
        arrays["metadata"] = np.array(json.dumps(metadata))
    return arrays


def write_motion(path: Path, arrays: dict | None = None) -> Path:
    """Write a motion file; ``arrays`` default to :func:`dance_motion_arrays`."""
    with open(path, "wb") as file:
        np.savez(file, **(dance_motion_arrays() if arrays is None else arrays))
    return path


@functools.cache
def _playback_tool():
    """``tools/make_playback_bundle.py``, whose control block every playback bundle carries."""
    spec = importlib.util.spec_from_file_location("make_playback_bundle", DEPLOY_DIR / "tools/make_playback_bundle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rewrite_checksums(directory: Path) -> None:
    """Make the checksums of ``contract.json`` match the files as they are now."""
    raw = json.loads((directory / "contract.json").read_text())
    raw["sha256"] = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in raw["sha256"]}
    (directory / "contract.json").write_text(json.dumps(raw, indent=2))


def write_playback_bundle(directory: Path, motion: Path | None = None, control: dict | None = None) -> Path:
    """A playback bundle as ``tools/make_playback_bundle.py`` writes it, of ``motion`` (default: a short synthetic one)
    with ``control`` (default: the tool's control block)."""
    directory.mkdir(parents=True)
    if motion is None:
        write_motion(directory / "motion.npz")
    else:
        (directory / "motion.npz").write_bytes(Path(motion).read_bytes())
    contract = {
        "schema_version": 4,
        "created": "2026-12-01T00:00:00",
        "task": "Rby1Lab-Dance-RBY1-M (playback)",
        "robot": {"model": "m"},
        "motion": {"file": "motion.npz", "source": "synthetic" if motion is None else str(motion)},
        "control": _playback_tool().control_block() if control is None else control,
        "policy": None,
        "sha256": {"motion.npz": hashlib.sha256((directory / "motion.npz").read_bytes()).hexdigest()},
    }
    (directory / "contract.json").write_text(json.dumps(contract, indent=2))
    return directory


def write_policy_npz(path: Path, observation_size: int, action_size: int, hidden=(32, 32), seed: int = 0) -> Path:
    """Weights of a small ELU network in the layout of ``policy.npz`` (``NumpyPolicy``)."""
    rng = np.random.default_rng(seed)
    sizes = [observation_size, *hidden, action_size]
    arrays = {}
    for i, (inputs, outputs) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        arrays[f"weight_{i}"] = (rng.standard_normal((outputs, inputs)) / np.sqrt(inputs)).astype(np.float32)
        arrays[f"bias_{i}"] = np.zeros(outputs, dtype=np.float32)
    with open(path, "wb") as file:
        np.savez(file, activation=np.array("elu"), **arrays)
    return path


@pytest.fixture(scope="session")
def dance_files():
    """Writers of synthetic dance bundle files (motion, playback bundle, policy weights) for tests that change them."""
    return SimpleNamespace(
        joint_names=DANCE_JOINT_NAMES,
        motion_arrays=dance_motion_arrays,
        write_motion=write_motion,
        write_playback_bundle=write_playback_bundle,
        write_policy_npz=write_policy_npz,
        rewrite_checksums=rewrite_checksums,
    )
