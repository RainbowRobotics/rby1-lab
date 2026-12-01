# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared fixtures: the bundle under test and the robot model the fake robot uses.

The tests run against a real exported bundle. Set ``RBY1_REACH_BUNDLE`` to choose one; otherwise
the newest directory under ``bundles/`` is used. Tests that need a bundle are skipped without one,
and tests that need the robot description are skipped outside the rby1_lab repository.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from rby1_reach_runtime.contract import SUPPORTED_SCHEMA_VERSIONS, load_contract
from rby1_reach_runtime.kinematics import RobotKinematics
from rby1_reach_runtime.policy import load_policy
from rby1_reach_runtime.workspace import Workspace

DEPLOY_DIR = Path(__file__).resolve().parents[1]
URDF_PATH = DEPLOY_DIR.parent / "src/rby1_lab/assets/data/robots/rby1/urdf/rby1_m_v1.2.urdf"


def _bundle_mode(path: Path) -> str | None:
    """Controller mode of a bundle this runtime reads, or None for other contract versions."""
    raw = json.loads((path / "contract.json").read_text())
    if raw.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        return None
    return raw.get("control", {}).get("mode", "position")


def find_bundle() -> Path | None:
    """Return the bundle directory to test against.

    ``RBY1_REACH_BUNDLE`` names one; otherwise the newest bundle of the controller mode in
    ``RBY1_REACH_BUNDLE_MODE`` (default ``position``) is used.
    """
    if os.environ.get("RBY1_REACH_BUNDLE"):
        return Path(os.environ["RBY1_REACH_BUNDLE"])
    mode = os.environ.get("RBY1_REACH_BUNDLE_MODE", "position")
    bundles = [
        path
        for path in (DEPLOY_DIR / "bundles").glob("*")
        if (path / "contract.json").is_file() and _bundle_mode(path) == mode
    ]
    return max(bundles, key=lambda path: path.stat().st_mtime) if bundles else None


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
