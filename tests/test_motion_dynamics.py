# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The dynamics of a motion live in tools/dance/motion_dynamics.py and stay importable from motion_io."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_DANCE_DIR = Path(__file__).resolve().parents[1] / "tools" / "dance"
sys.path.insert(0, str(TOOLS_DANCE_DIR))

import motion_dynamics  # noqa: E402
import motion_io  # noqa: E402

MOVED_NAMES = (
    "JOINT_NAMES",
    "SUPPORT_POLYGON",
    "ZMP_WINDOW",
    "COULOMB_VELOCITY",
    "drive_torque",
    "support_incenter",
    "support_edge_distances",
    "support_reaction",
    "_floating_motion",
    "_derivatives",
    "joint_derivatives",
    "one_step_accelerations",
    "link_torques",
    "floating_motion",
    "support_zmp",
)
"""Every name motion_dynamics defines, the private ones included: the retargeter, the torque shaping stage, the motion
tools and the tests import them from motion_io."""


def _top_level_names(path: Path) -> set[str]:
    """Functions, classes and assigned names (annotated and unpacked ones too) at the top level of a module's source."""
    names = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(name.id for target in targets for name in ast.walk(target) if isinstance(name, ast.Name))
    return names


@pytest.mark.unit
def test_motion_io_reexports_the_moved_names():
    assert _top_level_names(TOOLS_DANCE_DIR / "motion_dynamics.py") == set(MOVED_NAMES)
    for name in MOVED_NAMES:
        assert getattr(motion_io, name) is getattr(motion_dynamics, name), name
    # a second definition left in motion_io would shadow the import, and the two modules could drift apart
    assert not _top_level_names(TOOLS_DANCE_DIR / "motion_io.py") & set(MOVED_NAMES)
    for name in MOVED_NAMES:
        if callable(getattr(motion_dynamics, name)):
            assert getattr(motion_dynamics, name).__module__ == "motion_dynamics", name


@pytest.mark.unit
def test_moved_defaults_are_the_constants_motion_io_names():
    # a caller that passes motion_io's constant and one that relies on the default must get the same support polygon,
    # window and joint order: identity, since an equal copy could later be edited on its own
    (incenter_polygon,) = motion_dynamics.support_incenter.__defaults__
    (edge_polygon,) = motion_dynamics.support_edge_distances.__defaults__
    (zmp_window,) = motion_dynamics.support_zmp.__defaults__
    (drive_joint_names,) = motion_io.drive_parameters.__defaults__
    assert incenter_polygon is motion_io.SUPPORT_POLYGON
    assert edge_polygon is motion_io.SUPPORT_POLYGON
    assert zmp_window is motion_io.ZMP_WINDOW
    assert drive_joint_names is motion_dynamics.JOINT_NAMES


@pytest.mark.unit
@pytest.mark.kitless
def test_motion_dynamics_imports_nothing_of_motion_io():
    # motion_io imports motion_dynamics: an import back would be a cycle, and the drive data stays motion_io's
    code = "\n".join(
        (
            "import json, sys",
            f"sys.path.insert(0, {str(TOOLS_DANCE_DIR)!r})",
            "import motion_dynamics",
            "print(json.dumps(sorted(m for m in ('motion_io', 'rby1_lab', 'isaaclab', 'torch') if m in sys.modules)))",
        )
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    assert json.loads(result.stdout.splitlines()[-1]) == []
