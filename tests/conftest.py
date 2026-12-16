# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fixtures shared by the test modules."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest

URDF_DIR = Path(__file__).resolve().parents[1] / "src/rby1_lab/assets/data/robots/rby1/urdf"

OLDER_CORE_RANGES = {
    "head_0": (-1.57, 1.57),
    "head_1": (-1.57, 1.57),
    "left_arm_6": (-math.radians(155.0), math.radians(155.0)),
    "right_arm_6": (-math.radians(155.0), math.radians(155.0)),
    "torso_5": (-math.radians(135.0), math.radians(135.0)),
}
"""Ranges [rad] a core before v0.12.0 (rby1-sdk 300a585) enforces where the reference URDF is wider."""


@pytest.fixture
def older_core_urdf_dir(tmp_path: Path) -> Path:
    """Copies of the reference URDFs next to a ``core_joint_limits.json`` of a core before v0.12.0.

    The shipped file lists no narrower range since the core moved to the reference URDF's rby1-sdk release; the
    narrowing the tools apply for a robot on an older core is tested on these copies.
    """
    directory = tmp_path / "older_core_urdf"
    directory.mkdir()
    names = [shutil.copy(urdf, directory / urdf.name).name for urdf in sorted(URDF_DIR.glob("*.urdf"))]
    limits = {name: {joint: list(limits) for joint, limits in OLDER_CORE_RANGES.items()} for name in names}
    (directory / "core_joint_limits.json").write_text(json.dumps({"limits": limits}))
    return directory
