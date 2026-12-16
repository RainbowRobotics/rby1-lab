# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Joint ranges the RB-Y1's core enforces, for every tool that builds a model from the URDF copies.

The reference URDF can be newer than the robot's core and wider than it on some joints (``right_arm_6``, ``torso_5``,
the head): a motion or a pose inside the wider range can be one the robot refuses. ``tools/assets/build_rby1_usd.py``
writes the core's narrower ranges next to the URDF copies (:data:`CORE_LIMITS_FILE`) and sets the USD assets to them.
The tools read them here, one reader and one narrowing rule (:func:`apply_core_joint_limits`): the dance tools
(``tools/dance/motion_io.py``), the workspace tools (``tools/workspace/build_reach_bank.py`` and the tools on its
loader) and ``scripts/check_robot.py``.

This module uses the standard library only, like :mod:`rby1_lab.assets.rby1_drive_data`: ``rby1_lab.assets.robots``
imports Isaac Lab, and the tools run without it. :func:`apply_core_joint_limits` takes a Pinocchio model without
importing Pinocchio.
"""

from __future__ import annotations

import functools
import json
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pinocchio as pin

CORE_LIMITS_FILE = "core_joint_limits.json"
"""File next to the URDF copies with the ranges the robot's core enforces where they are narrower than the copies'
(written by ``tools/assets/build_rby1_usd.py``)."""


def core_joint_limits(urdf: str | Path) -> dict[str, tuple[float, float]]:
    """Ranges [rad] the robot's core enforces where they are narrower than the URDF's (empty if none are listed).

    A URDF that :data:`CORE_LIMITS_FILE` does not list warns once (:func:`core_limits_listed`). The dict is cached
    per URDF file and shared by every caller: copy it before a change.
    """
    listed = _listed_core_joint_limits(Path(urdf).resolve())
    # the cached dict itself also when it is empty: callers compare by identity
    return {} if listed is None else listed


def core_limits_listed(urdf: str | Path) -> bool:
    """Whether :data:`CORE_LIMITS_FILE` next to the URDF lists it, so :func:`apply_core_joint_limits` keeps a model
    of it to the core's ranges."""
    return _listed_core_joint_limits(Path(urdf).resolve()) is not None


@functools.cache
def _listed_core_joint_limits(urdf: Path) -> dict[str, tuple[float, float]] | None:
    """Core ranges of a resolved URDF path; None if the file next to it does not list it."""
    path = urdf.parent / CORE_LIMITS_FILE
    listed = json.loads(path.read_text())["limits"] if path.exists() else {}
    if urdf.name not in listed:
        # Warned inside the cache: once per URDF, whatever the warnings filter. The callers that reach here differ
        # (load_model, check_motion, ...), so no stack level points at the user's call: the message names the file.
        warnings.warn(
            f"no core joint ranges listed for {urdf} in {CORE_LIMITS_FILE}: the URDF's ranges are used, which can be"
            " wider than what the robot's core accepts",
            stacklevel=1,
        )
        return None
    return {name: (float(lower), float(upper)) for name, (lower, upper) in listed[urdf.name].items()}


def apply_core_joint_limits(model: pin.Model, urdf: str | Path) -> pin.Model:
    """Narrow a model's joint ranges to those the robot's core enforces, in place, and return the model.

    Each joint the core lists keeps the narrower bound at either end, the model's or the core's
    (:func:`core_joint_limits`); a URDF that :data:`CORE_LIMITS_FILE` does not list keeps its own ranges. This only
    narrows: the USD builder's function of the same name (``tools/assets/build_rby1_usd.py``) sets the assets' ranges
    to the reference URDF's within the core's, which also widens a narrower vendor range.

    Args:
        model: Pinocchio model built from ``urdf`` (fixed or free base): its joint ids and position limits are used.
        urdf: The URDF the model was built from; the core's ranges are looked up by its file.
    """
    for name, (lower, upper) in core_joint_limits(urdf).items():
        index = model.joints[model.getJointId(name)].idx_q
        model.lowerPositionLimit[index] = max(model.lowerPositionLimit[index], lower)
        model.upperPositionLimit[index] = min(model.upperPositionLimit[index], upper)
    return model
