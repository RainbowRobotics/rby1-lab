# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pinocchio collision model of the RB-Y1 from the capsules of its URDF.

urdfdom cannot parse ``<capsule>``, so Pinocchio's URDF loader drops the robot's collision shapes. They
are the shapes the robot's own model (rby1-sdk) uses for its self-collision check, so they are read here
and built as Coal capsules on the frames of their links.
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree

import coal
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

MOVING_PREFIXES = ("link_right_arm_", "link_left_arm_", "link_head_")
"""Links whose collisions with the rest of the robot are avoided (the torso does not touch itself)."""


def build_collision_model(model: pin.Model, urdf: Path) -> tuple[pin.GeometryModel, list[str]]:
    """Capsules of the URDF on the frames of ``model``, and pairs between moving links and the others.

    Pairs of links that share a joint are skipped, as in the robot's check.
    """
    geometry = pin.GeometryModel()
    root = ElementTree.parse(urdf).getroot()
    parent_of = {j.find("child").get("link"): j.find("parent").get("link") for j in root.findall("joint")}
    links = []
    for link in root.findall("link"):
        name = link.get("name")
        if not model.existFrame(name):
            continue
        frame_id = model.getFrameId(name)
        frame = model.frames[frame_id]
        for k, collision in enumerate(link.findall("collision")):
            capsule = collision.find("geometry/capsule")
            if capsule is None:
                continue
            origin = collision.find("origin")
            xyz = np.array([float(v) for v in (origin.get("xyz") if origin is not None else "0 0 0").split()])
            rpy = [float(v) for v in (origin.get("rpy") if origin is not None else "0 0 0").split()]
            local = pin.SE3(Rotation.from_euler("xyz", rpy).as_matrix(), xyz)
            shape = coal.Capsule(float(capsule.get("radius")), float(capsule.get("length")))
            placement = frame.placement * local
            geometry.addGeometryObject(pin.GeometryObject(f"{name}_{k}", frame.parentJoint, frame_id, placement, shape))
            links.append(name)
    names = [g.name.rsplit("_", 1)[0] for g in geometry.geometryObjects]
    pairs = []
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            b = names[j]
            if a == b or parent_of.get(a) == b or parent_of.get(b) == a:
                continue
            if not (a.startswith(MOVING_PREFIXES) or b.startswith(MOVING_PREFIXES)):
                continue
            # arm links of one side against each other: kinematically too close to matter
            side_a, side_b = a.split("_")[1] if "arm" in a else a, b.split("_")[1] if "arm" in b else b
            if "arm" in a and "arm" in b and side_a == side_b:
                continue
            # the shoulder links sit in the chest capsule by construction (1.5 cm at any pose); the robot's
            # own check does not compare them either
            if {a, b} & {"link_torso_5"} and any(
                n.startswith(("link_right_arm_", "link_left_arm_")) and n[-1] in "01" for n in (a, b)
            ):
                continue
            geometry.addCollisionPair(pin.CollisionPair(i, j))
            pairs.append(f"{a}-{b}")
    return geometry, pairs
