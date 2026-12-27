# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pinocchio collision model of the RB-Y1 from the capsules of its URDF.

urdfdom cannot parse ``<capsule>``, so Pinocchio's URDF loader drops the robot's collision shapes. They
are the shapes the robot's own model (rby1-sdk) uses for its self-collision check, so they are read here
and built as Coal capsules on the frames of their links.

What the shapes cover (Model M v1.2): 17 capsules on torso_0-2, torso_4-5 and arm_0-5 of each arm. The
``link_*_arm_5`` capsule (radius 7.5 cm, on the arm_6 axis) holds arm_6 and the closed gripper, which have none of
their own. The head, the base and torso_3 have no capsule: nothing keeps an arm off them
(:func:`links_without_capsule`).

Model M v1.3: its roll joint swings the hand out of the ``link_*_arm_5`` capsule, so its registry entry adds a capsule
on each ``link_*_arm_6`` (``rby1_lab.assets.rby1_models``), which is built here after the URDF's.
"""

from __future__ import annotations

import sys
from pathlib import Path
from xml.etree import ElementTree

import coal
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

try:
    from rby1_lab.assets import rby1_models
except ModuleNotFoundError:
    # a checkout without the package installed: the registry is a standard-library file in its source tree
    sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))
    from rby1_lab.assets import rby1_models

ARM_PREFIXES = ("link_right_arm_", "link_left_arm_")
"""The links of each arm: a model without a capsule on either arm leaves that arm unprotected."""

MOVING_PREFIXES = (*ARM_PREFIXES, "link_head_")
"""Links whose capsules are paired with the rest of the robot (the torso does not touch itself). The URDF has no capsule
on the head links, so the head prefix makes no pair today: it is here for a head shape."""


def _capsule_collisions(link: ElementTree.Element) -> list[ElementTree.Element]:
    """The ``<collision>`` elements of a URDF link whose geometry is a capsule."""
    return [c for c in link.findall("collision") if c.find("geometry/capsule") is not None]


def links_without_capsule(urdf: Path, prefixes: tuple[str, ...] = MOVING_PREFIXES) -> list[str]:
    """Links of the URDF whose names start with one of ``prefixes`` and that have no capsule, sorted by name.

    These links are not kept clear by the self-collision barrier unless another capsule holds them: on Model M v1.2
    ``link_*_arm_6`` lies inside the ``link_*_arm_5`` capsule, the head links inside none. A capsule the URDF's
    hardware version adds (``rby1_models.extra_capsules``) counts as the link's own.
    """
    root = ElementTree.parse(urdf).getroot()
    added = {capsule.link for capsule in rby1_models.extra_capsules(urdf)}
    return sorted(
        link.get("name")
        for link in root.findall("link")
        if link.get("name", "").startswith(prefixes) and not _capsule_collisions(link) and link.get("name") not in added
    )


def build_collision_model(model: pin.Model, urdf: Path) -> tuple[pin.GeometryModel, list[str]]:
    """Capsules of the URDF on the frames of ``model``, followed by those its hardware version adds
    (``rby1_models.extra_capsules``), and pairs between moving links and the others.

    Pairs of links that share a joint are skipped, as in the robot's check.

    Raises:
        ValueError: An arm has no capsule on any of its links in ``model``: the barrier could not keep it clear.
    """
    geometry = pin.GeometryModel()
    root = ElementTree.parse(urdf).getroot()
    parent_of = {j.find("child").get("link"): j.find("parent").get("link") for j in root.findall("joint")}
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
    for extra in rby1_models.extra_capsules(urdf):
        if not model.existFrame(extra.link):
            continue
        frame_id = model.getFrameId(extra.link)
        frame = model.frames[frame_id]
        local = pin.SE3(Rotation.from_euler("xyz", extra.rpy).as_matrix(), np.array(extra.xyz))
        # "extra" keeps the name apart from a URDF capsule of the same link, whose index is a number
        geometry.addGeometryObject(
            pin.GeometryObject(
                f"{extra.link}_extra",
                frame.parentJoint,
                frame_id,
                frame.placement * local,
                coal.Capsule(extra.radius, extra.length),
            )
        )
    names = [g.name.rsplit("_", 1)[0] for g in geometry.geometryObjects]
    # before the first frame: without shapes an arm would pass through the torso unnoticed
    bare = [prefix for prefix in ARM_PREFIXES if not any(name.startswith(prefix) for name in names)]
    if bare:
        raise ValueError(
            f"{urdf} has no <capsule> collision on the {' and '.join(bare)} links: the self-collision barrier cannot"
            f" keep {'that arm' if len(bare) == 1 else 'the arms'} clear"
        )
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
