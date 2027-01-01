# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Self-collision distances of the RB-Y1 from the capsules of its URDF, batched in torch.

The capsules are the shapes the robot's own model (rby1-sdk) uses for its self-collision check, and the
ones the retargeting tool keeps apart (``tools/dance/collision_model.py``, same pair rules). Simulated
self-collision stays off: the collision shapes of the assets overlap at rest.

What they cover in the v1.2 URDF copies of this repository (``rby1_m_v1.2.urdf``, which the task and the retargeter
read, and ``rby1_a_v1.2.urdf``): 17 capsules, on ``link_torso_0/1/2/4/5`` and on ``link_right_arm_0`` to
``link_right_arm_5`` and ``link_left_arm_0`` to ``link_left_arm_5``, in 92 checked pairs. The ``link_*_arm_5``
capsule (radius 0.075 m, axis from +0.025 to -0.196 m along the arm_6 axis) contains the wrist (``link_*_arm_6``),
the tool flange (``ee_*``, -0.126 m) and the fingertips of a closed gripper (-0.262 m). Not covered: the head
(``link_head_*``), the base and its wheels, ``link_torso_3`` and the fingers of an open gripper, so a hand near the
head or the base is neither penalized nor ends an episode. The runtime checks the model it reads from the robot
(``deploy/rby1_reach_runtime/dance_io.py``), which matches these copies as far as the repository shows.

Measured against the robot's meshes, the arm capsules fit within about 1 cm and the chest capsule leaves the
chest's corners out (up to 6 cm); the arms' closest approaches to the chest are covered.

Model M v1.3 (``rby1_m_v1.3.urdf``): its roll joint swings the hand out of the ``link_*_arm_5`` capsule, so the
model's registry entry adds a capsule on each ``link_*_arm_6`` (``rby1_lab.assets.rby1_models``,
``M_V13_HAND_CAPSULES``), 19 capsules in all. :func:`load_capsules` appends such capsules to the URDF's; the robot's
own check does not have them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch

from rby1_lab.assets import rby1_models

DEFAULT_URDF = Path(__file__).resolve().parents[3] / "assets/data/robots/rby1/urdf/rby1_m_v1.2.urdf"
"""URDF of Model M v1.2 with the robot's collision capsules."""

MOVING_PREFIXES = ("link_right_arm_", "link_left_arm_", "link_head_")
"""Prefixes of the links whose capsules are checked against the rest of the robot (the torso does not touch itself).

``link_head_`` is kept for a URDF with head capsules; the repository's copies have none, so the head is not checked.
"""


@dataclass(frozen=True)
class Capsule:
    """A capsule on a link: a segment of ``2 * half_length`` along the local z axis, inflated by ``radius``."""

    link: str
    position: np.ndarray
    """Center in the link frame [m]."""
    rotation: np.ndarray
    """Orientation in the link frame (3x3); the axis is its third column."""
    radius: float
    half_length: float


def load_capsules(urdf: Path = DEFAULT_URDF) -> list[Capsule]:
    """Capsules of the URDF's ``<collision>`` elements, in link order, followed by those its hardware version adds
    (``rby1_models.extra_capsules``)."""
    # SciPy's native libraries must not load before Kit starts: the evaluation and export scripts import this module
    # for DEFAULT_URDF before launching the simulator, and Kit then crashes at startup (seen 2026-12-02).
    from scipy.spatial.transform import Rotation

    capsules = []
    for link in ElementTree.parse(urdf).getroot().findall("link"):
        for collision in link.findall("collision"):
            shape = collision.find("geometry/capsule")
            if shape is None:
                continue
            origin = collision.find("origin")
            xyz = (origin.get("xyz") if origin is not None else None) or "0 0 0"
            rpy = (origin.get("rpy") if origin is not None else None) or "0 0 0"
            capsules.append(
                Capsule(
                    link=link.get("name"),
                    position=np.array([float(v) for v in xyz.split()]),
                    rotation=Rotation.from_euler("xyz", [float(v) for v in rpy.split()]).as_matrix(),
                    radius=float(shape.get("radius")),
                    half_length=0.5 * float(shape.get("length")),
                )
            )
    capsules += [
        Capsule(
            link=extra.link,
            position=np.array(extra.xyz),
            rotation=Rotation.from_euler("xyz", extra.rpy).as_matrix(),
            radius=extra.radius,
            half_length=0.5 * extra.length,
        )
        for extra in rby1_models.extra_capsules(urdf)
    ]
    return capsules


def capsule_pairs(capsules: list[Capsule], urdf: Path = DEFAULT_URDF) -> list[tuple[int, int]]:
    """Index pairs of capsules to keep apart, by the rules of the retargeting tool.

    Skipped: capsules of one link, of a parent and its child, pairs without an arm or head link, arm links
    of one side against each other, and the shoulder links (``*_arm_0``, ``*_arm_1``) against the chest,
    which sit in the chest capsule by construction.
    """
    root = ElementTree.parse(urdf).getroot()
    parent_of = {j.find("child").get("link"): j.find("parent").get("link") for j in root.findall("joint")}
    pairs = []
    for i, first in enumerate(capsules):
        for j in range(i + 1, len(capsules)):
            a, b = first.link, capsules[j].link
            if a == b or parent_of.get(a) == b or parent_of.get(b) == a:
                continue
            if not (a.startswith(MOVING_PREFIXES) or b.startswith(MOVING_PREFIXES)):
                continue
            if "_arm_" in a and "_arm_" in b and a.split("_")[1] == b.split("_")[1]:
                continue
            if "link_torso_5" in (a, b) and any("_arm_" in n and n[-1] in "01" for n in (a, b)):
                continue
            pairs.append((i, j))
    return pairs


def segment_distance(p1: torch.Tensor, q1: torch.Tensor, p2: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Distance between segments ``p1-q1`` and ``p2-q2`` (shape ``(..., 3)`` each), shape ``(...)``.

    Closest points of two segments (Ericson, Real-Time Collision Detection, 5.1.9), branch-free.
    """
    eps = 1e-9
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(-1)
    e = (d2 * d2).sum(-1)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    denom = a * e - b * b
    # closest point on the first line to the second, clamped to the segment; parallel lines take s = 0
    s = torch.where(denom > eps, ((b * f - c * e) / denom.clamp(min=eps)).clamp(0.0, 1.0), torch.zeros_like(a))
    t = (b * s + f) / e.clamp(min=eps)
    # t outside the second segment: clamp it and recompute s
    t_clamped = t.clamp(0.0, 1.0)
    s = torch.where(t != t_clamped, ((b * t_clamped - c) / a.clamp(min=eps)).clamp(0.0, 1.0), s)
    closest1 = p1 + d1 * s.unsqueeze(-1)
    closest2 = p2 + d2 * t_clamped.unsqueeze(-1)
    return torch.linalg.norm(closest1 - closest2, dim=-1)


class CapsuleSet:
    """The robot's capsules and checked pairs as tensors, placed by the poses of their links."""

    def __init__(self, link_ids: list[int], capsules: list[Capsule], pairs: list[tuple[int, int]], device: str):
        self.capsules, self.pairs = capsules, pairs
        self.link_ids = torch.tensor(link_ids, device=device)
        self.position = torch.tensor(np.array([c.position for c in capsules]), dtype=torch.float32, device=device)
        axis = np.array([c.rotation[:, 2] * c.half_length for c in capsules])
        self.half_axis = torch.tensor(axis, dtype=torch.float32, device=device)
        radius = torch.tensor([c.radius for c in capsules], dtype=torch.float32, device=device)
        self.first = torch.tensor([i for i, _ in pairs], device=device)
        self.second = torch.tensor([j for _, j in pairs], device=device)
        self.radius_sum = radius[self.first] + radius[self.second]
        self.pair_names = [f"{capsules[i].link}-{capsules[j].link}" for i, j in pairs]

    def distances(self, link_position: torch.Tensor, link_rotation: torch.Tensor) -> torch.Tensor:
        """Surface distances [m] of the pairs, shape ``(N, P)``; negative when capsules overlap.

        Args:
            link_position: World positions of the capsules' links, shape ``(N, C, 3)``.
            link_rotation: World rotations of the capsules' links, shape ``(N, C, 3, 3)``.
        """
        center = link_position + (link_rotation @ self.position.unsqueeze(-1)).squeeze(-1)
        half = (link_rotation @ self.half_axis.unsqueeze(-1)).squeeze(-1)
        start, end = center - half, center + half
        f, s = self.first, self.second
        return segment_distance(start[:, f], end[:, f], start[:, s], end[:, s]) - self.radius_sum
