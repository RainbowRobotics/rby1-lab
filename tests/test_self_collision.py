# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The dance task's capsule self-collision distances against the retargeting tool's Coal model."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rby1_lab.tasks.dance.mdp.capsules import (
    DEFAULT_URDF,
    CapsuleSet,
    capsule_pairs,
    load_capsules,
    segment_distance,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "dance"))


@pytest.mark.unit
def test_segment_distance_cases():
    p = lambda *v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
    # crossing, parallel with overlap, parallel apart along the axis, end to end, a point
    cases = [
        ((0, 0, 0), (1, 0, 0), (0.5, -1, 1), (0.5, 1, 1), 1.0),
        ((0, 0, 0), (1, 0, 0), (0.5, 0.3, 0), (2, 0.3, 0), 0.3),
        ((0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), 1.0),
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 2, 0), 1.0),
        ((0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 1, 0), 1.0),
    ]
    for a, b, c, d, expected in cases:
        assert float(segment_distance(p(*a), p(*b), p(*c), p(*d))) == pytest.approx(expected, abs=1e-9)


@pytest.mark.unit
def test_capsules_match_coal_model():
    pin = pytest.importorskip("pinocchio")
    from collision_model import build_collision_model
    from motion_io import JOINT_NAMES
    from retarget_dance import reduced_model

    capsules = load_capsules()
    pairs = capsule_pairs(capsules)
    _, model = reduced_model(DEFAULT_URDF)
    data = model.createData()
    geometry, coal_pairs = build_collision_model(model, DEFAULT_URDF)
    assert [c.link for c in capsules] == [g.name.rsplit("_", 1)[0] for g in geometry.geometryObjects]
    assert [f"{capsules[i].link}-{capsules[j].link}" for i, j in pairs] == coal_pairs

    gdata = pin.GeometryData(geometry)
    capsule_set = CapsuleSet(list(range(len(capsules))), capsules, pairs, "cpu")
    rng = np.random.default_rng(0)
    ids = [model.joints[model.getJointId(n)].idx_q for n in JOINT_NAMES]
    for _ in range(20):
        q = pin.neutral(model)
        q[ids] = rng.uniform(model.lowerPositionLimit[ids], model.upperPositionLimit[ids])
        pin.computeDistances(model, data, geometry, gdata, q)
        pin.updateFramePlacements(model, data)
        # one link pose per capsule, as the environment gathers them from the body poses
        poses = [data.oMf[model.getFrameId(c.link)] for c in capsules]
        position = torch.tensor(np.array([p.translation for p in poses]), dtype=torch.float32)[None]
        rotation = torch.tensor(np.array([p.rotation for p in poses]), dtype=torch.float32)[None]
        ours = capsule_set.distances(position, rotation)[0].numpy()
        expected = np.array([r.min_distance for r in gdata.distanceResults])
        np.testing.assert_allclose(ours, expected, atol=2e-4)
