# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The batched torch generator of the training action term agrees with the runtime's NumPy port."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))

from rby1_reach_runtime.reference_model import TrapezoidalMotionGenerator  # noqa: E402

from rby1_lab.tasks.reach.mdp.reference_generator import TrapezoidalGenerator  # noqa: E402


@pytest.mark.unit
@pytest.mark.parametrize("minimum_time", [0.01, 0.1])
def test_torch_generator_matches_numpy_port(minimum_time):
    rng = np.random.default_rng(0)
    cases, joints = 200, 7
    position = rng.uniform(-1.0, 1.0, (cases, joints))
    velocity = rng.uniform(-0.7, 0.7, (cases, joints))
    # mix of large moves, small moves and joints already at their target
    target = position + rng.choice([0.0, 0.002, 0.05, 0.6], (cases, joints)) * rng.choice([-1.0, 1.0], (cases, joints))
    velocity[rng.random((cases, joints)) < 0.3] = 0.0
    v_lim, a_lim = 0.5, 2.0

    generator = TrapezoidalGenerator(cases, joints, "cpu")
    generator.coeffs = generator.coeffs.double()
    generator.target = generator.target.double()
    generator.total_time = generator.total_time.double()
    as_t = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731
    generator.update(slice(None), as_t(position), as_t(velocity), as_t(target), v_lim, a_lim, minimum_time)

    for case in range(cases):
        port = TrapezoidalMotionGenerator()
        port.update(position[case], velocity[case], target[case], v_lim, a_lim, minimum_time)
        assert generator.total_time[case].item() == pytest.approx(port.total_time, abs=1e-9)
        for t in (0.002, 0.01, 0.05, 0.2, 0.5, port.total_time * 0.97, port.total_time + 0.01):
            p_ref, v_ref = port.at_time(t)
            p, v = generator.at_time(torch.full((cases,), t, dtype=torch.float64))
            # the controller's bisection stops within 1e-5 s of the total time; the torch generator
            # solves for the velocity it converges to. Over 2000 random cases the two differ by at most
            # 2.8e-6 rad and 5.6e-5 rad/s, far below the 0.02 deg agreement with the robot.
            np.testing.assert_allclose(p[case].numpy(), p_ref, atol=1e-5)
            np.testing.assert_allclose(v[case].numpy(), v_ref, atol=1e-4)


@pytest.mark.unit
def test_generator_synchronizes_joints_and_respects_limits():
    generator = TrapezoidalGenerator(1, 3, "cpu")
    start = torch.zeros(1, 3)
    target = torch.tensor([[0.5, 0.1, -0.02]])
    generator.update(slice(None), start, torch.zeros(1, 3), target, 0.5, 2.0, 0.1)
    total = generator.total_time.item()
    assert total == pytest.approx(0.5 / 0.5 + 0.5 / 2.0, rel=1e-6)  # slowest joint at the limits
    times = torch.linspace(0.0, total, 400)
    positions = torch.stack([generator.at_time(t.reshape(1))[0][0] for t in times])
    velocities = torch.stack([generator.at_time(t.reshape(1))[1][0] for t in times])
    assert velocities.abs().max() <= 0.5 + 1e-6
    # every joint arrives together and is monotonic on the way
    np.testing.assert_allclose(positions[-1].numpy(), target[0].numpy(), atol=1e-6)
    halfway = positions[200] / target[0]
    assert float(halfway.max() - halfway.min()) < 0.05


@pytest.mark.unit
def test_generator_accepts_per_joint_limits():
    """Per-joint velocity and acceleration limits, as the robot's commands carry them, match the NumPy port."""
    rng = np.random.default_rng(1)
    cases, joints = 50, 5
    position = rng.uniform(-1.0, 1.0, (cases, joints))
    velocity = rng.uniform(-0.5, 0.5, (cases, joints))
    target = position + rng.uniform(-0.8, 0.8, (cases, joints))
    v_lim = np.array([0.5, 1.0, 2.0, 3.0, 6.0])
    a_lim = np.array([2.0, 4.0, 5.0, 10.0, 10.0])

    generator = TrapezoidalGenerator(cases, joints, "cpu")
    for name in ("coeffs", "target", "total_time"):
        setattr(generator, name, getattr(generator, name).double())
    as_t = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731
    generator.update(slice(None), as_t(position), as_t(velocity), as_t(target), as_t(v_lim), as_t(a_lim), 0.05)

    for case in range(cases):
        port = TrapezoidalMotionGenerator()
        port.update(position[case], velocity[case], target[case], v_lim, a_lim, 0.05)
        assert generator.total_time[case].item() == pytest.approx(port.total_time, abs=1e-9)
        for t in (0.01, 0.1, 0.3, port.total_time * 0.9, port.total_time + 0.01):
            p_ref, v_ref = port.at_time(t)
            p, v = generator.at_time(torch.full((cases,), t, dtype=torch.float64))
            np.testing.assert_allclose(p[case].numpy(), p_ref, atol=1e-5)
            np.testing.assert_allclose(v[case].numpy(), v_ref, atol=1e-4)
    # every joint stays under its own velocity limit
    times = torch.linspace(0.0, float(generator.total_time.max()), 300, dtype=torch.float64)
    peak = torch.stack([generator.at_time(t.expand(cases))[1].abs().amax(dim=0) for t in times]).amax(dim=0)
    assert bool((peak <= as_t(v_lim) + 1e-6).all())


@pytest.mark.unit
def test_generator_synchronizes_each_group_separately():
    """Joints of one group share a total time; each group matches a NumPy generator of its own."""
    rng = np.random.default_rng(2)
    cases = 50
    groups = np.array([0, 0, 0, 1, 1, 2])
    position = rng.uniform(-1.0, 1.0, (cases, groups.size))
    velocity = rng.uniform(-0.5, 0.5, (cases, groups.size))
    target = position + rng.uniform(-0.8, 0.8, (cases, groups.size))
    v_lim = np.array([0.5, 1.0, 2.0, 3.0, 6.0, 2.0])
    a_lim = np.array([2.0, 4.0, 5.0, 10.0, 10.0, 5.0])

    generator = TrapezoidalGenerator(cases, groups.size, "cpu", groups=torch.as_tensor(groups))
    for name in ("coeffs", "target", "total_time"):
        setattr(generator, name, getattr(generator, name).double())
    as_t = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731
    generator.update(slice(None), as_t(position), as_t(velocity), as_t(target), as_t(v_lim), as_t(a_lim), 0.05)
    assert generator.total_time.shape == (cases, 3)

    for case in range(cases):
        for group in range(3):
            ids = np.flatnonzero(groups == group)
            port = TrapezoidalMotionGenerator()
            port.update(position[case, ids], velocity[case, ids], target[case, ids], v_lim[ids], a_lim[ids], 0.05)
            assert generator.total_time[case, group].item() == pytest.approx(port.total_time, abs=1e-9)
            for t in (0.01, 0.1, 0.3, port.total_time * 0.9, port.total_time + 0.01):
                p_ref, v_ref = port.at_time(t)
                p, v = generator.at_time(torch.full((cases,), t, dtype=torch.float64))
                np.testing.assert_allclose(p[case, ids].numpy(), p_ref, atol=1e-5)
                np.testing.assert_allclose(v[case, ids].numpy(), v_ref, atol=1e-4)
