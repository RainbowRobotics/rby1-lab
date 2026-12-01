# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The explicit RB-Y1 core impedance law: velocity estimate, damping from the mass matrix, torque delay."""

import pytest
import torch

from rby1_lab.tasks.reach.mdp.core_impedance import CoreImpedanceLaw


def _core_velocity(positions: list[float], dt: float = 0.002, count: int = 5) -> float:
    """``VelocityFilterEstimator``: mean of the last ``count`` position differences."""
    diffs = [(b - a) / dt for a, b in zip(positions[:-1], positions[1:], strict=True)]
    return sum(diffs[-count:]) / len(diffs[-count:])


@pytest.mark.unit
def test_velocity_estimate_matches_the_core_at_its_control_period():
    law = CoreImpedanceLaw(1, [100.0], 1.0, [1e3], physics_dt=0.002)
    law.reset(slice(None), torch.zeros(1, 1))
    positions = [0.0]
    for k in range(1, 12):
        q = 0.001 * k * k  # accelerating joint
        positions.append(q)
        law.compute(torch.tensor([[q]]), torch.zeros(1, 1), torch.zeros(1, 1), torch.ones(1, 1, 1))
    assert law.velocity_estimate.item() == pytest.approx(_core_velocity(positions), rel=1e-5)


@pytest.mark.unit
def test_damping_is_twice_zeta_sqrt_k_m_for_one_joint_and_clipped():
    stiffness, inertia, zeta = 400.0, 0.25, 0.7
    law = CoreImpedanceLaw(1, [stiffness], zeta, [5.0], physics_dt=0.002)
    law.reset(slice(None), torch.zeros(1, 1))
    tau = law.compute(torch.zeros(1, 1), torch.zeros(1, 1), torch.full((1, 1), 0.1), torch.full((1, 1, 1), inertia))
    assert tau.item() == pytest.approx(zeta * 2.0 * (stiffness * inertia) ** 0.5 * 0.1, rel=1e-5)
    tau = law.compute(torch.zeros(1, 1), torch.full((1, 1), 1.0), torch.zeros(1, 1), torch.full((1, 1, 1), inertia))
    assert tau.item() == pytest.approx(5.0)


@pytest.mark.unit
def test_torque_reaches_the_drive_after_its_delay():
    law = CoreImpedanceLaw(1, [10.0, 10.0], 0.0, [1e3, 1e3], physics_dt=0.002, torque_delay=[0.0, 0.006])
    law.reset(slice(None), torch.zeros(1, 2))
    outputs = []
    for k in range(5):
        ref = torch.full((1, 2), float(k + 1))
        outputs.append(law.compute(torch.zeros(1, 2), ref, torch.zeros(1, 2), torch.eye(2).unsqueeze(0)))
    # joint 0 at once, joint 1 three steps (6 ms) later
    assert [o[0, 0].item() for o in outputs] == pytest.approx([10.0, 20.0, 30.0, 40.0, 50.0])
    assert [o[0, 1].item() for o in outputs] == pytest.approx([0.0, 0.0, 0.0, 10.0, 20.0])


@pytest.mark.unit
def test_damping_uses_the_block_of_the_whole_robot_root():
    mass = torch.tensor([[[2.0, 0.5, 0.2], [0.5, 1.0, 0.1], [0.2, 0.1, 0.5]]])
    law = CoreImpedanceLaw(1, [100.0, 100.0], 1.0, [1e3, 1e3], physics_dt=0.002)
    law.reset(slice(None), torch.zeros(1, 2))
    rate = torch.tensor([[0.3, -0.2]])
    tau = law.compute(torch.zeros(1, 2), torch.zeros(1, 2), rate, mass, mass_ids=[1, 2])
    w, v = torch.linalg.eigh(mass[0])
    root = (v @ torch.diag(w.sqrt()) @ v.T)[1:, 1:]
    expected = 10.0 * (root @ rate[0]) + 10.0 * (root @ rate[0])
    torch.testing.assert_close(tau[0], expected, atol=1e-5, rtol=0)


@pytest.mark.unit
def test_integral_waits_for_the_hold_time_then_rises_at_gain_times_stiffness_times_error():
    law = CoreImpedanceLaw(
        1,
        [100.0],
        0.0,
        [1e3],
        physics_dt=0.002,
        integral_gain=2.0,
        integral_limit=[0.5],
        integral_deadband=1e-4,
        integral_error_max=0.05,
    )
    law.reset(slice(None), torch.zeros(1, 1))
    error = torch.full((1, 1), 0.01)
    for _ in range(100):  # 0.2 s hold
        law.compute(torch.zeros(1, 1), error, torch.zeros(1, 1), torch.ones(1, 1, 1))
    assert law.integral_torque.item() == pytest.approx(0.0)
    for _ in range(10):
        law.compute(torch.zeros(1, 1), error, torch.zeros(1, 1), torch.ones(1, 1, 1))
    assert law.integral_torque.item() == pytest.approx(10 * 2.0 * 100.0 * 0.01 * 0.002, rel=1e-4)
    for _ in range(1000):
        law.compute(torch.zeros(1, 1), error, torch.zeros(1, 1), torch.ones(1, 1, 1))
    assert law.integral_torque.item() == pytest.approx(0.5)  # bounded
    # errors outside [deadband, error_max] hold it
    held = law.integral_torque.clone()
    law.compute(torch.zeros(1, 1), torch.full((1, 1), 0.1), torch.zeros(1, 1), torch.ones(1, 1, 1))
    torch.testing.assert_close(law.integral_torque, held)
