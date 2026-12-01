# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The zero-moment point of the dance task's balance penalty and the wrench history it reads."""

import importlib.util
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rby1_lab.tasks.dance.mdp.support_reaction import GRAVITY, sliding_means, support_edge_distances, zero_moment_point

MASS = torch.tensor([80.0])
COM = torch.tensor([[0.03, -0.02, 0.9]])


def _wrench_of_point_mass(acceleration):
    """Wrench that gives a point mass at the center of mass this acceleration without gravity."""
    force = MASS.unsqueeze(-1) * torch.tensor([acceleration])
    return force, torch.linalg.cross(COM, force)


@pytest.mark.unit
def test_robot_at_rest_has_the_point_under_its_center_of_mass():
    zmp = zero_moment_point(torch.zeros(1, 3), torch.zeros(1, 3), COM, MASS)
    torch.testing.assert_close(zmp, COM[:, :2])


@pytest.mark.unit
def test_horizontal_acceleration_moves_the_point_against_it():
    acceleration = [1.5, -0.7, 0.0]
    zmp = zero_moment_point(*_wrench_of_point_mass(acceleration), COM, MASS)
    expected = COM[:, :2] - COM[:, 2:] / GRAVITY * torch.tensor([acceleration[:2]])
    torch.testing.assert_close(zmp, expected)


@pytest.mark.unit
def test_vertical_acceleration_scales_the_normal_force():
    # accelerating up at g doubles the normal force: the offset of a horizontal acceleration halves
    zmp = zero_moment_point(*_wrench_of_point_mass([2.0, 0.0, GRAVITY]), COM, MASS)
    expected = COM[:, :2] - COM[:, 2:] / (2.0 * GRAVITY) * torch.tensor([[2.0, 0.0]])
    torch.testing.assert_close(zmp, expected)


@pytest.mark.unit
def test_pure_moment_shifts_the_point_by_moment_over_weight():
    # a swinging arm reacts on the base with a moment and no net force
    torque = torch.tensor([[12.0, -30.0, 5.0]])
    zmp = zero_moment_point(torch.zeros(1, 3), torque, COM, MASS)
    weight = float(MASS) * GRAVITY
    expected = COM[:, :2] + torch.tensor([[30.0 / weight, 12.0 / weight]])
    torch.testing.assert_close(zmp, expected)


@pytest.mark.unit
def test_windows_of_wrenches_give_one_point_each():
    # two environments, three windows: the same as the points of the windows one by one
    force = torch.tensor([[[120.0, -56.0, 0.0], [0.0, 0.0, 0.0], [160.0, 0.0, 784.8]]]).repeat(2, 1, 1)
    com = torch.cat((COM, COM + 0.1)).unsqueeze(1)
    mass = torch.tensor([80.0, 60.0]).unsqueeze(1)
    torque = torch.linalg.cross(com.expand(-1, 3, -1), force)
    zmp = zero_moment_point(force, torque, com, mass)
    assert zmp.shape == (2, 3, 2)
    for window in range(3):
        expected = zero_moment_point(force[:, window], torque[:, window], com[:, 0], mass[:, 0])
        torch.testing.assert_close(zmp[:, window], expected)


@pytest.mark.unit
def test_sliding_means_cover_every_run_of_the_window():
    history = torch.tensor([[1.0, 2.0, 6.0, 4.0, 10.0]]).unsqueeze(-1) * torch.tensor([1.0, -2.0])
    means = sliding_means(history, 3)
    assert means.shape == (1, 3, 2)
    torch.testing.assert_close(means[0, :, 0], torch.tensor([3.0, 4.0, 20.0 / 3.0]))
    torch.testing.assert_close(means[0, :, 1], -2.0 * means[0, :, 0])


@pytest.mark.unit
def test_sliding_means_of_the_whole_history_and_of_single_samples():
    history = torch.arange(24.0).reshape(2, 4, 3)
    torch.testing.assert_close(sliding_means(history, 4), history.mean(dim=1, keepdim=True))
    torch.testing.assert_close(sliding_means(history, 1), history)


TRIANGLE = ((0.243, -0.245), (0.243, 0.245), (-0.247, 0.0))


@pytest.mark.unit
def test_edge_distances_of_a_rectangle_are_the_distances_to_its_sides():
    rectangle = ((-0.2, -0.1), (0.3, -0.1), (0.3, 0.1), (-0.2, 0.1))
    distances = support_edge_distances(torch.tensor([[0.1, 0.04], [0.35, 0.0]]), rectangle)
    torch.testing.assert_close(distances, torch.tensor([[0.14, 0.2, 0.06, 0.3], [0.1, -0.05, 0.1, 0.55]]))


@pytest.mark.unit
def test_rear_corner_of_the_wheel_rectangle_is_outside_the_triangle():
    points = torch.tensor([[[0.0, 0.0], [0.2, 0.2], [-0.2, 0.2], [-0.247, 0.0]]])
    margin = support_edge_distances(points, TRIANGLE).amin(dim=-1)
    assert margin.shape == (1, 4)
    assert margin[0, 0] > 0 and margin[0, 1] > 0 and margin[0, 2] < 0
    torch.testing.assert_close(margin[0, 3], torch.tensor(0.0), atol=1e-6, rtol=0.0)
    # the center of the base is 24.3 cm behind the front edge and nearer to the slanted ones
    torch.testing.assert_close(
        margin[0, 0], torch.tensor(0.247 * 0.245 / (0.49**2 + 0.245**2) ** 0.5), atol=1e-6, rtol=0.0
    )


@pytest.mark.unit
def test_balance_reward_is_bounded_and_falls_with_the_square_of_the_shortfall():
    from rby1_lab.tasks.dance.mdp.rewards import bounded_margin_score

    # one environment per row: windows x edges of distances to the support edges [m]
    distances = torch.tensor(
        [
            [[0.20, 0.10], [0.06, 0.30]],  # keeps the 5 cm margin everywhere
            [[0.20, 0.10], [0.00, 0.30]],  # worst window is on the edge: 5 cm short
            [[0.20, 0.10], [-0.30, 0.30]],  # far outside
        ]
    )
    score = bounded_margin_score(distances, margin=0.05, max_distance=0.10)
    torch.testing.assert_close(score, torch.tensor([1.0, 0.75, 0.0]))


PLANAR_BODIES = ("base_root", "base_dummy_x", "base_dummy_y", "base", "link_torso_0", "wheel_fr_link")
"""Body order of the planar dance assets: the chain that carries the base, then the base and what hangs from it."""


@pytest.mark.unit
def test_support_load_index_rejects_unexpected_bodies_before_the_base():
    from rby1_lab.tasks.dance.mdp.support_reaction import support_load_index

    assert support_load_index(PLANAR_BODIES) == 3
    # a wheel ahead of the base would be left out of the load the floor carries
    reordered = ("base_root", "wheel_fr_link", "base_dummy_x", "base_dummy_y", "base", "link_torso_0")
    with pytest.raises(ValueError, match="wheel_fr_link"):
        support_load_index(reordered)
    with pytest.raises(ValueError, match="no body 'base'"):
        support_load_index(("base_root", "link_torso_0"))


@pytest.mark.unit
def test_zmp_weighs_the_base_and_the_bodies_after_it():
    from types import SimpleNamespace

    from rby1_lab.tasks.dance.mdp.support_reaction import support_zmp_windows

    def tensor(value):
        return SimpleNamespace(torch=torch.tensor(value))

    # the carriers sit far off to the side: weighed with the load, they would pull the point toward them
    com_w = [[[5.0, 5.0, 0.0]] * 3 + [[1.1, 2.0, 0.3], [0.9, 2.2, 0.9], [1.0, 2.0, 0.1]]]
    asset = SimpleNamespace(
        body_names=list(PLANAR_BODIES),
        data=SimpleNamespace(
            body_mass=tensor([[1.0, 1.0, 1.0, 60.0, 30.0, 10.0]]),
            body_com_pos_w=tensor(com_w),
            body_pos_w=tensor([[[0.0, 0.0, 0.0]] * 3 + [[1.0, 2.0, 0.0]] * 3]),
            body_quat_w=tensor([[[0.0, 0.0, 0.0, 1.0]] * 6]),  # identity, (x, y, z, w)
        ),
    )
    # at rest: no wrench in any window
    sensor = SimpleNamespace(cfg=SimpleNamespace(body_name="base"), window_means=torch.zeros(1, 2, 6))
    env = SimpleNamespace(scene={"support_reaction": sensor, "robot": asset})
    zmp = support_zmp_windows(env)
    load_com = (60.0 * torch.tensor([0.1, 0.0]) + 30.0 * torch.tensor([-0.1, 0.2])) / 100.0
    torch.testing.assert_close(zmp, load_com.expand(1, 2, 2))
    asset.body_names = ["base_root", "wheel_fr_link", "base_dummy_x", "base_dummy_y", "base", "link_torso_0"]
    with pytest.raises(ValueError, match="wheel_fr_link"):
        support_zmp_windows(env)


@pytest.mark.unit
def test_step_history_is_oldest_first_and_clears_one_environment():
    from rby1_lab.tasks.dance.mdp.support_reaction import StepHistory

    history = StepHistory(num_envs=2, length=3, width=4)
    for step in range(5):
        sample = torch.tensor([[step, 10.0 * step]]).repeat(2, 1) + torch.tensor([[0.0], [100.0]])
        # the force and torque of the sensor come as two parts of one sample
        history.write(sample[:, :1].repeat(1, 2), sample[:, 1:].repeat(1, 2))
    ordered = history.ordered
    assert ordered.shape == (2, 3, 4)
    torch.testing.assert_close(ordered[0, :, 0], torch.tensor([2.0, 3.0, 4.0]))
    torch.testing.assert_close(ordered[1, :, 3], torch.tensor([120.0, 130.0, 140.0]))
    history.clear([0])
    assert not history.ordered[0].any()
    torch.testing.assert_close(history.ordered[1], ordered[1])
    # a cleared environment reads zero for the steps it has not made since
    history.write(torch.ones(2, 4))
    torch.testing.assert_close(history.ordered[0, :, 0], torch.tensor([0.0, 0.0, 1.0]))
    # a sample of the wrong width is refused whole: nothing of it lands in the oldest slot
    before = history.ordered
    with pytest.raises(ValueError, match="needs 4 columns, got 3"):
        history.write(torch.full((2, 3), 7.0))
    with pytest.raises(ValueError, match="needs 4 columns, got 5"):
        history.write(torch.full((2, 3), 7.0), torch.full((2, 2), 7.0))
    torch.testing.assert_close(history.ordered, before)
    # environment ids as a tuple clear those environments, as a list does
    history.clear((0, 1))
    assert not history.ordered.any()


@pytest.mark.unit
def test_step_history_windows_are_those_of_the_samples_in_time_order():
    from rby1_lab.tasks.dance.mdp.support_reaction import StepHistory

    # the moving windows of a full history are those of the samples in time order
    history = StepHistory(num_envs=1, length=4, width=6)
    samples = torch.arange(36.0).reshape(6, 1, 6)
    for sample in samples:
        history.write(sample)
    torch.testing.assert_close(sliding_means(history.ordered, 2), sliding_means(samples[2:].transpose(0, 1), 2))


class _RingBeforeStepHistory:
    """The sensor's wrench history as it was before it held a :class:`StepHistory` (``support_reaction_sensor.py`` at
    a9b48d1), kept to show that the windows did not change."""

    def __init__(self, num_envs: int, history_steps: int):
        self._window = torch.zeros(num_envs, history_steps, 6)
        self._cursor = 0

    @property
    def history(self) -> torch.Tensor:
        return torch.roll(self._window, -self._cursor, dims=1)

    def reset(self, env_ids=None) -> None:
        self._window[slice(None) if env_ids is None else env_ids] = 0.0

    def update(self, force: torch.Tensor, torque: torch.Tensor) -> None:
        self._window[:, self._cursor, :3] = force
        self._window[:, self._cursor, 3:] = torque
        self._cursor = (self._cursor + 1) % self._window.shape[1]


@pytest.fixture
def support_reaction_sensor_class(monkeypatch):
    """:class:`SupportReactionSensor` on a stand-in for Isaac Lab's PhysX joint wrench sensor, which needs Kit."""
    from rby1_lab.tasks.dance.mdp import support_reaction

    base_name = "isaaclab_physx.sensors.joint_wrench.joint_wrench_sensor"

    class JointWrenchSensor:
        def __init__(self, cfg):
            self.cfg = cfg

        def _initialize_impl(self) -> None:
            pass

        def reset(self, env_ids=None, env_mask=None) -> None:
            pass

        def update(self, dt: float, force_recompute: bool = False) -> None:
            pass

    monkeypatch.setitem(sys.modules, base_name, types.SimpleNamespace(JointWrenchSensor=JointWrenchSensor))
    # loaded under its own name but outside sys.modules: the stand-in base must not outlive this test
    path = support_reaction.__file__.replace("support_reaction.py", "support_reaction_sensor.py")
    spec = importlib.util.spec_from_file_location("rby1_lab.tasks.dance.mdp.support_reaction_sensor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SupportReactionSensor


@pytest.mark.unit
def test_sensor_windows_are_those_of_its_former_ring_buffer(support_reaction_sensor_class):
    import warp as wp

    from rby1_lab.tasks.dance.mdp.support_reaction import SupportReactionSensorCfg

    num_envs, bodies, base = 3, 4, 2
    cfg = SupportReactionSensorCfg(prim_path="/World/envs/env_.*/Robot", history_steps=7, window_steps=3)
    sensor = support_reaction_sensor_class(cfg)
    sensor.body_names = ["base_root", "base_dummy_x", "base", "link_torso_0"]
    sensor._num_envs, sensor._device = num_envs, "cpu"
    sensor._initialize_impl()
    former = _RingBeforeStepHistory(num_envs, cfg.history_steps)
    generator = torch.Generator().manual_seed(0)
    # resets of one environment by a list, by a tensor, by a warp mask and of all of them, between random wrenches
    resets = {5: [1], 11: torch.tensor([0, 2]), 16: np.array([False, True, True]), 23: None}
    for step in range(30):
        force = torch.randn(num_envs, bodies, 3, generator=generator)
        torque = torch.randn(num_envs, bodies, 3, generator=generator)
        sensor._data = SimpleNamespace(force=SimpleNamespace(torch=force), torque=SimpleNamespace(torch=torque))
        sensor.update(0.004)
        former.update(force[:, base], torque[:, base])
        if step in resets:
            ids = resets[step]
            if isinstance(ids, np.ndarray):
                sensor.reset(env_mask=wp.array(ids, dtype=wp.bool, device="cpu"))
                former.reset(torch.from_numpy(ids).nonzero().squeeze(-1))
            else:
                sensor.reset(ids)
                former.reset(ids)
        assert torch.equal(sensor.history, former.history), step
        assert torch.equal(sensor.window_means, sliding_means(former.history, cfg.window_steps)), step
    assert sensor.history.shape == (num_envs, cfg.history_steps, 6)
