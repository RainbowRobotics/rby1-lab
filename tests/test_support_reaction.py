# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The zero-moment point of the dance task's balance penalty."""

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
