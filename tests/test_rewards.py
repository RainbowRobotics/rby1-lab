# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The joint limit proximity penalty of the reach and gear assembly tasks."""

from types import SimpleNamespace

import pytest
import torch

from rby1_lab.tasks.reach.mdp.rewards import joint_limit_proximity_l2


def _env(joint_pos, limits):
    data = SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.tensor(joint_pos)))
    term = SimpleNamespace(_asset=SimpleNamespace(data=data), _joint_ids=slice(None), _limits=torch.tensor(limits))
    return SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda name: term))


LIMITS = [[[-1.0, 1.0], [-1.0, 0.0]]]


@pytest.mark.unit
def test_penalty_is_the_squared_depth_inside_the_margin():
    env = _env([[0.95, -0.5]], LIMITS)
    # joint 0 is 0.05 rad from its upper limit, 0.05 rad inside a 0.1 margin; joint 1 is clear
    torch.testing.assert_close(joint_limit_proximity_l2(env, "arm", 0.1), torch.tensor([0.0025]))


@pytest.mark.unit
def test_normalized_penalty_is_one_at_the_limit_for_any_margin():
    env = _env([[1.0, -0.25]], LIMITS)
    # joint 0 at its limit with margin 0.25 costs 1; joint 1, 0.25 rad from its upper limit, is half way into 0.5
    penalty = joint_limit_proximity_l2(env, "arm", (0.25, 0.5), normalize=True)
    torch.testing.assert_close(penalty, torch.tensor([1.0 + 0.25]))


@pytest.mark.unit
def test_one_margin_per_joint_is_checked():
    with pytest.raises(ValueError):
        joint_limit_proximity_l2(_env([[0.0, -0.5]], LIMITS), "arm", (0.1, 0.1, 0.1))


@pytest.mark.unit
def test_action_acceleration_is_the_squared_second_difference_after_two_steps():
    from rby1_lab.tasks.dance.mdp.rewards import action_acceleration_l2

    manager = SimpleNamespace(total_action_dim=2, action=torch.zeros(1, 2))
    env = SimpleNamespace(num_envs=1, device="cpu", action_manager=manager)
    term = action_acceleration_l2(SimpleNamespace(params={}), env)
    costs = []
    for action in ([1.0, 0.0], [2.0, 0.0], [3.0, 1.0], [3.0, 1.0]):
        manager.action = torch.tensor([action])
        costs.append(float(term(env)))
    # a constant rate costs nothing; the third step changes the second action's rate by 1, the fourth
    # stops both actions (rates 1 and 1 to 0)
    assert costs == [0.0, 0.0, 1.0, 2.0]
    term.reset([0])
    assert float(term(env)) == 0.0


@pytest.mark.unit
def test_action_acceleration_of_one_action_term_ignores_the_others():
    from rby1_lab.tasks.dance.mdp.rewards import action_acceleration_l2

    joints = SimpleNamespace(action_dim=1, raw_actions=torch.zeros(1, 1))
    manager = SimpleNamespace(total_action_dim=3, action=torch.zeros(1, 3), get_term=lambda name: joints)
    env = SimpleNamespace(num_envs=1, device="cpu", action_manager=manager)
    term = action_acceleration_l2(SimpleNamespace(params={"action_name": "joints"}), env)
    costs = []
    for joint_action, base_action in ((0.0, 5.0), (1.0, -5.0), (3.0, 5.0)):
        joints.raw_actions = torch.tensor([[joint_action]])
        manager.action = torch.tensor([[joint_action, base_action, base_action]])
        costs.append(float(term(env, action_name="joints")))
    # the joint action's rate goes from 1 to 2; the base actions swing by 10 and do not count
    assert costs == [0.0, 0.0, 1.0]
