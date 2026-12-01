# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The joint limit proximity penalty of the reach and gear assembly tasks; the dance task's penalty terms, the action
term accessors they read and its self-collision capsule sets."""

from types import SimpleNamespace
from xml.etree import ElementTree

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


def _dance_term(**fields):
    """An action term that has only the public accessors the dance terms may read."""
    return SimpleNamespace(**{name: torch.tensor(value) for name, value in fields.items()})


def _dance_env(term):
    return SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda name: term))


@pytest.mark.unit
def test_penalties_read_only_public_accessors():
    from rby1_lab.tasks.dance.mdp.rewards import controller_tracking_penalty, joint_velocity_limit_penalty
    from rby1_lab.tasks.dance.mdp.terminations import controller_tracking_error_exceeded

    # a stand-in without _asset, _joint_ids or _velocity_limit: a term reading them would fail here
    term = _dance_term(
        measured_joint_pos=[[0.0, 1.0]],
        measured_joint_vel=[[2.5, -2.0]],
        velocity_limit=[2.0, 2.0],
        reference=[[0.21, 1.05]],
    )
    env = _dance_env(term)
    torch.testing.assert_close(joint_velocity_limit_penalty(env, "joints"), torch.tensor([0.25 + 0.0]))
    # 0.21 rad is 0.11 over a 0.1 threshold, 0.05 rad is under it
    torch.testing.assert_close(controller_tracking_penalty(env, "joints", 0.1), torch.tensor([0.11**2]))
    assert controller_tracking_error_exceeded(env, "joints", 0.2).tolist() == [True]
    assert controller_tracking_error_exceeded(env, "joints", 0.22).tolist() == [False]


@pytest.mark.unit
def test_joint_velocity_penalty_fires_above_the_command_limit():
    from rby1_lab.tasks.dance.mdp.rewards import joint_velocity_limit_penalty

    # right_arm_3 over its 3.1416 rad/s command limit, torso_0 under its 1.9
    term = _dance_term(measured_joint_vel=[[3.3, 1.0]], velocity_limit=[3.1416, 1.9])
    env = _dance_env(term)
    torch.testing.assert_close(joint_velocity_limit_penalty(env, "joints"), torch.tensor([(3.3 - 3.1416) ** 2]))
    # the ratio scales the limit: at half of it torso_0 is 0.05 rad/s over
    expected = (3.3 - 0.5 * 3.1416) ** 2 + (1.0 - 0.5 * 1.9) ** 2
    torch.testing.assert_close(joint_velocity_limit_penalty(env, "joints", ratio=0.5), torch.tensor([expected]))


@pytest.mark.unit
def test_motion_command_aliases():
    import math

    from rby1_lab.tasks.dance.mdp import commands, events, observations, rewards

    # the former private names stay importable and are the public functions
    assert rewards._command is commands.motion_command
    assert rewards._wrap is commands.wrap_angle
    assert events._command is commands.motion_command
    assert observations._command is commands.motion_command
    term = object()
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term={"motion": term}.__getitem__))
    assert commands.motion_command(env, "motion") is term
    wrapped = commands.wrap_angle(torch.tensor([1.5 * math.pi, -1.5 * math.pi, 0.25]))
    torch.testing.assert_close(wrapped, torch.tensor([-0.5 * math.pi, 0.5 * math.pi, 0.25]))


@pytest.mark.unit
def test_reference_action_accessors_expand_the_limits_per_joint():
    from rby1_lab.tasks.reach.mdp.actions import ReferenceJointPositionAction

    # the accessors read the term's state only, so a term built without a simulator shows them
    term = ReferenceJointPositionAction.__new__(ReferenceJointPositionAction)
    joint_pos = torch.tensor([[0.0, 0.1, 0.2, 0.3]])
    term._asset = SimpleNamespace(
        data=SimpleNamespace(joint_pos=SimpleNamespace(torch=joint_pos), joint_vel=SimpleNamespace(torch=-joint_pos))
    )
    term._num_joints = 2
    term._joint_names = ["torso_0", "right_arm_3"]
    term._joint_ids = torch.tensor([1, 3])
    term._velocity_limit = torch.tensor([1.9])
    term._acceleration_limit = torch.tensor([20.0, 80.0])
    term._limits = torch.tensor([[[-1.0, 1.0], [-2.0, 0.5]]])

    assert term.joint_names == ["torso_0", "right_arm_3"]
    term.joint_names.append("head_0")
    assert term.joint_names == ["torso_0", "right_arm_3"]
    assert term.joint_ids.tolist() == [1, 3]
    # one value for all joints reads as one per joint, as the generator applies it
    torch.testing.assert_close(term.velocity_limit, torch.tensor([1.9, 1.9]))
    torch.testing.assert_close(term.acceleration_limit, torch.tensor([20.0, 80.0]))
    assert term.position_limits is term._limits
    torch.testing.assert_close(term.measured_joint_pos, torch.tensor([[0.1, 0.3]]))
    torch.testing.assert_close(term.measured_joint_vel, torch.tensor([[-0.1, -0.3]]))


def _capsule_env(**assets):
    """A scene of assets whose bodies are the links of the Model M URDF, every capsule's link at the origin."""
    from rby1_lab.tasks.dance.mdp.capsules import DEFAULT_URDF

    links = [link.get("name") for link in ElementTree.parse(DEFAULT_URDF).getroot().findall("link")]
    for asset in assets.values():
        asset.find_bodies = lambda name: ([links.index(name)], [name])
        identity = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(1, len(links), 4)  # (x, y, z, w)
        asset.data = SimpleNamespace(
            body_pos_w=SimpleNamespace(torch=torch.zeros(1, len(links), 3)),
            body_quat_w=SimpleNamespace(torch=identity),
        )
    return SimpleNamespace(scene=assets, device="cpu")


def _without_capsules(source, target, prefix: str | tuple[str, ...]):
    """A copy of a URDF without the capsules of the links whose names start with ``prefix`` (or one of them)."""
    tree = ElementTree.parse(source)
    for link in tree.getroot().findall("link"):
        if link.get("name").startswith(prefix):
            for collision in link.findall("collision"):
                if collision.find("geometry/capsule") is not None:
                    link.remove(collision)
    tree.write(target)
    return target


@pytest.mark.unit
def test_capsule_sets_are_kept_per_asset_and_urdf(tmp_path):
    from isaaclab.managers import SceneEntityCfg

    from rby1_lab.tasks.dance.mdp.capsules import DEFAULT_URDF
    from rby1_lab.tasks.dance.mdp.rewards import capsule_distances, capsule_pair_names, self_collision_penalty
    from rby1_lab.tasks.dance.mdp.terminations import self_collision

    arms_only = _without_capsules(DEFAULT_URDF, tmp_path / "arms_only.urdf", "link_torso_")
    env = _capsule_env(robot=SimpleNamespace(), other=SimpleNamespace())
    full = capsule_pair_names(env)
    arms = capsule_pair_names(env, urdf=arms_only)
    # the Model M URDF: 17 capsules and 92 pairs; without the torso only the two arms face each other
    assert len(full) == 92
    assert arms and set(arms) < set(full)
    assert not any("torso" in pair for pair in arms)
    assert capsule_pair_names(env, urdf=str(DEFAULT_URDF)) == full
    assert capsule_distances(env, urdf=arms_only).shape == (1, len(arms))
    # every capsule's link at the origin: capsules overlap, and both terms read the set of the URDF they are given
    assert self_collision(env, 0.02, urdf=arms_only).tolist() == [True]
    depth = torch.clamp(0.04 - capsule_distances(env, urdf=arms_only), min=0.0)
    torch.testing.assert_close(self_collision_penalty(env, 0.04, urdf=arms_only), torch.square(depth).sum(dim=1))
    assert self_collision_penalty(env, 0.04, urdf=arms_only) != self_collision_penalty(env, 0.04)
    # one set per asset and URDF, built once and reused by the reward and the termination alike
    other = SceneEntityCfg("other")
    assert capsule_pair_names(env, other) == full
    assert set(env._dance_capsules) == {
        ("robot", str(DEFAULT_URDF)),
        ("robot", str(arms_only)),
        ("other", str(DEFAULT_URDF)),
    }
    cached = dict(env._dance_capsules)
    capsule_distances(env)
    self_collision_penalty(env, 0.04, urdf=arms_only)
    self_collision(env, 0.02, other)
    assert all(env._dance_capsules[key] is capsule_set for key, capsule_set in cached.items())
    assert len(env._dance_capsules) == len(cached)


@pytest.mark.unit
def test_a_urdf_without_capsules_is_refused(tmp_path):
    from rby1_lab.tasks.dance.mdp.capsules import DEFAULT_URDF, MOVING_PREFIXES
    from rby1_lab.tasks.dance.mdp.rewards import capsule_distances

    bare = _without_capsules(DEFAULT_URDF, tmp_path / "bare.urdf", "link_")
    with pytest.raises(ValueError, match="No collision capsules in .*bare.urdf"):
        capsule_distances(_capsule_env(robot=SimpleNamespace()), urdf=bare)
    # torso capsules alone face no arm or head capsule: no pair would be checked, so no distance could be reported
    torso_only = _without_capsules(DEFAULT_URDF, tmp_path / "torso_only.urdf", MOVING_PREFIXES)
    with pytest.raises(ValueError, match="No checked capsule pairs in .*torso_only.urdf"):
        capsule_distances(_capsule_env(robot=SimpleNamespace()), urdf=torso_only)
