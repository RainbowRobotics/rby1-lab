# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms of the dance tasks.

Tracking terms compare the robot with a :class:`~.commands.MotionPhaseCommand` at its command time,
which after a step is the time the step ended at. Penalty terms keep the motion inside what the
robot can do: joint speeds, joint torques, base acceleration, the balance of the robot on its wheels
and the clearance between its links (self-collision is not simulated).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from .commands import motion_command, wrap_angle

if TYPE_CHECKING:
    from pathlib import Path

    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg

    from .capsules import CapsuleSet

_command = motion_command
"""Former private name of :func:`~.commands.motion_command`, kept for code that imports it."""

_wrap = wrap_angle
"""Former private name of :func:`~.commands.wrap_angle`, kept for code that imports it."""


def joint_tracking_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """``exp(-mean((q - q_ref)^2) / std^2)`` over the tracked joints, ``std`` in [rad]."""
    command = motion_command(env, command_name)
    error = command.robot.data.joint_pos.torch[:, command.joint_ids] - command.ref_joint_pos
    return torch.exp(-torch.mean(torch.square(error), dim=1) / std**2)


def joint_velocity_tracking_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """``exp(-mean((qd - qd_ref)^2) / std^2)`` over the tracked joints, ``std`` in [rad/s]."""
    command = motion_command(env, command_name)
    error = command.robot.data.joint_vel.torch[:, command.joint_ids] - command.ref_joint_vel
    return torch.exp(-torch.mean(torch.square(error), dim=1) / std**2)


def keypoint_tracking_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """``exp(-mean |p - p_ref|^2 / std^2)`` over the keypoints, in the base frame (independent of the base error)."""
    command = motion_command(env, command_name)
    error = torch.sum(torch.square(command.keypoints_b - command.ref_keypoints_b), dim=-1)
    return torch.exp(-torch.mean(error, dim=1) / std**2)


def base_pose_tracking_exp(
    env: ManagerBasedRLEnv, command_name: str, position_std: float, yaw_std: float
) -> torch.Tensor:
    """Product of Gaussian kernels of the base position error [m] and yaw error [rad]."""
    command = motion_command(env, command_name)
    error = command.ref_base_pose - command.base_pose
    position = torch.sum(torch.square(error[:, :2]), dim=1) / position_std**2
    yaw = torch.square(wrap_angle(error[:, 2])) / yaw_std**2
    return torch.exp(-(position + yaw))


def base_velocity_tracking_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Gaussian kernel of the body-frame base velocity error ``(vx, vy, wz)``, ``std`` in [m/s] and [rad/s]."""
    command = motion_command(env, command_name)
    error = torch.sum(torch.square(command.base_vel_b - command.ref_base_vel_b), dim=1)
    return torch.exp(-error / std**2)


def base_acceleration_l2(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Squared base acceleration over the last step, linear [m/s^2] and angular [rad/s^2] summed."""
    command = motion_command(env, command_name)
    acceleration = (command.base_vel_w - command.previous_base_vel_w) / env.step_dt
    return torch.sum(torch.square(acceleration), dim=1)


class action_acceleration_l2(ManagerTermBase):
    """Squared second difference of the actions over the last three decisions, summed.

    The corrections are interpolated linearly between decisions, so a change of the action's rate between two
    decisions is a step in the target's velocity. ``action_name`` restricts the term to one action term (the
    joints: the base command is ramped by its acceleration limit anyway, and balance needs it to change
    quickly). The first two steps of an episode cost nothing: there are no earlier actions to compare with.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        name = cfg.params.get("action_name")
        self._term = env.action_manager.get_term(name) if name else None
        dim = self._term.action_dim if self._term is not None else env.action_manager.total_action_dim
        self._previous = torch.zeros(env.num_envs, dim, device=env.device)
        self._before_previous = torch.zeros(env.num_envs, dim, device=env.device)
        self._count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._previous[ids] = 0.0
        self._before_previous[ids] = 0.0
        self._count[ids] = 0

    def __call__(self, env: ManagerBasedRLEnv, action_name: str | None = None) -> torch.Tensor:
        action = env.action_manager.action if self._term is None else self._term.raw_actions
        second = action - 2.0 * self._previous + self._before_previous
        penalty = torch.sum(torch.square(second), dim=1) * (self._count >= 2)
        self._before_previous[:] = self._previous
        self._previous[:] = action
        self._count += 1
        return penalty


def joint_velocity_limit_penalty(env: ManagerBasedRLEnv, action_name: str, ratio: float = 1.0) -> torch.Tensor:
    """Squared joint speed above ``ratio`` times the action term's velocity limits, summed [rad^2/s^2].

    With ``ratio`` 1 the term is zero on the arms while their simulated speed clamp (the dance actuators'
    ``joint_velocity_limit``, the URDF limit) equals their command limit: the solver never lets a joint pass it.
    It acts on the torso and the head, whose command limits are about 0.9 times their clamps. On the robot,
    right_arm_3 and left_arm_3 overshoot the URDF limit at their current limit (1.2 to 1.4 times in the 1x runs on
    robot 1.60, 2026-11-24)
    and the runtime stops at 1.15 times (``DanceSafetyConfig.joint_speed_factor``); the simulation does not
    reproduce that overshoot, so neither this term nor the simulated speeds predict that stop.
    """
    term = env.action_manager.get_term(action_name)
    excess = torch.clamp(term.measured_joint_vel.abs() - ratio * term.velocity_limit, min=0.0)
    return torch.sum(torch.square(excess), dim=1)


def controller_tracking_penalty(env: ManagerBasedRLEnv, action_name: str, threshold: float) -> torch.Tensor:
    """Squared excess [rad^2] of the distance between the controller's reference and the joint over ``threshold``.

    The robot's controller declares a major fault when a joint is 0.2 rad from its reference.
    """
    term = env.action_manager.get_term(action_name)
    error = (term.reference - term.measured_joint_pos).abs()
    return torch.sum(torch.square(torch.clamp(error - threshold, min=0.0)), dim=1)


def torque_limit_penalty(
    env: ManagerBasedRLEnv,
    limits: dict[str, float],
    ratio: float = 0.9,
    asset_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Squared fraction by which joint torques exceed ``ratio`` of their limits, summed.

    The limits are the robot's (measured drive saturation, or the URDF where none was measured), not the
    simulation's effort limits. The torques of implicit actuators are estimates from the drive law.
    """
    asset: Articulation = env.scene[(asset_cfg or SceneEntityCfg("robot")).name]
    cache = getattr(env, "_dance_torque_limits", None)
    if cache is None or cache[0] is not limits:
        import isaaclab.utils.string as string_utils

        ids, _, values = string_utils.resolve_matching_names_values(limits, asset.joint_names)
        cache = (limits, ids, torch.tensor(values, device=env.device))
        env._dance_torque_limits = cache
    _, ids, values = cache
    torque = asset.actuators.applied_effort.torch[:, ids].abs()
    excess = torch.clamp(torque / values - ratio, min=0.0)
    return torch.sum(torch.square(excess), dim=1)


def tipping_margin_penalty(
    env: ManagerBasedRLEnv,
    support_polygon: Sequence[tuple[float, float]],
    margin: float,
    sensor_cfg: SceneEntityCfg | None = None,
    asset_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Squared distance [m] by which the zero-moment point leaves the support polygon shrunk by ``margin``.

    The zero-moment point comes from the reaction the base takes, see
    :func:`~.support_reaction.support_zmp_windows`; it includes the inertia of every moving link. The step
    is charged for the worst of its moving windows. Past two edges at once the squares of both add.

    Args:
        support_polygon: Vertices of the convex support polygon in the base frame [m], counterclockwise.
        margin: Distance inside the polygon the point must keep [m].
        sensor_cfg: The :class:`~.support_reaction.SupportReactionSensor` of the scene.
    """
    from .support_reaction import support_edge_distances, support_zmp_windows

    zmp = support_zmp_windows(env, sensor_cfg, asset_cfg)
    out = torch.clamp(margin - support_edge_distances(zmp, support_polygon), min=0.0)
    return torch.amax(torch.square(out).sum(dim=-1), dim=1)


def bounded_margin_score(distances: torch.Tensor, margin: float, max_distance: float) -> torch.Tensor:
    """Score in [0, 1] of zero-moment points from their distances to the support edges.

    One while every point keeps ``margin``; it falls with the square of the worst point's shortfall and is
    zero from ``max_distance`` of shortfall on.

    Args:
        distances: Distances of the points to the edges, inward positive (N, K, E) [m].
        margin: Distance inside the polygon the points must keep [m].
        max_distance: Shortfall at which the score reaches zero [m].

    Returns:
        Scores (N,).
    """
    out = torch.clamp(margin - distances, min=0.0)
    worst = torch.amax(torch.square(out).sum(dim=-1), dim=1)
    return 1.0 - torch.clamp(worst / max_distance**2, max=1.0)


def support_margin_reward(
    env: ManagerBasedRLEnv,
    support_polygon: Sequence[tuple[float, float]],
    margin: float,
    max_distance: float,
    sensor_cfg: SceneEntityCfg | None = None,
    asset_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Bounded form of :func:`tipping_margin_penalty`: one while the zero-moment point keeps ``margin``.

    With the weight ``w`` it equals ``w - (w / max_distance**2) * tipping_margin_penalty`` up to
    ``max_distance`` of shortfall and zero beyond. A step is never worth less than no step, so ending the
    episode early does not pay, which it did under the unbounded penalty while the exploration noise shook
    the torso.

    Args:
        support_polygon: Vertices of the convex support polygon in the base frame [m], counterclockwise.
        margin: Distance inside the polygon the point must keep [m].
        max_distance: Shortfall at which the reward reaches zero [m].
        sensor_cfg: The :class:`~.support_reaction.SupportReactionSensor` of the scene.
    """
    from .support_reaction import support_edge_distances, support_zmp_windows

    zmp = support_zmp_windows(env, sensor_cfg, asset_cfg)
    return bounded_margin_score(support_edge_distances(zmp, support_polygon), margin, max_distance)


def _capsule_set(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg | None, urdf: str | Path | None = None
) -> CapsuleSet:
    """The capsules of ``urdf`` (default :data:`~.capsules.DEFAULT_URDF`) on the links of the asset.

    Built on first use and kept on the environment per asset and URDF, so terms on two assets or URDFs do not share
    one set.

    Raises:
        ValueError: The URDF has no capsules, or none of its capsule pairs is checked (see
            :func:`~.capsules.capsule_pairs`).
    """
    from .capsules import DEFAULT_URDF, CapsuleSet, capsule_pairs, load_capsules

    name = (asset_cfg or SceneEntityCfg("robot")).name
    path = DEFAULT_URDF if urdf is None else urdf
    key = (name, str(path))
    cache: dict[tuple[str, str], CapsuleSet] | None = getattr(env, "_dance_capsules", None)
    if cache is None:
        cache = env._dance_capsules = {}
    capsule_set = cache.get(key)
    if capsule_set is None:
        capsules = load_capsules(path)
        # an empty set would report no distance at all, which reads as a robot that never comes close to itself
        if not capsules:
            raise ValueError(f"No collision capsules in {path}.")
        pairs = capsule_pairs(capsules, path)
        if not pairs:
            raise ValueError(f"No checked capsule pairs in {path}: it needs an arm or head capsule facing another.")
        asset: Articulation = env.scene[name]
        link_ids = [asset.find_bodies(c.link)[0][0] for c in capsules]
        capsule_set = cache[key] = CapsuleSet(link_ids, capsules, pairs, env.device)
    return capsule_set


def capsule_pair_names(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg | None = None, urdf: str | Path | None = None
) -> list[str]:
    """Names ``"<link>-<link>"`` of the checked capsule pairs, in the column order of :func:`capsule_distances`."""
    return list(_capsule_set(env, asset_cfg, urdf).pair_names)


def capsule_distances(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg | None = None, urdf: str | Path | None = None
) -> torch.Tensor:
    """Surface distances [m] between the robot's self-collision capsules, shape ``(N, pairs)``.

    Args:
        asset_cfg: The robot; defaults to the scene entity ``robot``.
        urdf: URDF with the capsules; defaults to :data:`~.capsules.DEFAULT_URDF` (Model M v1.2).
    """
    from isaaclab.utils.math import matrix_from_quat

    capsules = _capsule_set(env, asset_cfg, urdf)
    asset: Articulation = env.scene[(asset_cfg or SceneEntityCfg("robot")).name]
    ids = capsules.link_ids
    position = asset.data.body_pos_w.torch[:, ids]
    rotation = matrix_from_quat(asset.data.body_quat_w.torch[:, ids])
    return capsules.distances(position, rotation)


def self_collision_penalty(
    env: ManagerBasedRLEnv,
    threshold: float,
    asset_cfg: SceneEntityCfg | None = None,
    urdf: str | Path | None = None,
) -> torch.Tensor:
    """Squared depth [m^2] by which capsule pairs come closer than ``threshold`` [m], summed over pairs.

    The capsules are the robot's own self-collision shapes (:mod:`.capsules`) of ``urdf``, see
    :func:`capsule_distances`. Overlapping capsules (negative distance) grow the penalty until their axes cross, where
    the distance stops at minus the sum of their radii; the head and the base have no capsules (:mod:`.capsules`).
    """
    distances = capsule_distances(env, asset_cfg, urdf)
    return torch.sum(torch.square(torch.clamp(threshold - distances, min=0.0)), dim=1)
