# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset events of the RB-Y1 gear assembly task.

Isaac Lab's gear assembly events assume a robot whose arm joints come first in the articulation and whose
other joints all belong to the gripper. RB-Y1 has a torso, two arms, a head and wheels, so the grasp reset
is rewritten here for an explicit set of arm and finger joints. The gear type and the gear and base poses
are still sampled by the Isaac Lab terms (or the vectorized gear type term below), which the observations,
rewards and terminations of the example read through ``env._gear_type_manager``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

from isaaclab_tasks.contrib.deploy.mdp.events import randomize_gear_type

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv

GEAR_ASSET_NAMES = ("factory_gear_small", "factory_gear_medium", "factory_gear_large")
"""Scene names of the gears, in the order of the gear type indices of Isaac Lab's gear type manager."""

GEAR_TYPES = ("gear_small", "gear_medium", "gear_large")
"""Gear type names, in the order of the gear type indices."""


def finger_positions(gap: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Return the finger joint positions that leave ``gap`` [m] between the pads of a two-finger parallel gripper.

    Each finger opens by half the gap along its own joint axis; ``signs`` gives the joint direction that opens
    each finger (RB gripper: r1 opens towards negative, r2 towards positive positions).

    Args:
        gap: Distance between the finger pads. Shape is (N,).
        signs: Opening direction of each finger joint. Shape is (num_fingers,).

    Returns:
        Finger joint positions. Shape is (N, num_fingers).
    """
    return 0.5 * gap.unsqueeze(-1) * signs.unsqueeze(0)


class randomize_gear_type_vectorized(randomize_gear_type):
    """Isaac Lab's gear type term with the per-environment Python loop replaced by one tensor draw.

    The list of gear names that :class:`randomize_gear_type` keeps for other terms is updated from the
    drawn indices, so :meth:`get_all_gear_types` stays consistent.
    """

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        gear_types: Sequence[str] = GEAR_TYPES,
    ):
        if isinstance(env_ids, slice) or env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        choices = torch.tensor([self.gear_type_map[name] for name in gear_types], device=env.device)
        drawn = choices[torch.randint(len(choices), (len(env_ids),), device=env.device)]
        self._current_gear_type_indices[env_ids] = drawn
        for env_id, index in zip(env_ids.tolist(), drawn.tolist(), strict=True):
            self._current_gear_type[env_id] = GEAR_TYPES[index]


class set_rby1_grasp_pose(ManagerTermBase):
    """Place the RB-Y1 hand around the selected gear and close the fingers on it.

    The wrist pose is solved by damped least squares on the arm joints only, starting from the arm posture the
    reset left (the default posture, which is chosen near the centre of the gear placements). Joints outside
    the arm are neither moved nor written. Joint limits are enforced by clamping.

    The target wrist pose is the gear pose composed with ``grasp_rot_offset``, shifted by the gear's entry of
    ``gear_offsets_grasp`` plus a position noise drawn once per reset, both in that target frame. This is the
    convention of Isaac Lab's gear assembly terminations, which take the same offsets. The fingers are then
    written to touch the gear hub (gap = hub diameter + ``contact_clearance``) and
    commanded to ``squeeze`` below the hub diameter, so the finger drives grip with their effort limit from the
    first physics step and the gear does not drop while the fingers close.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self.robot: Articulation = env.scene[(params.get("robot_asset_cfg") or SceneEntityCfg("robot")).name]
        self.arm_ids = self.robot.find_joints(params["arm_joint_names"], preserve_order=True)[0]
        self.finger_ids = self.robot.find_joints(params["finger_joint_names"], preserve_order=True)[0]
        if len(self.arm_ids) != len(params["arm_joint_names"]):
            raise ValueError(f"Arm joints {params['arm_joint_names']} not all found: {self.arm_ids}")
        self.finger_signs = torch.tensor(params["finger_signs"], device=env.device, dtype=torch.float32)
        if len(self.finger_ids) != len(self.finger_signs):
            raise ValueError("One opening sign is needed per finger joint.")
        body_ids = self.robot.find_bodies(params["end_effector_body_name"])[0]
        if len(body_ids) != 1:
            raise ValueError(f"End-effector body '{params['end_effector_body_name']}' not found once: {body_ids}")
        self.eef_idx = body_ids[0]
        self.jacobi_body_idx = self.eef_idx - 1 if self.robot.is_fixed_base else self.eef_idx
        base_columns = 0 if self.robot.is_fixed_base else 6
        self.jacobi_columns = torch.tensor(self.arm_ids, device=env.device) + base_columns
        self.grasp_offsets = torch.tensor(
            [params["gear_offsets_grasp"][name] for name in GEAR_TYPES], device=env.device, dtype=torch.float32
        )
        self.hub_diameters = torch.tensor(
            [params["hub_diameters"][name] for name in GEAR_TYPES], device=env.device, dtype=torch.float32
        )
        self.grasp_rot_offset = torch.tensor(params["grasp_rot_offset"], device=env.device, dtype=torch.float32)
        # residual errors of the last solve, for tests and diagnostics
        self.last_position_error = torch.zeros(env.num_envs, device=env.device)
        self.last_rotation_error = torch.zeros(env.num_envs, device=env.device)

    def target_pose(self, env: ManagerBasedEnv, env_ids: torch.Tensor, noise: torch.Tensor):
        """Return the target wrist position and orientation in the world frame for the selected gears."""
        gear_index = env._gear_type_manager.get_all_gear_type_indices()[env_ids]
        positions = torch.stack([env.scene[name].data.root_link_pos_w.torch for name in GEAR_ASSET_NAMES], dim=1)
        orientations = torch.stack([env.scene[name].data.root_link_quat_w.torch for name in GEAR_ASSET_NAMES], dim=1)
        rows = torch.arange(len(env_ids), device=env.device)
        gear_pos = positions[env_ids][rows, gear_index]
        gear_quat = orientations[env_ids][rows, gear_index]
        target_quat = math_utils.quat_mul(gear_quat, self.grasp_rot_offset.expand(len(env_ids), 4))
        target_pos = gear_pos + math_utils.quat_apply(target_quat, self.grasp_offsets[gear_index] + noise)
        return target_pos, target_quat, gear_index

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        arm_joint_names: Sequence[str] = (),
        finger_joint_names: Sequence[str] = (),
        finger_signs: Sequence[float] = (),
        end_effector_body_name: str = "",
        gear_offsets_grasp: dict | None = None,
        hub_diameters: dict | None = None,
        grasp_rot_offset: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
        pos_randomization_range: dict | None = None,
        contact_clearance: float = 0.0005,
        squeeze: float = 0.01,
        max_iterations: int = 40,
        damping: float = 0.05,
        pos_threshold: float = 1.0e-4,
        rot_threshold: float = 1.0e-3,
        robot_asset_cfg: SceneEntityCfg | None = None,
    ):
        if isinstance(env_ids, slice) or env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        num = len(env_ids)
        if num == 0:
            return
        noise = torch.zeros(num, 3, device=env.device)
        if pos_randomization_range:
            for axis, key in enumerate("xyz"):
                low, high = pos_randomization_range.get(key, (0.0, 0.0))
                noise[:, axis] = math_utils.sample_uniform(low, high, (num,), device=env.device)
        target_pos, target_quat, gear_index = self.target_pose(env, env_ids, noise)

        limits = self.robot.data.joint_pos_limits.torch[env_ids][:, self.arm_ids]
        identity = torch.eye(6, device=env.device).unsqueeze(0)
        for _ in range(max_iterations):
            eef_pos = self.robot.data.body_pos_w.torch[env_ids, self.eef_idx]
            eef_quat = self.robot.data.body_quat_w.torch[env_ids, self.eef_idx]
            pos_error, rot_error = math_utils.compute_pose_error(eef_pos, eef_quat, target_pos, target_quat)
            position_norm = pos_error.norm(dim=-1)
            rotation_norm = rot_error.norm(dim=-1)
            if bool((position_norm < pos_threshold).all()) and bool((rotation_norm < rot_threshold).all()):
                break
            jacobian = self.robot.data.body_link_jacobian_w.torch[env_ids, self.jacobi_body_idx][
                :, :, self.jacobi_columns
            ]
            error = torch.cat((pos_error, rot_error), dim=-1).unsqueeze(-1)
            jjt = jacobian @ jacobian.transpose(1, 2) + (damping**2) * identity
            delta = (jacobian.transpose(1, 2) @ torch.linalg.solve(jjt, error)).squeeze(-1)
            arm_pos = self.robot.data.joint_pos.torch[env_ids][:, self.arm_ids] + delta
            arm_pos = torch.clamp(arm_pos, limits[..., 0], limits[..., 1])
            self.robot.write_joint_position_to_sim_index(position=arm_pos, joint_ids=self.arm_ids, env_ids=env_ids)
        self.last_position_error[env_ids] = position_norm
        self.last_rotation_error[env_ids] = rotation_norm

        arm_pos = self.robot.data.joint_pos.torch[env_ids][:, self.arm_ids]
        zeros_arm = torch.zeros_like(arm_pos)
        self.robot.write_joint_velocity_to_sim_index(velocity=zeros_arm, joint_ids=self.arm_ids, env_ids=env_ids)
        targets = self.robot.actuators.target_command
        targets.set_position_index(value=arm_pos, joint_ids=self.arm_ids, env_ids=env_ids)
        targets.set_velocity_index(value=zeros_arm, joint_ids=self.arm_ids, env_ids=env_ids)

        hub = self.hub_diameters[gear_index]
        contact = finger_positions(hub + contact_clearance, self.finger_signs)
        squeezed = finger_positions(torch.clamp(hub - squeeze, min=0.0), self.finger_signs)
        zeros_fingers = torch.zeros_like(contact)
        self.robot.write_joint_position_to_sim_index(position=contact, joint_ids=self.finger_ids, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=zeros_fingers, joint_ids=self.finger_ids, env_ids=env_ids)
        targets.set_position_index(value=squeezed, joint_ids=self.finger_ids, env_ids=env_ids)
        targets.set_velocity_index(value=zeros_fingers, joint_ids=self.finger_ids, env_ids=env_ids)


def randomize_grip_force(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    force_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
):
    """Draw a grip force per episode: the effort limit of the finger joints [N], uniform in ``force_range``.

    The finger drives are stiff and commanded inside the grasped object, so their effort limit is the force
    with which each finger presses, as with a current-limited gripper whose force is not known exactly.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    joint_ids = asset_cfg.joint_ids
    count = robot.num_joints if isinstance(joint_ids, slice) else len(joint_ids)
    force = math_utils.sample_uniform(*force_range, (len(env_ids), 1), device=env.device).expand(-1, count)
    robot.write_joint_effort_limit_to_sim_index(limits=force.contiguous(), joint_ids=joint_ids, env_ids=env_ids)
