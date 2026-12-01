# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check that the RB-Y1 gear assembly reset grasps the gear and that the hand keeps it, without a policy.

After every reset the script reports the residual of the grasp inverse kinematics and whether the selected
gear's hub sits between the two finger pads. It then runs the environment for two phases:

1. **hold**: zero actions, so the joint targets stay at the measured posture;
2. **lift**: the wrist rises ``--lift`` metres straight up, clear of the gear base;
3. **move**: the wrist circles in a horizontal plane (radius ``--radius``, speed ``--speed``), the kind of motion
   that carries a gear between placements.

Lift and circle are commanded by differential inverse kinematics of the wrist through the task's own action
(joint increments of ``0.025 * action``), so the grasp is tested without the gear touching anything.

During both phases it measures how far the gear slips in the hand (change of the gear position in the wrist
frame), how much it tilts against the wrist (angle between the gear and wrist z axes) and how many episodes end
early (gear dropped or tilted beyond the termination limits).

.. code-block:: bash

    uv run --extra isaacsim python scripts/check_gear_grasp.py --num_envs 64
    uv run --extra isaacsim python scripts/check_gear_grasp.py --num_envs 64 \
        env.scene.robot.actuators.right_gripper.joint_effort_limit=20.0
"""

"""Parse the command-line arguments first."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Check the RB-Y1 gear assembly grasp without a policy.")
parser.add_argument("--task", type=str, default="Rby1Lab-GearAssembly-RBY1-A", help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=64, help="Number of environments to simulate.")
parser.add_argument("--hold_time", type=float, default=2.0, help="Duration of the hold phase [s].")
parser.add_argument("--lift", type=float, default=0.05, help="Height the wrist rises before circling [m].")
parser.add_argument("--move_time", type=float, default=4.0, help="Duration of the circling phase [s].")
parser.add_argument("--radius", type=float, default=0.04, help="Radius of the wrist circle [m].")
parser.add_argument("--speed", type=float, default=0.15, help="Wrist speed on the circle [m/s].")
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()

"""Rest everything follows."""

import math

import gymnasium as gym
import torch

import isaaclab.utils.math as math_utils

from isaaclab_tasks.utils import resolve_task_config

import rby1_lab.tasks  # noqa: F401
from rby1_lab.tasks.gear_assembly.mdp.events import GEAR_ASSET_NAMES


def gear_state(env, gear_index):
    """Pose of each environment's selected gear in the world frame."""
    rows = torch.arange(env.num_envs, device=env.device)
    pos = torch.stack([env.scene[name].data.root_link_pos_w.torch for name in GEAR_ASSET_NAMES], dim=1)[
        rows, gear_index
    ]
    quat = torch.stack([env.scene[name].data.root_link_quat_w.torch for name in GEAR_ASSET_NAMES], dim=1)[
        rows, gear_index
    ]
    return pos, quat


def main() -> None:
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point", play_mode=False, overrides=overrides)
    env_cfg.scene.num_envs = args_cli.num_envs
    # long episodes: the check decides when to stop, the terminations still end dropped or tilted grasps
    env_cfg.episode_length_s = args_cli.hold_time + 1.0 + args_cli.move_time + 1.0
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        env.reset()
        robot = env.scene["robot"]
        grasp_term = env.event_manager.get_term_cfg("set_robot_to_grasp_pose").func
        wrist = robot.find_bodies(grasp_term.cfg.params["end_effector_body_name"])[0][0]
        pads = robot.find_bodies(["ee_finger_r1", "ee_finger_r2"], preserve_order=True)[0]
        gear_index = env._gear_type_manager.get_all_gear_type_indices().clone()
        offsets = grasp_term.grasp_offsets[gear_index]

        # grasp after reset
        position_error = grasp_term.last_position_error * 1000.0
        rotation_error = torch.rad2deg(grasp_term.last_rotation_error)
        wrist_pos = robot.data.body_pos_w.torch[:, wrist]
        wrist_quat = robot.data.body_quat_w.torch[:, wrist]
        gear_pos, gear_quat = gear_state(env, gear_index)
        # hub centre: the wrist position minus the grasp offset, which the IK placed on the gear's shaft axis
        hub = wrist_pos - math_utils.quat_apply(wrist_quat, offsets)
        pad_pos = robot.data.body_pos_w.torch[:, pads]
        closing = math_utils.quat_apply(
            wrist_quat, torch.tensor([[1.0, 0.0, 0.0]], device=env.device).expand(env.num_envs, 3)
        )
        along = torch.einsum("nkd,nd->nk", pad_pos - hub.unsqueeze(1), closing)
        between = (along[:, 0] > 0.0) & (along[:, 1] < 0.0)
        gap = (along[:, 0] - along[:, 1]) * 1000.0
        print(f"\n[grasp] {env.num_envs} environments, gear types {torch.bincount(gear_index, minlength=3).tolist()}")
        print(
            f"  IK residual: position max {position_error.max():.3f} mm, rotation max {rotation_error.max():.3f} deg,"
            f" {(position_error > 1.0).sum().item()} resets off by more than 1 mm"
        )
        if (position_error > 1.0).any():
            bad = (position_error > 1.0).nonzero().squeeze(-1)
            arm_ids = robot.find_joints([f"right_arm_{i}" for i in range(7)], preserve_order=True)[0]
            limits = robot.data.joint_pos_limits.torch[bad][:, arm_ids]
            q = robot.data.joint_pos.torch[bad][:, arm_ids]
            at_limit = ((q - limits[..., 0]).abs() < 1e-3) | ((q - limits[..., 1]).abs() < 1e-3)
            base = env.scene["factory_gear_base"].data.root_link_pos_w.torch[bad] - env.scene.env_origins[bad]
            for row, env_id in enumerate(bad.tolist()):
                limited = at_limit[row].nonzero().squeeze(-1).tolist()
                print(
                    f"    env {env_id}: off {position_error[env_id]:.1f} mm,"
                    f" gear base {base[row].cpu().numpy().round(3)}, joints at a limit {limited},"
                    f" q {q[row].cpu().numpy().round(2)}"
                )
        print(f"  hub between the pads: {between.float().mean() * 100:.1f} %, pad origin gap {gap.mean():.1f} mm")
        arm_ids = robot.find_joints([f"right_arm_{i}" for i in range(7)], preserve_order=True)[0]
        q_arm = robot.data.joint_pos.torch[:, arm_ids]
        limits = robot.data.joint_pos_limits.torch[:, arm_ids]
        reset_margin = torch.minimum(q_arm - limits[..., 0], limits[..., 1] - q_arm)
        print(f"  joint limit margin after reset, min per joint [rad]: {reset_margin.amin(0).cpu().numpy().round(2)}")
        print(f"  right_arm_6 after reset [rad]: {q_arm[:, 6].min():.2f} to {q_arm[:, 6].max():.2f}")

        def relative_pose():
            wrist_pos = robot.data.body_pos_w.torch[:, wrist]
            wrist_quat = robot.data.body_quat_w.torch[:, wrist]
            pos, quat = gear_state(env, gear_index)
            local = math_utils.quat_apply(math_utils.quat_inv(wrist_quat), pos - wrist_pos)
            z_gear = math_utils.quat_apply(
                quat, torch.tensor([[0.0, 0.0, 1.0]], device=env.device).expand(env.num_envs, 3)
            )
            z_wrist = math_utils.quat_apply(
                wrist_quat, torch.tensor([[0.0, 0.0, 1.0]], device=env.device).expand(env.num_envs, 3)
            )
            tilt = torch.rad2deg(torch.acos(torch.clamp((z_gear * z_wrist).sum(-1), -1.0, 1.0)))
            return local, tilt

        start_local, _ = relative_pose()
        ended = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        step_dt = env.step_dt
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        phases = {
            "hold": int(args_cli.hold_time / step_dt),
            "lift": int(1.0 / step_dt),
            "move": int(args_cli.move_time / step_dt),
        }
        arm = robot.find_joints([f"right_arm_{i}" for i in range(7)], preserve_order=True)[0]
        jacobi_body = wrist - 1  # fixed base
        scale = env.action_manager.get_term("arm_action").cfg.scale
        speed = torch.zeros(env.num_envs, device=env.device)
        time = 0.0

        def track(velocity):
            """Actions that move the wrist at ``velocity`` [m/s] for one policy step, keeping its orientation."""
            jacobian = robot.data.body_link_jacobian_w.torch[:, jacobi_body][:, :, arm]
            twist = torch.cat((velocity, torch.zeros_like(velocity)), dim=-1).unsqueeze(-1) * step_dt
            jjt = jacobian @ jacobian.transpose(1, 2) + 1.0e-4 * torch.eye(6, device=env.device)
            delta = (jacobian.transpose(1, 2) @ torch.linalg.solve(jjt, twist)).squeeze(-1)
            return torch.clamp(delta / scale, -1.0, 1.0)

        for phase, steps in phases.items():
            slip = torch.zeros(env.num_envs, device=env.device)
            tilt_max = torch.zeros(env.num_envs, device=env.device)
            ended_before = ended.clone()
            for step in range(steps):
                velocity = torch.zeros(env.num_envs, 3, device=env.device)
                if phase == "lift":
                    velocity[:, 2] = args_cli.lift  # over one second
                elif phase == "move":
                    angle = args_cli.speed / args_cli.radius * step * step_dt
                    velocity[:, 0] = -args_cli.speed * math.sin(angle)
                    velocity[:, 1] = args_cli.speed * math.cos(angle)
                actions[:] = track(velocity) if phase != "hold" else 0.0
                with torch.inference_mode():
                    _, _, terminated, truncated, _ = env.step(actions)
                time += step_dt
                ended |= terminated | truncated
                local, tilt = relative_pose()
                alive = ~ended
                slip = torch.where(alive, torch.maximum(slip, (local - start_local).norm(dim=-1)), slip)
                tilt_max = torch.where(alive, torch.maximum(tilt_max, tilt), tilt_max)
                if phase != "hold":
                    speed = torch.maximum(speed, robot.data.body_lin_vel_w.torch[:, wrist].norm(dim=-1))
            new_ends = ended & ~ended_before
            alive = ~ended
            print(f"[{phase}] {steps * step_dt:.1f} s")
            print(f"  episodes ended (gear dropped or tilted): {new_ends.sum().item()} of {env.num_envs}")
            if alive.any():
                print(
                    f"  gear slip in the hand [mm]: mean {slip[alive].mean() * 1000:.2f},"
                    f" 95th pct {slip[alive].quantile(0.95) * 1000:.2f}, max {slip[alive].max() * 1000:.2f}"
                )
                print(
                    f"  gear tilt against the wrist [deg]: mean {tilt_max[alive].mean():.2f},"
                    f" 95th pct {tilt_max[alive].quantile(0.95):.2f}, max {tilt_max[alive].max():.2f}"
                )
            for index, name in enumerate(("small", "medium", "large")):
                sel = gear_index == index
                if sel.any():
                    print(
                        f"    {name}: ended {(new_ends & sel).sum().item()}/{sel.sum().item()},"
                        f" slip max {slip[sel & alive].max() * 1000 if (sel & alive).any() else float('nan'):.2f} mm"
                    )
        print(f"  peak wrist speed while moving: {speed.max():.2f} m/s")
        env.close()


if __name__ == "__main__":
    main()
