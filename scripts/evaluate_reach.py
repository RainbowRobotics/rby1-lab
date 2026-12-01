# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a trained reach policy by its end-of-command tracking error.

The policy runs deterministically without observation noise. For every pose command the
position and orientation errors are sampled on the last step before the command is resampled,
which is the accuracy the arm settles to. The metrics logged during training are sampled at
episode resets instead and mix settled errors with the errors right after a new command.

Two further figures matter before a policy goes on a robot: the residual motion of the
end-effector during the last second of a command, which exposes oscillation around the target,
and the peak speed of the commanded joints over the whole run.

.. code-block:: bash

    uv run --extra isaacsim python scripts/evaluate_reach.py --task Rby1Lab-Reach-RBY1-A
    uv run --extra isaacsim python scripts/evaluate_reach.py --task Rby1Lab-Reach-RBY1-A-Bi --checkpoint <model.pt>
    uv run --extra isaacsim python scripts/evaluate_reach.py --task Rby1Lab-Reach-RBY1-A physics=newton_mjwarp
"""

"""Parse the command-line arguments first."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Evaluate a trained reach policy by its end-of-command tracking error.")
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint. Defaults to the latest run.")
parser.add_argument("--num_envs", type=int, default=512, help="Number of environments to simulate.")
parser.add_argument("--num_episodes", type=int, default=2, help="Number of episodes to evaluate per environment.")
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()

"""Rest everything follows."""

import math
import os

import gymnasium as gym
import torch

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

from isaaclab_tasks.utils import get_checkpoint_path, resolve_task_config

import rby1_lab.tasks  # noqa: F401


def main() -> None:
    """Run the policy and print the settled tracking error of every pose command."""
    env_cfg, agent_cfg = resolve_task_config(
        args_cli.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides
    )
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    checkpoint = args_cli.checkpoint
    if checkpoint is None:
        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        checkpoint = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        command_manager = env.unwrapped.command_manager
        terms = {name: command_manager.get_term(name) for name in command_manager.active_terms}
        samples = {name: {"position": [], "orientation": [], "tail_rms": [], "command": []} for name in terms}
        # running sums of the end-effector position over the last second of each command
        tail = {
            name: {
                "count": torch.zeros(env.num_envs, device=env.unwrapped.device, dtype=torch.float64),
                "sum": torch.zeros(env.num_envs, 3, device=env.unwrapped.device, dtype=torch.float64),
                "sum_sq": torch.zeros(env.num_envs, device=env.unwrapped.device, dtype=torch.float64),
            }
            for name in terms
        }
        robot = env.unwrapped.scene["robot"]
        # joints the policy commands; the other joints hold their posture
        action_manager = env.unwrapped.action_manager
        joint_names = [
            name for term in action_manager.active_terms for name in action_manager.get_term(term)._joint_names
        ]
        joint_ids = [robot.joint_names.index(name) for name in joint_names]
        max_joint_speed = torch.zeros(len(joint_ids), device=env.unwrapped.device)
        # tracking of the controller's reference and torque against the effort limit, at the policy rate
        reference_terms = [
            action_manager.get_term(term)
            for term in action_manager.active_terms
            if hasattr(action_manager.get_term(term), "reference")
        ]
        effort_limit = robot.data.joint_effort_limits.torch[0, joint_ids].abs().clamp(min=1.0e-6)
        tracking_samples, torque_samples = [], []

        step_dt = env.unwrapped.step_dt
        num_steps = args_cli.num_episodes * env.unwrapped.max_episode_length
        obs = env.get_observations()
        for _ in range(num_steps):
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)
            for name, term in terms.items():
                # commands with one step left are about to be resampled
                settled = (term.time_left > 0.0) & (term.time_left <= step_dt + 1.0e-6)
                samples[name]["position"].append(term.metrics["position_error"][settled].clone())
                samples[name]["orientation"].append(term.metrics["orientation_error"][settled].clone())
                samples[name]["command"].append(term.command[settled, :3].clone())
                # residual end-effector motion over the last second of the command
                # relative to the robot and in double precision: the variance of a millimeter-scale
                # motion is lost in single precision at world coordinates of tens of meters
                # the commanded point: a pose bank command may move it off the body origin (gripper tool centre point)
                point_pos_w = (
                    term.point_pose_w[0]
                    if hasattr(term, "point_pose_w")
                    else (term.robot.data.body_pos_w.torch[:, term.body_idx])
                )
                body_pos = point_pos_w - term.robot.data.root_pos_w.torch
                body_pos = body_pos.double()
                in_tail = (term.time_left > 0.0) & (term.time_left <= 1.0)
                tail[name]["count"] += in_tail
                tail[name]["sum"] += body_pos * in_tail.unsqueeze(-1)
                tail[name]["sum_sq"] += body_pos.square().sum(dim=-1) * in_tail
                count = tail[name]["count"][settled].clamp(min=1.0)
                mean = tail[name]["sum"][settled] / count.unsqueeze(-1)
                variance = tail[name]["sum_sq"][settled] / count - mean.square().sum(dim=-1)
                samples[name]["tail_rms"].append(variance.clamp(min=0.0).sqrt())
                # start over once the command is resampled, or the episode was reset
                for buffer in tail[name].values():
                    buffer[settled | ~in_tail] = 0.0
            joint_speed = robot.data.joint_vel.torch[:, joint_ids].abs().amax(dim=0)
            max_joint_speed = torch.maximum(max_joint_speed, joint_speed)
            if reference_terms:
                reference = torch.cat([term.reference for term in reference_terms], dim=-1)
                tracking_samples.append((reference - robot.data.joint_pos.torch[:, joint_ids]).abs().cpu())
            torque_samples.append((robot.data.applied_torque.torch[:, joint_ids].abs() / effort_limit).cpu())

        print(f"\n[evaluation] task: {args_cli.task}")
        print(f"  checkpoint: {checkpoint}")
        print(
            f"  {args_cli.num_envs} environments, {num_steps * step_dt:.0f} s each, policy rate {1.0 / step_dt:.0f} Hz"
        )
        for name, term in terms.items():
            position = torch.cat(samples[name]["position"])
            orientation = torch.cat(samples[name]["orientation"])
            success = (position < term.cfg.position_success_threshold) & (
                orientation < term.cfg.orientation_success_threshold
            )
            tail_rms = torch.cat(samples[name]["tail_rms"])
            command = torch.cat(samples[name]["command"])
            radius = (command - command.mean(dim=0)).norm(dim=-1)
            outer = radius >= radius.median()
            print(f"  command '{name}': {position.numel()} settled commands")
            print(
                f"    position error [cm]:    mean {position.mean() * 100:.2f}, median {position.median() * 100:.2f},"
                f" 95th pct {position.quantile(0.95) * 100:.2f}"
            )
            print(
                f"    orientation error [deg]: mean {math.degrees(orientation.mean()):.2f},"
                f" median {math.degrees(orientation.median()):.2f},"
                f" 95th pct {math.degrees(orientation.quantile(0.95)):.2f}"
            )
            print(
                f"    within {term.cfg.position_success_threshold * 100:.0f} cm and"
                f" {math.degrees(term.cfg.orientation_success_threshold):.1f} deg: {success.float().mean() * 100:.1f} %"
            )
            print(
                f"    position error by distance from the workspace center [cm]:"
                f" inner half {position[~outer].mean() * 100:.2f}, outer half {position[outer].mean() * 100:.2f}"
            )
            print(
                f"    end-effector motion in the last second [mm RMS]: mean {tail_rms.mean() * 1000:.3f},"
                f" 95th pct {tail_rms.quantile(0.95) * 1000:.3f}, max {tail_rms.max() * 1000:.3f}"
            )
        torque_ratio = torch.cat(torque_samples)
        tracking = torch.cat(tracking_samples) if tracking_samples else None
        print("  per joint (sampled at the policy rate):")
        header = f"{'|ref - q| p99.9 [rad]':>24}{'|torque| / limit p99.9':>25}{'max':>8}{'limit [Nm]':>12}"
        print(f"    {'joint':<14}{header}")
        for i, name in enumerate(joint_names):
            p999 = f"{float(tracking[:, i].quantile(0.999)):.4f}" if tracking is not None else "-"
            ratio = torque_ratio[:, i]
            print(
                f"    {name:<14}{p999:>24}{float(ratio.quantile(0.999)):>25.3f}{float(ratio.max()):>8.3f}"
                f"{float(effort_limit[i]):>12.1f}"
            )
        fastest = int(max_joint_speed.argmax())
        print(
            f"  peak speed of the commanded joints: {float(max_joint_speed.max()):.3f} rad/s ({joint_names[fastest]})"
        )
        env.close()


if __name__ == "__main__":
    main()
