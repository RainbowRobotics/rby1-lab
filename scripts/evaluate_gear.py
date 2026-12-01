# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a gear assembly policy: insertion success, how episodes end, and what the arm does on the way.

The policy runs deterministically. For every episode the script records, on the last state before the reset,
where the centre of the held gear is relative to its shaft on the gear base. The gear origin coincides with the
base origin when assembled, so a free turn of the gear about its shaft would count as error if origins were
compared; the gear centre (origin + orientation * shaft offset) is compared with the shaft instead. Success follows
the Factory gear-mesh criterion: within 2.5 mm of the shaft in the base's x-y plane and within 1 mm along its
z axis. Episodes end by time-out, a dropped gear or a gear tilted in the hand.

On the arm it reports the smallest distance of the commanded joints to their limits and the 99.9th percentile of
the applied torque against the effort limit, sampled at the policy rate.

.. code-block:: bash

    uv run --extra isaacsim python scripts/evaluate_gear.py --task Rby1Lab-GearAssembly-RBY1-A --checkpoint <model.pt>
    uv run --extra isaacsim python scripts/evaluate_gear.py --task IsaacContrib-Deploy-GearAssembly-UR10e-2F140 \\
        --checkpoint <model.pt> --no_noise
"""

"""Parse the command-line arguments first."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Evaluate a gear assembly policy.")
parser.add_argument("--task", type=str, default="Rby1Lab-GearAssembly-RBY1-A", help="Name of the task.")
parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint.")
parser.add_argument("--num_envs", type=int, default=256, help="Number of environments to simulate.")
parser.add_argument("--episodes", type=int, default=2, help="Episodes per environment.")
parser.add_argument("--no_noise", action="store_true", help="Disable the observation noise (perception error).")
parser.add_argument("--out", type=str, default=None, help="JSON file for the per-episode results.")
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()

"""Rest everything follows."""

import json

import gymnasium as gym
import numpy as np
import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

from isaaclab_tasks.utils import resolve_task_config

import rby1_lab.tasks  # noqa: F401

GEAR_NAMES = ("small", "medium", "large")


def summarize(rows: list[dict], step_dt: float) -> dict:
    """Success and ending statistics of a list of episodes."""
    if not rows:
        return {}
    dxy = np.array([row["dxy_mm"] for row in rows])
    dz = np.array([row["dz_mm"] for row in rows])
    ends = np.array([row["end"] for row in rows])
    first = np.array([row["first_success_step"] for row in rows])
    success = (dxy < 2.5) & (np.abs(dz) < 1.0)
    return {
        "episodes": len(rows),
        "success_rate": round(float(success.mean()), 4),
        "within_5mm_rate": round(float(((dxy < 5.0) & (np.abs(dz) < 5.0)).mean()), 4),
        "ever_succeeded_rate": round(float((first >= 0).mean()), 4),
        "time_to_first_success_s_median": round(float(np.median(first[first >= 0]) * step_dt), 3)
        if (first >= 0).any()
        else None,
        "dxy_mm_median": round(float(np.median(dxy)), 2),
        "dz_mm_median": round(float(np.median(dz)), 2),
        "end_time_out": round(float((ends == "time_out").mean()), 4),
        "end_dropped": round(float((ends == "dropped").mean()), 4),
        "end_tilted": round(float((ends == "tilted").mean()), 4),
    }


def main() -> None:
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point", overrides=overrides)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.no_noise:
        env_cfg.observations.policy.enable_corruption = False
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        base_env = env.unwrapped
        n, device = base_env.num_envs, base_env.device
        base = base_env.scene["factory_gear_base"]
        gears = [base_env.scene[f"factory_gear_{name}"] for name in GEAR_NAMES]
        manager = base_env._gear_type_manager
        terms = base_env.termination_manager
        rows_index = torch.arange(n, device=device)
        z_axis = torch.tensor([0.0, 0.0, 1.0], device=device).expand(n, 3)
        shaft_offsets = torch.tensor(
            [base_env.cfg.gear_offsets[f"gear_{name}"] for name in GEAR_NAMES], device=device, dtype=torch.float32
        )
        robot = base_env.scene["robot"]
        arm = robot.find_joints(base_env.action_manager.get_term("arm_action")._joint_names, preserve_order=True)[0]
        limits = robot.data.joint_pos_limits.torch[0, arm]
        effort_limit = robot.data.joint_effort_limits.torch[0, arm].abs().clamp(min=1.0e-6)
        torque_ratio, limit_margin = [], torch.full((len(arm),), float("inf"), device=device)

        def gear_state():
            types = manager.get_all_gear_type_indices().clone()
            pos = torch.stack([gear.data.root_link_pos_w.torch for gear in gears], 1)[rows_index, types]
            quat = torch.stack([gear.data.root_link_quat_w.torch for gear in gears], 1)[rows_index, types]
            base_pos, base_quat = base.data.root_link_pos_w.torch, base.data.root_link_quat_w.torch
            offset = shaft_offsets[types]
            centre = pos + quat_apply(quat, offset)
            shaft = base_pos + quat_apply(base_quat, offset)
            relative = quat_apply_inverse(base_quat, centre - shaft)
            tilt = torch.acos(
                torch.clamp((quat_apply(quat, z_axis) * quat_apply(base_quat, z_axis)).sum(-1), -1.0, 1.0)
            )
            return types, relative, tilt

        obs = env.get_observations()
        episodes = []
        counted = torch.zeros(n, dtype=torch.long, device=device)
        first_success = torch.full((n,), -1, dtype=torch.long, device=device)
        step_in_episode = torch.zeros(n, dtype=torch.long, device=device)
        types, relative, tilt = gear_state()
        max_steps = int(base_env.max_episode_length) * (args_cli.episodes + 1) + 10
        for _ in range(max_steps):
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)
            q = robot.data.joint_pos.torch[:, arm]
            limit_margin = torch.minimum(limit_margin, torch.minimum(q - limits[:, 0], limits[:, 1] - q).amin(dim=0))
            torque_ratio.append((robot.data.applied_torque.torch[:, arm].abs() / effort_limit).cpu())
            dropped = terms.get_term("gear_dropped").clone()
            tilted = terms.get_term("gear_orientation_exceeded").clone()
            time_out = terms.get_term("time_out").clone()
            success_now = (relative[:, :2].norm(dim=1) < 0.0025) & (relative[:, 2].abs() < 0.001)
            first_success = torch.where((first_success < 0) & success_now, step_in_episode, first_success)
            done_ids = torch.nonzero(dones).flatten()
            for i in done_ids.tolist():
                if counted[i] < args_cli.episodes:
                    end = "time_out" if bool(time_out[i]) else "dropped" if bool(dropped[i]) else "tilted"
                    episodes.append(
                        {
                            "gear": GEAR_NAMES[int(types[i])],
                            "dxy_mm": float(relative[i, :2].norm() * 1000),
                            "dz_mm": float(relative[i, 2] * 1000),
                            "tilt_deg": float(torch.rad2deg(tilt[i])),
                            "end": end if bool(time_out[i] | dropped[i] | tilted[i]) else "other",
                            "steps": int(step_in_episode[i]),
                            "first_success_step": int(first_success[i]),
                        }
                    )
                counted[i] += 1
            step_in_episode += 1
            step_in_episode[done_ids] = 0
            first_success[done_ids] = -1
            types, relative, tilt = gear_state()
            if bool((counted >= args_cli.episodes).all()):
                break

        torque = torch.cat(torque_ratio)
        result = {
            "task": args_cli.task,
            "checkpoint": args_cli.checkpoint,
            "noise": not args_cli.no_noise,
            "policy_dt": base_env.step_dt,
            "all": summarize(episodes, base_env.step_dt),
            **{
                name: summarize([row for row in episodes if row["gear"] == name], base_env.step_dt)
                for name in GEAR_NAMES
            },
            "arm_joint_limit_margin_min_rad": [round(float(v), 3) for v in limit_margin],
            "arm_torque_ratio_p999": [round(float(v), 3) for v in torque.quantile(0.999, dim=0)],
        }
        print("[evaluation]", json.dumps(result, indent=1))
        if args_cli.out:
            with open(args_cli.out, "w") as file:
                json.dump({"summary": result, "episodes": episodes}, file, indent=1)
        env.close()


if __name__ == "__main__":
    main()
