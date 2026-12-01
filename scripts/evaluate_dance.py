# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a dance policy, or the plain playback of the reference, over the whole motion.

Every environment starts at the beginning of the motion without noise and runs to its end. The
figures are what decides whether a motion may go on the robot: joint and keypoint tracking error,
base pose error, peak joint speed against the URDF limits, the torque each gear passes on to the links
against its ratings (inverse dynamics of the simulated motion with the base's motion, computed by
``tools/dance/motion_torques.py`` in its own process), the balance margin of the robot on its wheels and
the closest approach of the links that stand in for self-collision. Episodes that end early (tracking or
base error too large) are reported.

``--policy zero`` sends zero actions: the joint targets are the reference and the base command is the
reference velocity, which is what the runtime streams in its playback stage.

Name the motion with ``env.commands.motion.motion_file=<absolute path of the npz>``: without it the task's
default, the synthetic ``test_groove_stance.npz``, is evaluated, not the motion the checkpoint was trained on.
The report's ``motion`` names the file that was used.

.. code-block:: bash

    uv run --extra isaacsim python scripts/evaluate_dance.py --task Rby1Lab-Dance-RBY1-M --policy zero \
        env.commands.motion.motion_file=<absolute path of the npz>
    uv run --extra isaacsim python scripts/evaluate_dance.py --task Rby1Lab-Dance-RBY1-M --checkpoint <model.pt> \
        env.commands.motion.motion_file=<absolute path of the npz>
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Evaluate a dance policy over the whole reference motion.")
parser.add_argument("--task", type=str, default="Rby1Lab-Dance-RBY1-M", help="Name of the task.")
parser.add_argument("--policy", choices=("checkpoint", "zero"), default="checkpoint", help="Policy to run.")
parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint. Defaults to the latest run.")
parser.add_argument("--num_envs", type=int, default=16, help="Number of environments (randomized plants).")
parser.add_argument("--output", type=str, default=None, help="Write the report (JSON) and the trace (npz) here.")
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

from isaaclab_tasks.utils import get_checkpoint_path, resolve_task_config  # noqa: E402

import rby1_lab.tasks  # noqa: F401, E402
from rby1_lab.tasks.dance.mdp.rewards import _capsule_set, capsule_distances  # noqa: E402
from rby1_lab.tasks.dance.mdp.support_reaction import support_edge_distances, support_zmp_windows  # noqa: E402


def gear_torque_report(
    positions: np.ndarray, dof_names: list[str], fps: float, lengths: list[int], output: Path | None
) -> dict:
    """Torques the gears pass on to the links, by ``tools/dance/motion_torques.py`` in a separate process.

    Pinocchio is not loaded into the simulator's process, where its native libraries could clash with Isaac Sim's.

    Args:
        positions: Joint and base positions (envs, physics steps, dofs).
        dof_names: Names of the last axis of ``positions``.
        fps: Physics rate [Hz].
        lengths: Physics steps of each environment that belong to its run (fewer for runs that ended early).
        output: Directory to keep the trajectory in; a temporary one if ``None``.
    """
    tool = Path(__file__).resolve().parents[1] / "tools" / "dance" / "motion_torques.py"
    with tempfile.TemporaryDirectory() as scratch:
        path = (output or Path(scratch)) / "physics_trajectory.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path, fps=np.float64(fps), dof_names=np.array(dof_names), positions=positions, lengths=np.array(lengths)
        )
        result = subprocess.run([sys.executable, str(tool), str(path)], capture_output=True, text=True)
    if result.returncode != 0:
        return {
            "error": result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "motion_torques.py failed"
        }
    return json.loads(result.stdout)


def main() -> None:
    env_cfg, agent_cfg = resolve_task_config(
        args_cli.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides
    )
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    # the whole motion from its start, without noise
    env_cfg.events.reset_to_reference.params.update({"random_start": False, "joint_position_noise": 0.0})
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.episode_length_s = 1.0e4
    rewards = env_cfg.rewards
    tipping = rewards.tipping_margin.params
    collision_threshold = rewards.self_collision.params["threshold"]

    checkpoint = None
    if args_cli.policy == "checkpoint":
        checkpoint = args_cli.checkpoint
        if checkpoint is None:
            log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
            checkpoint = get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)

    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        base_env = env.unwrapped
        device = base_env.device
        if checkpoint is not None:
            runner = create_rsl_rl_runner(env, agent_cfg)
            runner.load(checkpoint)
            policy = runner.get_inference_policy(device=device)
        else:
            policy = lambda obs: torch.zeros(env.num_envs, env.num_actions, device=device)  # noqa: E731

        command = base_env.command_manager.get_term("motion")
        joint_term = base_env.action_manager.get_term("joints")
        base_term = base_env.action_manager.get_term("base")
        robot = command.robot
        import isaaclab.utils.string as string_utils

        from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import URDF_VELOCITY_LIMIT

        _, _, urdf_values = string_utils.resolve_matching_names_values(
            URDF_VELOCITY_LIMIT, list(joint_term._joint_names)
        )
        urdf_velocity = torch.tensor(urdf_values, device=device)

        num_steps = int(math.floor(command.motion.duration / base_env.step_dt))
        alive = torch.ones(env.num_envs, dtype=torch.bool, device=device)
        ended_at = torch.full((env.num_envs,), float("nan"), device=device)
        records = {name: [] for name in ("joint_error", "keypoint_error", "base_position_error", "base_yaw_error")}
        peak_speed = torch.zeros(len(command.joint_ids), device=device)
        peak_controller_error = torch.zeros(len(command.joint_ids), device=device)
        zmp_margin, pair_distance = [], []
        zmp_margin_time = []
        # joint and base positions at every physics step: the torques need accelerations the policy steps miss
        dof_ids = list(command.joint_ids) + list(command.base_ids)
        physics_positions = []
        apply_joint_actions = joint_term.apply_actions

        def recording_apply_actions():
            physics_positions.append(robot.data.joint_pos.torch[:, dof_ids].clone())
            apply_joint_actions()

        joint_term.apply_actions = recording_apply_actions
        trace = {
            name: []
            for name in (
                "time",
                "joint_target",
                "joint_reference",
                "joint_position",
                "se2_command",
                "base_pose",
                "zmp_margin",
            )
        }

        obs = env.get_observations()
        for step in range(num_steps):
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
            # an episode that ends before the motion does is a failure; stop counting that environment
            ended = dones.bool() & alive
            if step + 1 >= num_steps - 1:
                # the motion ends now: that is completion, not failure
                break
            ended_at[ended] = (step + 1) * base_env.step_dt
            alive &= ~dones.bool()
            if not alive.any():
                break
            ids = alive.nonzero().squeeze(-1)
            joint_pos = robot.data.joint_pos.torch[:, command.joint_ids]
            records["joint_error"].append((joint_pos - command.ref_joint_pos)[ids].abs())
            records["keypoint_error"].append(
                torch.linalg.norm(command.keypoints_b - command.ref_keypoints_b, dim=-1)[ids]
            )
            error = command.ref_base_pose - command.base_pose
            records["base_position_error"].append(torch.linalg.norm(error[:, :2], dim=1)[ids])
            records["base_yaw_error"].append(torch.atan2(torch.sin(error[:, 2]), torch.cos(error[:, 2])).abs()[ids])
            controller_error = (joint_term.reference - joint_pos)[ids].abs().amax(dim=0)
            peak_controller_error = torch.maximum(peak_controller_error, controller_error)
            speed = robot.data.joint_vel.torch[ids][:, command.joint_ids].abs().amax(dim=0)
            peak_speed = torch.maximum(peak_speed, speed / urdf_velocity)
            # balance: zero-moment point margin inside the support polygon (same model as the penalty)
            # one margin per moving window of the step
            zmp = support_zmp_windows(base_env)
            margin = support_edge_distances(zmp, tipping["support_polygon"]).amin(dim=-1)
            zmp_margin.append(margin[ids])
            zmp_margin_time.append((step + 1) * base_env.step_dt)
            trace["zmp_margin"].append(margin[0].amin().clone())
            pair_distance.append(capsule_distances(base_env)[ids])
            trace["time"].append(torch.tensor([float(command.time[0])]))
            trace["joint_target"].append(joint_term.processed_actions[0].clone())
            trace["joint_reference"].append(command.ref_joint_pos[0].clone())
            trace["joint_position"].append(joint_pos[0].clone())
            trace["se2_command"].append(base_term.processed_actions[0].clone())
            trace["base_pose"].append(command.base_pose[0].clone())

        cat = lambda values: torch.cat([v.reshape(-1, *v.shape[1:]) for v in values]).float()  # noqa: E731
        joint_error = cat(records["joint_error"])
        keypoint_error = cat(records["keypoint_error"])
        physics_dt = base_env.physics_dt
        lengths = [
            int(round(float(t) / physics_dt)) if math.isfinite(t) else len(physics_positions) for t in ended_at.tolist()
        ]
        link_torque = gear_torque_report(
            torch.stack(physics_positions, dim=1).cpu().numpy(),
            [*command.joint_names, "base_x", "base_y", "base_yaw"],
            1.0 / physics_dt,
            lengths,
            Path(args_cli.output) if args_cli.output else None,
        )
        report = {
            "task": args_cli.task,
            "policy": args_cli.policy if checkpoint is None else checkpoint,
            "motion": str(command.motion.path),
            "motion_duration_s": round(command.motion.duration, 2),
            "environments": env.num_envs,
            "completed": int((~torch.isfinite(ended_at)).sum()),
            "ended_early_at_s": [round(float(t), 2) for t in ended_at[torch.isfinite(ended_at)].tolist()],
            "joint_error_deg": {
                "mean": round(math.degrees(float(joint_error.mean())), 2),
                "p95": round(math.degrees(float(torch.quantile(joint_error.flatten()[:1_000_000], 0.95))), 2),
                "worst_joint_mean": {
                    name: round(math.degrees(float(e)), 2)
                    for name, e in sorted(
                        zip(command.joint_names, joint_error.mean(dim=0).tolist(), strict=False), key=lambda kv: -kv[1]
                    )[:5]
                },
            },
            "keypoint_error_cm": {
                name: round(100.0 * float(e), 2)
                for name, e in zip(command.cfg.body_names, keypoint_error.mean(dim=0).tolist(), strict=False)
            },
            "base_position_error_cm": {
                "mean": round(100.0 * float(cat(records["base_position_error"]).mean()), 2),
                "max": round(100.0 * float(cat(records["base_position_error"]).max()), 2),
            },
            "base_yaw_error_deg": {
                "mean": round(math.degrees(float(cat(records["base_yaw_error"]).mean())), 2),
                "max": round(math.degrees(float(cat(records["base_yaw_error"]).max())), 2),
            },
            "peak_controller_error_rad (robot faults at 0.2)": {
                name: round(float(e), 3)
                for name, e in sorted(
                    zip(command.joint_names, peak_controller_error.tolist(), strict=False), key=lambda kv: -kv[1]
                )[:6]
            },
            "peak_speed_over_urdf_limit": {
                name: round(float(r), 3)
                for name, r in sorted(
                    zip(command.joint_names, peak_speed.tolist(), strict=False), key=lambda kv: -kv[1]
                )[:6]
            },
            "link_torque": link_torque,
            "min_zmp_margin_cm": round(100.0 * float(cat(zmp_margin).min()), 2),
            "min_zmp_margin_at_s": round(
                zmp_margin_time[min(range(len(zmp_margin)), key=lambda i: float(zmp_margin[i].min()))], 1
            ),
            "zmp_outside_support_s": round(
                float((cat(zmp_margin) < 0.0).float().mean(dim=1).sum()) * base_env.step_dt / env.num_envs, 3
            ),
            "min_capsule_distance_cm": round(100.0 * float(cat(pair_distance).min()), 2),
            "closest_capsule_pairs_cm": {
                name: round(100.0 * float(d), 1)
                for name, d in sorted(
                    zip(
                        _capsule_set(base_env, None).pair_names,
                        cat(pair_distance).min(dim=0).values.tolist(),
                        strict=True,
                    ),
                    key=lambda kv: kv[1],
                )[:6]
            },
            "capsule_penalty_threshold_cm": round(100.0 * collision_threshold, 1),
        }
        print(json.dumps(report, indent=1))
        if args_cli.output:
            out = Path(args_cli.output)
            out.mkdir(parents=True, exist_ok=True)
            (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
            np.savez(
                out / "trace.npz",
                joint_names=np.array(command.joint_names),
                step_dt=np.float32(base_env.step_dt),
                **{k: torch.stack(v).cpu().numpy() for k, v in trace.items()},
            )
            print(f"wrote {out}")
        env.close()


if __name__ == "__main__":
    main()
