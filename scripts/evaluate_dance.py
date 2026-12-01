# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a dance policy, or the plain playback of the reference, over the whole motion.

Every environment starts at the beginning of the motion, seeded and without joint noise or observation
corruption, and runs the decisions the runtime takes for the motion (:mod:`rby1_lab.tasks.dance.rollout`).
The odometry noise of the ``base_pose_error`` observation is part of that corruption, so the policy observes
without noise; only a ``drift_std`` override of the term would add some (``observation_drift_std_m`` in the
report, 0 without it).
The motion's end is no termination here, so every episode that ends is a failure; the report lists each
with its time and the termination terms that fired. The figures are what decides whether a motion may go
on the robot: joint and keypoint tracking error and base pose error against the reference at the time of
the measured state, peak joint speed against the URDF limits, the torque each gear passes on to the links
against its ratings (inverse dynamics of the simulated motion with the base's motion, computed by
``tools/dance/motion_torques.py`` in its own process), the balance margin of the robot on its wheels and the
closest approach of the links that stand in for self-collision. Peak speed, controller error, capsule
distance and the drives' effort and its saturation are sampled every physics step (250 Hz).

Reports with ``report_version`` 2 cannot be compared with earlier ones, which compared the state with the
reference one decision (0.1 s) later, left out the last 0.2 s, were not seeded and sampled the peaks at 10 Hz.

``--policy zero`` sends zero actions: the joint targets are the reference and the base command is the
reference velocity, which is what the runtime streams in its playback stage.

``--output`` also writes ``trace.npz``, one row per decision of environment 0 while it runs (no rows when
it ends in its first decision; ``trace_version`` 2): ``time`` is the motion time of the measured state and
``joint_reference`` the reference at that time; ``command_time`` is one decision later, the time the next
observation is built with
(files without ``trace_version`` hold it in ``time``). ``joint_target`` is the decision's target, the
reference at the state's time plus the correction, not the targets streamed during the decision (with
``smooth_targets`` those interpolate the correction and lead the reference by one decision).

A checkpoint is checked against the configuration its run recorded before the simulation starts
(:func:`rby1_lab.tasks.dance.rollout.require_training_config`): without a motion override the motion it was
trained on is evaluated, and an override (``env.commands.motion.motion_file=<npz>``) must have the same
content. Other control, action or observation-term settings than training stop the script, naming the keys;
``--allow-config-mismatch KEY,KEY`` (or ``all``) evaluates anyway. Differences of the simulation
(drives, USD, physics) and of observation parameters are printed and kept in the report's ``training`` block. Without
``--checkpoint`` the last checkpoint of the newest run (by its ``run.json``) is evaluated, or the one
``agent.load_run`` and ``agent.load_checkpoint`` select. ``--policy zero`` plays the task's default motion,
the synthetic ``test_groove_stance.npz``, unless one is named.

The report names files relative to the project and ties itself to a bundle by ``checkpoint_sha256``,
``motion_sha256`` (the bundle's ``sha256["motion.npz"]``) and ``assets.usd_sha256``. When the link torques
cannot be computed the report and the trace are still written, with the tool's error under ``link_torque``,
and the script prints the error and exits with status 1.

.. code-block:: bash

    uv run --extra isaacsim python scripts/evaluate_dance.py --task Rby1Lab-Dance-RBY1-M --policy zero \
        env.commands.motion.motion_file=<absolute path of the npz>
    uv run --extra isaacsim python scripts/evaluate_dance.py --task Rby1Lab-Dance-RBY1-M --checkpoint <model.pt>
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Evaluate a dance policy over the whole reference motion.")
parser.add_argument("--task", type=str, default="Rby1Lab-Dance-RBY1-M", help="Name of the task.")
parser.add_argument("--policy", choices=("checkpoint", "zero"), default="checkpoint", help="Policy to run.")
parser.add_argument(
    "--checkpoint", type=str, default=None, help="Model checkpoint. Defaults to the latest run (by its run.json)."
)
parser.add_argument("--num_envs", type=int, default=16, help="Number of environments (randomized plants).")
parser.add_argument("--output", type=str, default=None, help="Write the report (JSON) and the trace (npz) here.")
parser.add_argument(
    "--allow-config-mismatch",
    "--allow_config_mismatch",
    dest="allow_config_mismatch",
    default="",
    metavar="KEYS",
    help="Evaluate although these settings (comma-separated keys, or 'all') differ from the checkpoint's training run.",
)
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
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

from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import rby1_lab.tasks  # noqa: F401, E402
from rby1_lab.tasks.dance.mdp.capsules import DEFAULT_URDF  # noqa: E402
from rby1_lab.tasks.dance.mdp.noise_cfg import odometry_position_noise_std  # noqa: E402
from rby1_lab.tasks.dance.mdp.rewards import capsule_distances, capsule_pair_names  # noqa: E402
from rby1_lab.tasks.dance.mdp.support_reaction import support_edge_distances, support_zmp_windows  # noqa: E402
from rby1_lab.tasks.dance.rollout import (  # noqa: E402
    EFFORT_SATURATION,
    TORQUE_SMOOTHING,
    PhysicsExtremes,
    asset_record,
    before_each_physics_step,
    check_physics_step_sampling,
    decision_steps,
    default_checkpoint,
    ended_reasons,
    file_sha256,
    link_torque_report,
    outside_support_seconds,
    prepare_rollout_cfg,
    project_path,
    record_ended,
    require_training_config,
    summarize_tracking,
    torque_failure,
    tracking_errors,
)


def ranked(names: list[str], values: torch.Tensor, digits: int, *, smallest: bool = False, count: int = 6) -> dict:
    """The ``count`` largest (or smallest) of per-name ``values``, in that order, rounded to ``digits``."""
    pairs = sorted(zip(names, values.tolist(), strict=True), key=lambda kv: kv[1] if smallest else -kv[1])
    return {name: round(value, digits) for name, value in pairs[:count]}


def main() -> None:
    env_cfg, agent_cfg = resolve_task_config(
        args_cli.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides
    )
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    checkpoint, training = None, None
    if args_cli.policy == "checkpoint":
        checkpoint = args_cli.checkpoint
        if checkpoint is None:
            log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
            checkpoint = default_checkpoint(log_root, args_cli.task, agent_cfg.load_run, agent_cfg.load_checkpoint)
            print(f"[evaluate] no --checkpoint: evaluating {checkpoint}")
        # on the configuration as the command line left it; it also selects the run's motion
        training = require_training_config(
            checkpoint, env_cfg, agent_cfg, overrides=overrides, allow=args_cli.allow_config_mismatch
        )
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    seed = prepare_rollout_cfg(env_cfg, agent_cfg, whole_motion=True)
    rewards = env_cfg.rewards
    tipping = rewards.tipping_margin.params
    collision_threshold = rewards.self_collision.params["threshold"]

    with launch_simulation(env_cfg, args_cli):
        # USD once Kit runs, which brings its own pxr; before the rollout, so that a failure costs no evaluation
        assets = asset_record(env_cfg, DEFAULT_URDF)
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

        _, _, urdf_values = string_utils.resolve_matching_names_values(URDF_VELOCITY_LIMIT, command.joint_names)
        urdf_velocity = torch.tensor(urdf_values, device=device)

        step_dt, physics_dt = base_env.step_dt, base_env.physics_dt
        num_steps = decision_steps(command.motion.duration, step_dt)
        alive = torch.ones(env.num_envs, dtype=torch.bool, device=device)
        ended_at = torch.full((env.num_envs,), float("nan"), device=device)
        ended_terms: list[list[str]] = [[] for _ in range(env.num_envs)]
        records = {name: [] for name in ("joint_error", "keypoint_error", "base_position_error", "base_yaw_error")}
        zmp_margin, zmp_margin_time = [], []
        pair_names = capsule_pair_names(base_env)
        extremes = PhysicsExtremes(env.num_envs, len(command.joint_ids), len(pair_names), physics_dt, device)
        # joint and base positions at every physics step: the torques need accelerations the policy steps miss
        dof_ids = list(command.joint_ids) + list(command.base_ids)
        physics_positions = []

        def sample_physics_step() -> None:
            # the state the physics step starts from
            sample = len(physics_positions)
            physics_positions.append(robot.data.joint_pos.torch[:, dof_ids].clone())
            joint_pos = robot.data.joint_pos.torch[:, command.joint_ids]
            extremes.update(
                alive,
                speed_ratio=robot.data.joint_vel.torch[:, command.joint_ids].abs() / urdf_velocity,
                controller_error=(joint_term.reference - joint_pos).abs(),
                pair_distance=capsule_distances(base_env),
                time=sample * physics_dt,
                at_decision=sample > 0 and sample % base_env.cfg.decimation == 0,
            )
            # the drives' effort of the physics step before; the first sample would hold the reset's, which the
            # drives computed against targets no action had set yet
            if sample > 0:
                limit = robot.data.joint_effort_limits.torch[:, command.joint_ids]
                extremes.update_effort(
                    alive,
                    applied_ratio=robot.actuators.applied_effort.torch[:, command.joint_ids].abs() / limit,
                    computed_ratio=robot.actuators.computed_effort.torch[:, command.joint_ids].abs() / limit,
                )

        before_each_physics_step(joint_term, sample_physics_step)
        # shape of one row: environment 0 can end in its first decision, which leaves its trace without rows
        num_joints = len(command.joint_ids)
        trace_rows = {
            "time": (1,),
            "joint_target": (num_joints,),
            "joint_reference": (num_joints,),
            "joint_position": (num_joints,),
            "se2_command": tuple(base_term.processed_actions.shape[1:]),
            "base_pose": tuple(command.base_pose.shape[1:]),
            "zmp_margin": (),
            "command_time": (1,),
        }
        trace = {name: [] for name in trace_rows}

        obs = env.get_observations()
        for step in range(num_steps):
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
            if step == 0:
                check_physics_step_sampling(len(physics_positions), 1, base_env.cfg.decimation)
            # the motion's end is no termination here: an episode that ends is a failure; stop counting it
            ended = record_ended(alive, ended_at, dones, (step + 1) * step_dt)
            if ended.any():
                ids = ended.nonzero().squeeze(-1)
                for env_id, terms in zip(ids.tolist(), ended_reasons(base_env.termination_manager, ids), strict=True):
                    ended_terms[env_id] = terms
            if not alive.any():
                break
            ids = alive.nonzero().squeeze(-1)
            errors = tracking_errors(command)
            for name, values in records.items():
                values.append(errors[name][ids])
            # balance: zero-moment point margin inside the support polygon (same model as the penalty)
            # one margin per moving window of the step
            zmp = support_zmp_windows(base_env)
            margin = support_edge_distances(zmp, tipping["support_polygon"]).amin(dim=-1)
            zmp_margin.append(margin[ids])
            zmp_margin_time.append((step + 1) * step_dt)
            # environment 0 only while it runs: after an early end it restarts the motion
            if alive[0]:
                trace["time"].append(errors["time"][:1].clone())
                trace["joint_target"].append(joint_term.processed_actions[0].clone())
                trace["joint_reference"].append(errors["joint_reference"][0].clone())
                trace["joint_position"].append(robot.data.joint_pos.torch[0, command.joint_ids].clone())
                trace["se2_command"].append(base_term.processed_actions[0].clone())
                trace["base_pose"].append(command.base_pose[0].clone())
                trace["zmp_margin"].append(margin[0].amin().clone())
                trace["command_time"].append(command.time[:1].clone())
        # the state after the last physics step
        with torch.inference_mode():
            sample_physics_step()

        cat = lambda values: torch.cat([v.reshape(-1, *v.shape[1:]) for v in values]).float()  # noqa: E731
        tracking = summarize_tracking(
            {name: cat(values) for name, values in records.items()}, command.joint_names, command.cfg.body_names
        )
        lengths = [
            int(round(float(t) / physics_dt)) if math.isfinite(t) else len(physics_positions) for t in ended_at.tolist()
        ]
        link_torque = link_torque_report(
            torch.stack(physics_positions, dim=1).cpu().numpy(),
            [*command.joint_names, "base_x", "base_y", "base_yaw"],
            1.0 / physics_dt,
            lengths,
            Path(args_cli.output) if args_cli.output else None,
            urdf=DEFAULT_URDF,
            smoothing=TORQUE_SMOOTHING,
        )
        ended_early = torch.isfinite(ended_at)
        report = {
            "task": args_cli.task,
            "policy": args_cli.policy if checkpoint is None else project_path(checkpoint),
            "motion": project_path(command.motion.path),
            "motion_duration_s": round(command.motion.duration, 2),
            "environments": env.num_envs,
            "completed": int((~ended_early).sum()),
            "ended_early_at_s": [round(float(t), 2) for t in ended_at[ended_early].tolist()],
            **tracking,
            "peak_controller_error_rad (robot faults at 0.2)": ranked(
                command.joint_names, extremes.peak_controller_error, 3
            ),
            "peak_speed_over_urdf_limit": ranked(command.joint_names, extremes.peak_speed_ratio, 3),
            "link_torque": link_torque,
            "min_zmp_margin_cm": round(100.0 * float(cat(zmp_margin).min()), 2),
            "min_zmp_margin_at_s": round(
                zmp_margin_time[min(range(len(zmp_margin)), key=lambda i: float(zmp_margin[i].min()))], 1
            ),
            "zmp_outside_support_s": round(outside_support_seconds(zmp_margin, step_dt), 3),
            "min_capsule_distance_cm": round(100.0 * float(extremes.min_distance), 2),
            "closest_capsule_pairs_cm": ranked(pair_names, 100.0 * extremes.min_pair_distance, 1, smallest=True),
            "capsule_penalty_threshold_cm": round(100.0 * collision_threshold, 1),
            "report_version": 2,
            "report_note": (
                "Not comparable with reports without report_version: tracking is now measured against the reference"
                " at the time of the measured state (before: one decision later), the whole motion runs"
                f" ({num_steps} decisions), the run is seeded and the extrema are sampled every physics step. The"
                " 1 cm odometry noise of base_pose_error is observation corruption now and off;"
                " observation_drift_std_m is what a drift_std override of the term still adds (0 without one)."
                " Reports made before the odometry noise became corruption show observation_drift_std_m 0.01 and had"
                " the noise in the observation."
            ),
            "seed": seed,
            "ended_early_reason": [ended_terms[i] for i in ended_early.nonzero().squeeze(-1).tolist()],
            "min_capsule_distance_at_s": round(float(extremes.min_distance_time), 3),
            "min_capsule_distance_at_decisions_cm": round(100.0 * float(extremes.min_distance_at_decisions), 2),
            "peak_applied_effort_over_sim_limit": ranked(command.joint_names, extremes.peak_effort_ratio, 3),
            "peak_computed_effort_over_sim_limit": ranked(command.joint_names, extremes.peak_computed_effort_ratio, 3),
            "applied_effort_at_sim_limit_s": ranked(command.joint_names, extremes.effort_saturated_seconds, 3),
            "extrema_sampling_hz": round(1.0 / physics_dt),
            "extrema_note": (
                "peak_*, applied_effort_* and min_capsule_distance_* are sampled every physics step,"
                " min_capsule_distance_at_decisions_cm only at decisions (the sampling before report_version 2)."
                " An environment that ended early counts up to the state before its end (see ended_early_reason),"
                " so one that self_collision ended can show a larger distance than the one that ended it."
            ),
            "effort_note": (
                "Computed effort: the implicit drives' estimate stiffness * (target - position) + damping * (target"
                " velocity - velocity); applied effort: the same clipped at the simulated effort limit, so its peak"
                " is at most 1; Isaac Lab calls both approximate. Each is the effort of a physics step that ran: the"
                " value of the reset, computed before the first target, is left out."
                f" applied_effort_at_sim_limit_s is the most time in total one environment spent at"
                f" {EFFORT_SATURATION:g} of the limit or above. Where the simulated limit is the drive's current limit"
                " less its gravity share (rby1_drive_data.DANCE_EFFORT_LIMIT), this saturation is the simulation's only"
                " sign of that limit."
            ),
            "observation_drift_std_m": odometry_position_noise_std(env_cfg.observations.policy),
            "checkpoint_sha256": training["checkpoint_sha256"] if training else None,
            "motion_sha256": file_sha256(command.motion.path),
            "assets": assets,
            "torque_tool": {"urdf": project_path(DEFAULT_URDF), "smoothing_s": TORQUE_SMOOTHING},
            "training": training,
        }
        print(json.dumps(report, indent=1))
        if args_cli.output:
            out = Path(args_cli.output)
            out.mkdir(parents=True, exist_ok=True)
            (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
            np.savez(
                out / "trace.npz",
                joint_names=np.array(command.joint_names),
                step_dt=np.float32(step_dt),
                trace_version=np.int32(2),
                **{
                    name: torch.stack(rows).cpu().numpy() if rows else np.zeros((0, *trace_rows[name]), np.float32)
                    for name, rows in trace.items()
                },
            )
            print(f"wrote {out}")
        env.close()
        # after the report and the trace are written: a report without torques must not pass as a clean run
        if failure := torque_failure(link_torque):
            # printed here: Kit's shutdown ends the process before Python would print a SystemExit message
            print(f"error: {failure}", file=sys.stderr, flush=True)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
