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
from rby1_lab.tasks.dance.mdp.noise_cfg import odometry_position_noise_std  # noqa: E402
from rby1_lab.tasks.dance.mdp.rewards import capsule_distances, capsule_pair_names  # noqa: E402
from rby1_lab.tasks.dance.mdp.support_reaction import support_edge_distances, support_zmp_windows  # noqa: E402
from rby1_lab.tasks.dance.rollout import (  # noqa: E402
    TORQUE_SMOOTHING,
    DanceMetrics,
    EvaluationRun,
    asset_record,
    before_each_physics_step,
    check_physics_step_sampling,
    decision_steps,
    default_checkpoint,
    link_torque_report,
    prepare_rollout_cfg,
    require_training_config,
    task_robot_model,
    torque_failure,
    tracking_errors,
)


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
    # the hardware version of the task's robot: its URDF is the one of the capsules and of the torque tool
    robot_model = task_robot_model(env_cfg)
    rewards = env_cfg.rewards
    tipping = rewards.tipping_margin.params
    collision_threshold = rewards.self_collision.params["threshold"]

    with launch_simulation(env_cfg, args_cli):
        # USD once Kit runs, which brings its own pxr; before the rollout, so that a failure costs no evaluation
        assets = asset_record(env_cfg, robot_model.urdf)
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
        run = EvaluationRun(
            task=args_cli.task,
            policy=args_cli.policy,
            checkpoint=checkpoint,
            motion=command.motion.path,
            motion_duration=command.motion.duration,
            decisions=num_steps,
            seed=seed,
            capsule_threshold=collision_threshold,
            observation_drift_std=odometry_position_noise_std(env_cfg.observations.policy),
            training=training,
            assets=assets,
            torque_urdf=robot_model.urdf,
            torque_smoothing=TORQUE_SMOOTHING,
        )
        metrics = DanceMetrics(
            env.num_envs,
            command.joint_names,
            command.cfg.body_names,
            capsule_pair_names(base_env, urdf=robot_model.urdf),
            physics_dt=physics_dt,
            decimation=base_env.cfg.decimation,
            device=device,
        )
        # joint and base positions at every physics step: the torques need accelerations the policy steps miss
        dof_ids = list(command.joint_ids) + list(command.base_ids)

        def sample_physics_step() -> None:
            # the state the physics step starts from, and the drives' effort of the physics step before
            joint_pos = robot.data.joint_pos.torch
            limit = robot.data.joint_effort_limits.torch[:, command.joint_ids]
            metrics.sample_physics_step(
                joint_pos[:, dof_ids],
                speed_ratio=robot.data.joint_vel.torch[:, command.joint_ids].abs() / urdf_velocity,
                controller_error=(joint_term.reference - joint_pos[:, command.joint_ids]).abs(),
                pair_distance=capsule_distances(base_env, urdf=robot_model.urdf),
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
                check_physics_step_sampling(metrics.physics_samples, 1, base_env.cfg.decimation)
            # the motion's end is no termination here: an episode that ends is a failure; stop counting it
            metrics.end_step(step, dones, base_env.termination_manager)
            if not metrics.alive.any():
                break
            errors = tracking_errors(command)
            # balance: zero-moment point margin inside the support polygon (same model as the penalty)
            # one margin per moving window of the step
            zmp = support_zmp_windows(base_env)
            margin = support_edge_distances(zmp, tipping["support_polygon"]).amin(dim=-1)
            metrics.record_decision(errors, margin)
            # environment 0 only while it runs: after an early end it restarts the motion
            if metrics.alive[0]:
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

        link_torque = link_torque_report(
            metrics.physics_trajectory(),
            [*command.joint_names, "base_x", "base_y", "base_yaw"],
            1.0 / physics_dt,
            metrics.physics_lengths(),
            Path(args_cli.output) if args_cli.output else None,
            urdf=run.torque_urdf,
            smoothing=run.torque_smoothing,
        )
        report = metrics.report(run, link_torque)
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
