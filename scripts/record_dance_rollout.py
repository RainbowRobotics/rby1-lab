# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Record one deterministic dance rollout in simulation as a motion file, for rendering and comparison.

The robot starts at the beginning of the motion, seeded and without joint noise or observation corruption,
and runs the decisions the runtime takes for the motion (:mod:`rby1_lab.tasks.dance.rollout`); the motion's
end is no termination, so an episode that ends is a failure and the recording stops there. Joint positions
and the planar base are sampled every physics step (``--rate`` subsamples them to a divisor of the physics
rate) and written in the motion-file format of ``tools/dance`` (``fps``, ``dof_names``, ``dof_positions``),
so ``tools/dance/render_motion.py`` renders it. A rollout that runs to the end also keeps its final state
when it falls on the recording grid.

``--policy checkpoint`` (the default) needs ``--checkpoint``. The checkpoint is checked against the
configuration its run recorded before the simulation starts, as in ``scripts/evaluate_dance.py``: without
``--motion`` or a motion override the motion it was trained on is recorded, a named one must have the same
content, and other control, action or observation-term settings stop the script unless
``--allow-config-mismatch KEY,KEY`` (or ``all``) names them. The ``--base-*`` and ``--wheel-speed-limit``
overrides are allowed differences. The metadata names files relative to the project and holds the motion's
sha256, the task's robot model (``robot_model``, by which ``tools/dance`` reads the file with that hardware
version's description) and the ``training`` block, with the differences the recording went ahead with.

.. code-block:: bash

    uv run --extra isaacsim python scripts/record_dance_rollout.py --checkpoint <model.pt> --output rollout.npz
    uv run --extra isaacsim python scripts/record_dance_rollout.py --policy zero --output playback.npz
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Record one dance rollout as a motion file.")
parser.add_argument("--task", type=str, default="Rby1Lab-Dance-RBY1-M")
parser.add_argument("--policy", choices=("checkpoint", "zero"), default="checkpoint")
parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint; required with --policy checkpoint.")
parser.add_argument("--motion", type=str, default=None, help="Reference motion; defaults to the checkpoint's (task's).")
parser.add_argument("--output", type=str, required=True)
parser.add_argument("--rate", type=float, default=50.0, help="Recording rate [Hz].")
parser.add_argument("--base-velocity", type=float, nargs=3, default=None, help="Override the SE(2) velocity limit.")
parser.add_argument("--base-acceleration", type=float, nargs=3, default=None, help="Override the SE(2) acceleration.")
parser.add_argument("--wheel-speed-limit", type=float, default=None, help="Override [rad/s]; 0 turns it off.")
parser.add_argument(
    "--allow-config-mismatch",
    "--allow_config_mismatch",
    dest="allow_config_mismatch",
    default="",
    metavar="KEYS",
    help="Record although these settings (comma-separated keys, or 'all') differ from the checkpoint's training run.",
)
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()
# before the simulator starts, which takes a minute to get to the point where the checkpoint is loaded
if args_cli.policy == "checkpoint" and not args_cli.checkpoint:
    parser.error("--policy checkpoint needs --checkpoint <model.pt> (or record the playback with --policy zero)")

import json  # noqa: E402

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
from rby1_lab.assets import rby1_models  # noqa: E402
from rby1_lab.tasks.dance.rollout import (  # noqa: E402
    before_each_physics_step,
    check_physics_step_sampling,
    decision_steps,
    ended_reasons,
    file_sha256,
    final_frame_on_grid,
    prepare_rollout_cfg,
    project_path,
    record_ended,
    require_training_config,
    task_robot_model,
)


def main() -> None:
    env_cfg, agent_cfg = resolve_task_config(
        args_cli.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides
    )
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    if args_cli.motion:
        env_cfg.commands.motion.motion_file = args_cli.motion
    base = env_cfg.actions.base
    changed = []
    if args_cli.base_velocity:
        base.velocity_limit = tuple(args_cli.base_velocity)
        changed.append("actions.base.velocity_limit")
    if args_cli.base_acceleration:
        base.acceleration_limit = tuple(args_cli.base_acceleration)
        changed.append("actions.base.acceleration_limit")
    if args_cli.wheel_speed_limit is not None:
        base.wheel_speed_limit = args_cli.wheel_speed_limit or None
        changed.append("actions.base.wheel_speed_limit")
    training = None
    if args_cli.policy == "checkpoint":
        # on the configuration as the command line left it; it also selects the run's motion
        training = require_training_config(
            args_cli.checkpoint,
            env_cfg,
            agent_cfg,
            overrides=overrides,
            motion_option=args_cli.motion or None,
            allow=args_cli.allow_config_mismatch,
            always_allowed=changed,
        )
    env_cfg.scene.num_envs = 1
    seed = prepare_rollout_cfg(env_cfg, agent_cfg, whole_motion=True)
    # the task's odometry noise goes with the corruption; this keeps an override of drift_std, which applies
    # whatever the corruption says, out of the deterministic recording
    env_cfg.observations.policy.base_pose_error.params["drift_std"] = 0.0

    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        base_env = env.unwrapped
        device = base_env.device
        if args_cli.policy == "checkpoint":
            runner = create_rsl_rl_runner(env, agent_cfg)
            runner.load(args_cli.checkpoint)
            policy = runner.get_inference_policy(device=device)
        else:
            policy = lambda obs: torch.zeros(1, env.num_actions, device=device)  # noqa: E731
        command = base_env.command_manager.get_term("motion")
        robot = command.robot
        joint_ids = list(command.joint_ids) + list(command.base_ids)
        names = list(command.joint_names) + ["base_x", "base_y", "base_yaw"]
        every = max(1, int(round(1.0 / (base_env.physics_dt * args_cli.rate))))
        fps = 1.0 / (base_env.physics_dt * every)
        if abs(fps - args_cli.rate) > 1e-6 * args_cli.rate:
            print(f"--rate {args_cli.rate:g} Hz is no divisor of the physics rate: recording at {fps:g} fps.")
        frames, counter = [], [0]

        def record_frame() -> None:
            if counter[0] % every == 0:
                frames.append(robot.data.joint_pos.torch[0, joint_ids].cpu().numpy().copy())
            counter[0] += 1

        before_each_physics_step(base_env.action_manager.get_term("joints"), record_frame)
        alive = torch.ones(1, dtype=torch.bool, device=device)
        ended_at = torch.full((1,), float("nan"), device=device)
        reason = None
        obs = env.get_observations()
        for step in range(decision_steps(command.motion.duration, base_env.step_dt)):
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
            if step == 0:
                check_physics_step_sampling(counter[0], 1, base_env.cfg.decimation)
            if record_ended(alive, ended_at, dones, (step + 1) * base_env.step_dt).any():
                reason = ended_reasons(base_env.termination_manager, [0])[0]
                break
        ended = None if reason is None else round(float(ended_at[0]), 2)
        if final_frame_on_grid(reason is not None, counter[0], every):
            frames.append(robot.data.joint_pos.torch[0, joint_ids].cpu().numpy().copy())
        positions = np.stack(frames)
        np.savez(
            args_cli.output,
            fps=np.float32(fps),
            dof_names=np.array(names),
            dof_positions=positions.astype(np.float32),
            metadata=json.dumps(
                {
                    "source": "scripts/record_dance_rollout.py",
                    "policy": args_cli.policy if args_cli.policy == "zero" else project_path(args_cli.checkpoint),
                    "motion": project_path(command.motion.path),
                    "ended_early_at_s": ended,
                    "ended_early_reason": reason,
                    "seed": seed,
                    "motion_sha256": file_sha256(command.motion.path),
                    # the hardware version of the task's robot: without it the tools would read a Model M v1.3
                    # rollout with the v1.2 description
                    rby1_models.MOTION_MODEL_ENTRY: rby1_models.motion_model_record(task_robot_model(env_cfg).urdf),
                    # the base limits the rollout ran with, the --base-* overrides included
                    "base_limits": {
                        "velocity_limit": list(base.velocity_limit),
                        "acceleration_limit": list(base.acceleration_limit),
                        "wheel_speed_limit": base.wheel_speed_limit,
                        "overridden": changed,
                    },
                    "training": training,
                }
            ),
        )
        outcome = "ran to the end" if reason is None else f"ended early at {ended} s ({', '.join(reason)})"
        print(f"wrote {args_cli.output}: {len(positions)} frames at {fps:g} fps, {outcome}")
        env.close()


if __name__ == "__main__":
    main()
