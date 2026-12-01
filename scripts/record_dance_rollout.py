# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Record one deterministic dance rollout in simulation as a motion file, for rendering and comparison.

The robot starts at the beginning of the motion without noise. Joint positions and the planar base are
sampled every physics step (``--rate`` subsamples them) and written in the motion-file format of
``tools/dance`` (``fps``, ``dof_names``, ``dof_positions``), so ``tools/dance/render_motion.py`` renders it.

.. code-block:: bash

    uv run --extra isaacsim python scripts/record_dance_rollout.py --checkpoint <model.pt> --output rollout.npz
    uv run --extra isaacsim python scripts/record_dance_rollout.py --policy zero --output playback.npz
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Record one dance rollout as a motion file.")
parser.add_argument("--task", type=str, default="Rby1Lab-Dance-RBY1-M")
parser.add_argument("--policy", choices=("checkpoint", "zero"), default="checkpoint")
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--motion", type=str, default=None, help="Reference motion; defaults to the task's.")
parser.add_argument("--output", type=str, required=True)
parser.add_argument("--rate", type=float, default=50.0, help="Recording rate [Hz].")
parser.add_argument("--base-velocity", type=float, nargs=3, default=None, help="Override the SE(2) velocity limit.")
parser.add_argument("--base-acceleration", type=float, nargs=3, default=None, help="Override the SE(2) acceleration.")
parser.add_argument("--wheel-speed-limit", type=float, default=None, help="Override [rad/s]; 0 turns it off.")
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()

import json  # noqa: E402
import math  # noqa: E402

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


def main() -> None:
    env_cfg, agent_cfg = resolve_task_config(
        args_cli.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides
    )
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env_cfg.scene.num_envs = 1
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.observations.policy.base_pose_error.params["drift_std"] = 0.0
    env_cfg.events.reset_to_reference.params.update({"random_start": False, "joint_position_noise": 0.0})
    env_cfg.episode_length_s = 1.0e4
    if args_cli.motion:
        env_cfg.commands.motion.motion_file = args_cli.motion
    base = env_cfg.actions.base
    if args_cli.base_velocity:
        base.velocity_limit = tuple(args_cli.base_velocity)
    if args_cli.base_acceleration:
        base.acceleration_limit = tuple(args_cli.base_acceleration)
    if args_cli.wheel_speed_limit is not None:
        base.wheel_speed_limit = args_cli.wheel_speed_limit or None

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
        frames, counter = [], [0]
        joints = base_env.action_manager.get_term("joints")
        original = joints.apply_actions

        def recording_apply():
            if counter[0] % every == 0:
                frames.append(robot.data.joint_pos.torch[0, joint_ids].cpu().numpy().copy())
            counter[0] += 1
            original()

        joints.apply_actions = recording_apply
        obs = env.get_observations()
        steps = int(math.floor(command.motion.duration / base_env.step_dt)) - 1
        ended = None
        for step in range(steps):
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
            if bool(dones[0]) and step < steps - 1:
                ended = round((step + 1) * base_env.step_dt, 2)
                break
        positions = np.stack(frames)
        np.savez(
            args_cli.output,
            fps=np.float32(1.0 / (base_env.physics_dt * every)),
            dof_names=np.array(names),
            dof_positions=positions.astype(np.float32),
            metadata=json.dumps(
                {
                    "source": "scripts/record_dance_rollout.py",
                    "policy": args_cli.policy if args_cli.policy == "zero" else args_cli.checkpoint,
                    "motion": str(command.motion.path),
                    "ended_early_at_s": ended,
                }
            ),
        )
        print(f"wrote {args_cli.output}: {len(positions)} frames, ended early at {ended}")
        env.close()


if __name__ == "__main__":
    main()
