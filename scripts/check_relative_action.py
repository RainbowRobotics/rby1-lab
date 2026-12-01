# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure how the gear task's relative joint action behaves on the simulated impedance controller.

The action adds ``0.025 * action`` to the joint positions measured at each policy step, as Isaac ROS's action
decoder does, and the target then goes through the controller's generator and impedance law. A policy that
reacts to the measured joints closes a second loop around that controller, which on this robot has made
earlier policies drift or hunt. With the task's per-episode gravity error and bias torque and a gear in hand,
the script measures:

1. **drift**: joint and wrist motion with zero actions;
2. **step**: the response of each joint to a single +1 action;
3. **loop**: a proportional joint-space policy ``a = clip(k * (q* - q) / 0.025)`` towards the posture that
   lifts the wrist 3 cm (clear of everything), for several gains ``k``: time to settle within 2 mrad of it
   and the residual oscillation.

.. code-block:: bash

    uv run --extra isaacsim python scripts/check_relative_action.py --num_envs 64
"""

"""Parse the command-line arguments first."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Measure the relative joint action of the gear assembly task.")
parser.add_argument("--task", type=str, default="Rby1Lab-GearAssembly-RBY1-A", help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=64, help="Number of environments to simulate.")
parser.add_argument("--gains", type=float, nargs="+", default=[0.3, 0.6, 1.0], help="Gains k of the loop test.")
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()

"""Rest everything follows."""

import gymnasium as gym
import torch

from isaaclab_tasks.utils import resolve_task_config

import rby1_lab.tasks  # noqa: F401


def main() -> None:
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point", play_mode=False, overrides=overrides)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = 60.0
    # the check measures the arm; dropped gears do not end the episode
    env_cfg.terminations.gear_dropped = None
    env_cfg.terminations.gear_orientation_exceeded = None
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        env.reset()
        robot = env.scene["robot"]
        arm = robot.find_joints([f"right_arm_{i}" for i in range(7)], preserve_order=True)[0]
        wrist = robot.find_bodies("link_right_arm_6")[0][0]
        term = env.action_manager.get_term("arm_action")
        dt = env.step_dt
        actions = torch.zeros(env.num_envs, 7, device=env.device)

        def step(a):
            with torch.inference_mode():
                env.step(a)

        def q():
            return robot.data.joint_pos.torch[:, arm].clone()

        # 1. drift with zero actions
        for _ in range(int(0.5 / dt)):
            step(actions)
        q0, p0 = q(), robot.data.body_pos_w.torch[:, wrist].clone()
        duration = 3.0
        for _ in range(int(duration / dt)):
            step(actions)
        joint_rate = (q() - q0).abs() / duration
        wrist_rate = (robot.data.body_pos_w.torch[:, wrist] - p0).norm(dim=-1) / duration
        print(
            f"\n[drift] zero actions for {duration:.0f} s, {env.num_envs} envs (gravity error 0-15 %, bias torque on)"
        )
        print(
            f"  wrist drift [mm/s]: mean {wrist_rate.mean() * 1000:.2f},"
            f" 95th pct {wrist_rate.quantile(0.95) * 1000:.2f}, max {wrist_rate.max() * 1000:.2f}"
        )
        per_joint = (joint_rate.quantile(0.95, dim=0) * 1000).cpu().numpy().round(2)
        print(f"  joint drift, 95th pct per joint [mrad/s]: {per_joint}")
        print(f"  gravity error drawn per env: {term._gravity_error.squeeze(-1)[:4].cpu().numpy().round(3)} ...")

        # 2. response to a single +1 action on every joint
        q0 = q()
        trace = []
        for k in range(15):
            step(torch.ones_like(actions) if k == 0 else actions)
            trace.append((q() - q0).mean(dim=0))
        trace = torch.stack(trace) / 0.025
        print("[step] one +1 action (0.025 rad) then zeros: mean fraction reached per joint after 1..6 policy steps")
        for k in range(6):
            print(f"  step {k + 1}: {trace[k].cpu().numpy().round(2)}")
        print(f"  after 15 steps: {trace[-1].cpu().numpy().round(2)}")

        # 3. proportional loop towards the posture that lifts the wrist by 3 cm
        print(f"[anchor] {term.cfg.relative_anchor}")
        for gain in args_cli.gains:
            jacobian = robot.data.body_link_jacobian_w.torch[:, wrist - 1][:, :, arm]
            lift = torch.zeros(env.num_envs, 6, 1, device=env.device)
            lift[:, 2] = 0.03
            jjt = jacobian @ jacobian.transpose(1, 2) + 1.0e-4 * torch.eye(6, device=env.device)
            target = q() + (jacobian.transpose(1, 2) @ torch.linalg.solve(jjt, lift)).squeeze(-1)
            errors = []
            for _ in range(int(3.0 / dt)):
                error = target - q()
                errors.append(error.abs().amax(dim=-1))
                step(torch.clamp(gain * error / 0.025, -1.0, 1.0))
            errors = torch.stack(errors)  # (steps, envs)
            settled = errors < 0.002
            # first step after which the error stays below 2 mrad
            remain = torch.flip(torch.cumprod(torch.flip(settled.float(), [0]), 0), [0]).bool()
            first = torch.where(
                remain.any(0), remain.float().argmax(0), torch.full_like(remain[0], len(errors), dtype=torch.long)
            )
            settle_time = first.float() * dt
            last = errors[-int(1.0 / dt) :]
            print(
                f"[loop k={gain}] settle within 2 mrad: mean {settle_time.mean():.2f} s, max {settle_time.max():.2f} s,"
                f" unsettled envs {(first >= len(errors)).sum().item()};"
                f" last second max error {last.max() * 1000:.2f} mrad,"
                f" spread {(last.amax(0) - last.amin(0)).mean() * 1000:.2f} mrad"
            )
        env.close()


if __name__ == "__main__":
    main()
