# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cross-check of the balance penalty's zero-moment point against the link accelerations.

Runs the zero-policy rollout of the dance task and writes to an ``npz``, per physics step, the wrench on
``base``, the link center-of-mass states and the base pose, and per policy step the zero-moment point the
penalty uses (``window_zmp``, from the moving averages of the support reaction sensor). The last lines printed
compare it with the zero-moment point of the link accelerations over the same physics steps, and give the
smallest margin of the windows to the support edge.
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Rby1Lab-Dance-RBY1-M")
parser.add_argument("--output", type=str, required=True)
parser.add_argument("--motion", type=str, default=None)
parser.add_argument(
    "--gravity", action="store_true", help="Simulate gravity instead of adding the weight analytically."
)
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()

import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import rby1_lab.tasks  # noqa: F401, E402
from rby1_lab.tasks.dance.mdp.support_reaction import GRAVITY, support_edge_distances, support_zmp_windows  # noqa: E402


def main() -> None:
    env_cfg, agent_cfg = resolve_task_config(
        args_cli.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides
    )
    env_cfg.scene.num_envs = 1
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.observations.policy.base_pose_error.params["drift_std"] = 0.0
    env_cfg.events.reset_to_reference.params.update({"random_start": False, "joint_position_noise": 0.0})
    env_cfg.episode_length_s = 1.0e4
    if args_cli.motion:
        env_cfg.commands.motion.motion_file = args_cli.motion
    if args_cli.gravity:
        env_cfg.scene.robot.spawn.rigid_props = [
            PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0)
        ]

    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        base_env = env.unwrapped
        command = base_env.command_manager.get_term("motion")
        robot = command.robot
        sensor = base_env.scene.sensors["support_reaction"]
        print("sensor bodies:", sensor.body_names)
        print("robot bodies:", robot.body_names)
        wrench_id = sensor.body_names.index("base")
        base_id = robot.body_names.index("base")
        log = {
            k: [] for k in ("force", "torque", "com_pos", "com_acc", "base_pos", "base_quat", "joint_pos", "base_vel")
        }
        joints = base_env.action_manager.get_term("joints")
        original = joints.apply_actions

        def recording_apply():
            log["force"].append(sensor.data.force.torch[0, wrench_id].cpu().numpy().copy())
            log["torque"].append(sensor.data.torque.torch[0, wrench_id].cpu().numpy().copy())
            log["com_pos"].append(robot.data.body_com_pos_w.torch[0].cpu().numpy().copy())
            log["com_acc"].append(robot.data.body_com_acc_w.torch[0].cpu().numpy().copy())
            log["base_pos"].append(robot.data.body_pos_w.torch[0, base_id].cpu().numpy().copy())
            log["base_quat"].append(robot.data.body_quat_w.torch[0, base_id].cpu().numpy().copy())
            log["joint_pos"].append(robot.data.joint_pos.torch[0].cpu().numpy().copy())
            log["base_vel"].append(robot.data.joint_vel.torch[0, list(command.base_ids)].cpu().numpy().copy())
            original()

        joints.apply_actions = recording_apply
        window_zmp = []
        obs = env.get_observations()
        steps = int(math.floor(command.motion.duration / base_env.step_dt)) - 1
        for _ in range(steps):
            with torch.inference_mode():
                obs, _, _, _ = env.step(torch.zeros(1, env.num_actions, device=base_env.device))
            window_zmp.append(support_zmp_windows(base_env)[0].cpu().numpy().copy())
        np.savez(
            args_cli.output,
            dt=base_env.physics_dt,
            body_names=np.array(robot.body_names),
            joint_names=np.array(robot.joint_names),
            body_mass=robot.data.body_mass.torch[0].cpu().numpy(),
            window_zmp=np.stack(window_zmp),
            **{k: np.stack(v) for k, v in log.items()},
        )
        print("wrote", args_cli.output, len(log["force"]))
        if not args_cli.gravity:
            mass = robot.data.body_mass.torch[0].cpu().numpy()
            _compare(log, mass, base_id, np.stack(window_zmp), sensor.cfg.window_steps)
        tipping = base_env.cfg.rewards.tipping_margin.params
        margin = support_edge_distances(torch.tensor(np.stack(window_zmp)), tipping["support_polygon"])
        margin = margin.amin(dim=-1).numpy()
        worst = np.unravel_index(margin.argmin(), margin.shape)
        print(
            f"smallest window margin {100 * margin.min():.2f} cm at {(worst[0] + 1) * base_env.step_dt:.1f} s,"
            f" {(margin < 0).mean(axis=1).sum() * base_env.step_dt:.3f} s outside the support,"
            f" {(margin < tipping['margin']).mean(axis=1).sum() * base_env.step_dt:.3f} s within the penalty margin"
        )
        env.close()


def _compare(log: dict, mass: np.ndarray, base_id: int, window_zmp: np.ndarray, window: int) -> None:
    """Print how far the penalty's zero-moment points are from those of the link accelerations.

    The samples of one physics step are taken before that step, so the link accelerations of sample ``k + 1``
    belong to the wrench the sensor read at the end of step ``k``. The reference averages the moment and the
    normal force over the window before dividing, like the sensor does.
    """
    from scipy.spatial.transform import Rotation

    m = mass[base_id:, None]
    pos = np.stack(log["com_pos"])[:, base_id:] - np.stack(log["base_pos"])[:, None]
    acc = np.stack(log["com_acc"])[:, base_id:, :3]
    force = m * (acc + np.array([0.0, 0.0, GRAVITY]))
    moment = Rotation.from_quat(np.stack(log["base_quat"])).inv().apply(np.cross(pos, force).sum(axis=1))
    load = np.column_stack((moment, force[..., 2].sum(axis=1)))[1:]
    total = np.cumsum(np.concatenate((np.zeros((1, 4)), load)), axis=0)
    mean = (total[window:] - total[:-window]) / window
    reference = np.stack((-mean[:, 1] / mean[:, 3], mean[:, 0] / mean[:, 3]), axis=-1)
    # the windows of policy step i end with the physics steps i * per_step .. (i + 1) * per_step - 1; those of
    # the first step reach back before the start, and the last step has no acceleration sample for its end
    steps, per_step = window_zmp.shape[0] - 1, window_zmp.shape[1]
    reference = reference[per_step - window + 1 : steps * per_step - window + 1]
    difference = window_zmp[1:steps].reshape(-1, 2) - reference
    print(
        f"window zmp vs link accelerations over {steps - 1} steps:"
        f" rms {100 * np.sqrt((difference**2).mean(axis=0))} cm, max {100 * np.abs(difference).max(axis=0)} cm"
    )


if __name__ == "__main__":
    main()
