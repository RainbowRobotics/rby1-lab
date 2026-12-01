# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Export a trained dance policy as a bundle for the deployment runtime (``deploy/run_dance.py``).

The bundle holds ``contract.json`` (schema 4), the reference motion, the network as NumPy weights and
ONNX, and a trace of one deterministic episode. Before the bundle is written the script checks that
the exported network reproduces the rsl_rl actions of the trace and that the runtime's observation
builder reproduces the simulation's observations from the robot state the runtime has (joint
targets, odometry and its finite-difference velocity are replaced by the simulation's base state).

Name the motion the checkpoint was trained on with ``env.commands.motion.motion_file=<absolute path of the npz>``:
without it the bundle gets the task's default, the synthetic ``test_groove_stance.npz``, and the parity checks
still pass. The contract's ``motion.source`` names the file that was used.

.. code-block:: bash

    uv run --extra isaacsim python scripts/export_dance_policy.py \
        --checkpoint logs/rsl_rl/dance_rby1_m/<run>/model_799.pt \
        env.commands.motion.motion_file=<absolute path of the npz>
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Export a trained dance policy as a runtime bundle.")
parser.add_argument("--task", type=str, default="Rby1Lab-Dance-RBY1-M")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument(
    "--output", type=str, default=None, help="Bundle directory. Defaults to deploy/bundles/dance_<run>_<model>."
)
parser.add_argument("--trace_steps", type=int, default=100, help="Decisions recorded in the trace.")
parser.add_argument("--overwrite", action="store_true")
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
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
from rby1_lab.policy_export import fold_normalization, write_onnx  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "deploy"))

from rby1_reach_runtime.dance_contract import load_dance_contract  # noqa: E402
from rby1_reach_runtime.dance_session import DanceObservationBuilder  # noqa: E402
from rby1_reach_runtime.policy import NumpyPolicy, OnnxPolicy  # noqa: E402

RUNTIME_TERMS = ("phase", "reference_joints", "base_pose_error", "base_velocity", "reference_base_velocity", "actions")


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
    checkpoint = Path(args_cli.checkpoint).resolve()
    output = Path(
        args_cli.output or PROJECT_DIR / "deploy" / "bundles" / f"dance_{checkpoint.parent.name}_{checkpoint.stem}"
    )
    if output.exists() and not args_cli.overwrite:
        raise FileExistsError(f"{output} exists; pass --overwrite.")

    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        base_env = env.unwrapped
        terms = tuple(base_env.observation_manager.active_terms["policy"])
        if terms not in (RUNTIME_TERMS, RUNTIME_TERMS[:-1]):
            raise RuntimeError(f"The runtime builds {RUNTIME_TERMS}, the task observes {terms}.")
        sizes = [math.prod(shape) for shape in base_env.observation_manager.group_obs_term_dim["policy"]]
        if tuple(base_env.action_manager.active_terms) != ("joints", "base"):
            raise RuntimeError("The runtime expects the action terms ('joints', 'base').")
        if agent_cfg.clip_actions is not None:
            raise RuntimeError("The runtime does not clip actions.")
        command = base_env.command_manager.get_term("motion")
        joints = base_env.action_manager.get_term("joints")
        base = base_env.action_manager.get_term("base")
        robot = command.robot
        if base_env.step_dt * 10.0 - 1.0 > 1e-6:
            raise RuntimeError("The runtime decides at 10 Hz.")

        # -- trace of one deterministic episode with the rsl_rl policy
        trace = {
            key: []
            for key in ("observation", "action", "time", "base_pose", "base_velocity_b", "joint_target", "se2_command")
        }
        obs = env.get_observations()
        for _ in range(args_cli.trace_steps):
            with torch.inference_mode():
                trace["observation"].append(obs["policy"][0].cpu().numpy().copy())
                trace["time"].append(float(command.time[0]))
                trace["base_pose"].append(command.base_pose[0].cpu().numpy().copy())
                trace["base_velocity_b"].append(command.base_vel_b[0].cpu().numpy().copy())
                action = policy(obs)
                trace["action"].append(action[0].cpu().numpy().copy())
                obs, _, dones, _ = env.step(action)
                trace["joint_target"].append(joints.processed_actions[0].cpu().numpy().copy())
                trace["se2_command"].append(base.processed_actions[0].cpu().numpy().copy())
                if bool(dones[0]):
                    break
        trace = {key: np.asarray(value, dtype=np.float32) for key, value in trace.items()}

        state_dict = {key: value.detach() for key, value in policy.state_dict().items()}
        normalizer = getattr(policy, "obs_normalizer", None)
        eps = float(getattr(normalizer, "eps", 0.0))
        weights, biases = fold_normalization(state_dict, eps, env.num_actions)
        joint_names = list(joints._joint_names)
        default = robot.data.default_joint_pos.torch[0, joints._joint_ids].cpu().numpy()
        velocity = joints._velocity_limit.expand(len(joint_names)).cpu().numpy()
        import isaaclab.utils.string as string_utils

        from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import URDF_VELOCITY_LIMIT

        urdf_velocity = np.asarray(string_utils.resolve_matching_names_values(URDF_VELOCITY_LIMIT, joint_names)[2])
        acceleration = joints._acceleration_limit.expand(len(joint_names)).cpu().numpy()
        jcfg, bcfg = joints.cfg, base.cfg
        if not isinstance(jcfg.scale, float):
            raise RuntimeError("The runtime expects one joint action scale.")

        staging = output.with_name(output.name + ".staging")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        arrays = {f"weight_{i}": w for i, w in enumerate(weights)} | {f"bias_{i}": b for i, b in enumerate(biases)}
        np.savez(staging / "policy.npz", activation=np.array("elu"), **arrays)
        write_onnx(staging / "policy.onnx", weights, biases)
        shutil.copyfile(command.motion.path, staging / "motion.npz")
        np.savez(staging / "trace.npz", **trace)
        files = ("policy.npz", "policy.onnx", "motion.npz", "trace.npz")
        contract = {
            "schema_version": 4,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "task": args_cli.task,
            "checkpoint": str(checkpoint),
            "robot": {"model": "m"},
            "motion": {"file": "motion.npz", "source": str(command.motion.path)},
            "control": {
                "rate": float(jcfg.stream_rate),
                "decision_rate": 1.0 / base_env.step_dt,
                "joint_names": joint_names,
                "default_joint_position": default.round(6).tolist(),
                "velocity_limit": velocity.round(6).tolist(),
                "urdf_velocity_limit": urdf_velocity.round(6).tolist(),
                "acceleration_limit": acceleration.round(6).tolist(),
                "minimum_time": jcfg.minimum_time,
                "cutoff_frequency": jcfg.cutoff_frequency,
                "control_hold_time": 1.0,
                "max_target_lead": jcfg.max_target_lead,
                "target_interpolation": "smooth" if getattr(jcfg, "smooth_targets", False) else "hold",
                "se2": {
                    "velocity_limit": list(bcfg.velocity_limit),
                    "acceleration_limit": list(bcfg.acceleration_limit),
                    "minimum_time": bcfg.minimum_time,
                    "hold_time": 0.3,
                    "reference_interpolation": "smooth" if getattr(bcfg, "smooth_reference", False) else "hold",
                    "wheel_speed_limit": bcfg.wheel_speed_limit,
                    "wheel_radius": bcfg.wheel_radius,
                    "mecanum_lever": bcfg.mecanum_lever,
                },
            },
            "policy": {
                "default_backend": "numpy",
                "files": {"numpy": "policy.npz", "onnxruntime": "policy.onnx"},
                "observation": {
                    "terms": [{"name": n, "size": s} for n, s in zip(terms, sizes, strict=False)],
                    "reference_offsets": list(command.cfg.reference_offsets),
                },
                "action": {"joint_scale": jcfg.scale, "base_scale": list(bcfg.scale)},
            },
            "sha256": {name: hashlib.sha256((staging / name).read_bytes()).hexdigest() for name in files},
        }
        (staging / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")

        # -- parity: exported network and runtime observations
        loaded = load_dance_contract(staging)
        parity = {}
        for name, backend in (
            ("numpy", NumpyPolicy(staging / "policy.npz")),
            ("onnxruntime", OnnxPolicy(staging / "policy.onnx")),
        ):
            error = max(
                float(np.abs(backend(o) - a).max()) for o, a in zip(trace["observation"], trace["action"], strict=False)
            )
            parity[f"{name}_action_max_error"] = error
        builder = DanceObservationBuilder(loaded, loaded.load_motion())
        obs_error = 0.0
        for k in range(len(trace["observation"])):
            last = trace["action"][k - 1] if k > 0 else np.zeros(env.num_actions)
            built = builder.build(
                float(trace["time"][k]), trace["base_pose"][k].astype(np.float64), trace["base_velocity_b"][k], last
            )
            obs_error = max(obs_error, float(np.abs(built - trace["observation"][k]).max()))
        parity["observation_max_error"] = obs_error
        # the runtime must stream targets and base commands the way the environment did
        interpolation = {
            "target_interpolation": "smooth" if getattr(jcfg, "smooth_targets", False) else "hold",
            "se2_reference_interpolation": "smooth" if getattr(bcfg, "smooth_reference", False) else "hold",
        }
        for name, expected in interpolation.items():
            if getattr(loaded, name) != expected:
                raise RuntimeError(
                    f"Parity check failed: runtime {name} is {getattr(loaded, name)!r}, not {expected!r}"
                )
        parity.update(interpolation)
        print(json.dumps(parity, indent=1))
        if parity["numpy_action_max_error"] > 1e-4 or parity["observation_max_error"] > 1e-3:
            raise RuntimeError(f"Parity check failed: {parity}")
        contract["parity"] = parity
        (staging / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
        shutil.rmtree(output, ignore_errors=True)
        staging.rename(output)
        print(f"wrote {output}")
        env.close()


if __name__ == "__main__":
    main()
