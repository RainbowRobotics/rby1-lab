# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Export a trained dance policy as a bundle for the deployment runtime (``deploy/run_dance.py``).

The bundle holds ``contract.json`` (schema 4), the reference motion, the network as NumPy weights and
ONNX, and a trace of one deterministic episode. Before the bundle is written the script checks that
both exported backends reproduce the rsl_rl actions of the trace and that the runtime's observation
builder reproduces the simulation's observations from the robot state the runtime has (joint
targets, odometry and its finite-difference velocity are replaced by the simulation's base state).
A NaN anywhere fails these checks, and so does a task that decides at another rate than 10 Hz, streams
joints and base at different rates or clips actions: the runtime does neither.

Before the simulation starts, the checkpoint is checked against the configuration its run recorded
(``params/env.yaml``, ``params/agent.yaml``; :func:`rby1_lab.tasks.dance.rollout.require_training_config`).
Without a motion override the bundle gets the motion the checkpoint was trained on; an override
(``env.commands.motion.motion_file=<npz>``) must have the same content. Other control, action or
observation-term settings than training stop the export, naming the keys; ``--allow-config-mismatch
KEY,KEY`` (or ``all``) exports anyway. Differences of the simulation (drives, USD, physics) and of
observation parameters are printed and kept in the contract's ``training`` block, which also holds the checkpoint's
and the configuration files' sha256; the ``assets`` block holds those of the robot's USD layers, its
URDF and their provenance notes. ``checkpoint`` and ``motion.source`` are paths relative to the project.
A checkpoint copied out of its run (no ``params/env.yaml`` next to it) needs a named motion and
``--allow-config-mismatch run_config``: the task's default, the synthetic ``test_groove_stance.npz``, would
otherwise be bundled.

.. code-block:: bash

    uv run --extra isaacsim python scripts/export_dance_policy.py \
        --checkpoint logs/rsl_rl/dance_rby1_m/<run>/model_900.pt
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
parser.add_argument(
    "--allow-config-mismatch",
    "--allow_config_mismatch",
    dest="allow_config_mismatch",
    default="",
    metavar="KEYS",
    help="Export although these settings (comma-separated keys, or 'all') differ from the checkpoint's training run.",
)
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
from rby1_lab.policy_export import (  # noqa: E402
    fold_normalization,
    max_abs_error,
    require_parity,
    require_runtime_rates,
    write_onnx,
)
from rby1_lab.tasks.dance.mdp.capsules import DEFAULT_URDF  # noqa: E402
from rby1_lab.tasks.dance.rollout import (  # noqa: E402
    asset_record,
    prepare_rollout_cfg,
    project_path,
    require_training_config,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "deploy"))

from rby1_reach_runtime.dance_contract import load_dance_contract  # noqa: E402
from rby1_reach_runtime.dance_session import DanceObservationBuilder  # noqa: E402
from rby1_reach_runtime.policy import NumpyPolicy, OnnxPolicy  # noqa: E402

RUNTIME_TERMS = ("phase", "reference_joints", "base_pose_error", "base_velocity", "reference_base_velocity", "actions")

CONTROL_HOLD_TIME = 1.0
"""``control.control_hold_time`` [s], the hold time of the joint commands' SDK command header (``dance_io.py``): a
setting of the robot's command stream that the task does not simulate."""

SE2_HOLD_TIME = 0.3
"""``control.se2.hold_time`` [s], the hold time of the base commands' SDK command header (``dance_io.py``): a setting of
the robot's command stream that the task does not simulate."""


def main() -> None:
    env_cfg, agent_cfg = resolve_task_config(
        args_cli.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides
    )
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    checkpoint = Path(args_cli.checkpoint).resolve()
    # on the configuration as the command line left it; it also selects the run's motion
    training = require_training_config(
        checkpoint, env_cfg, agent_cfg, overrides=overrides, allow=args_cli.allow_config_mismatch
    )
    # from the configuration, so that a task the runtime cannot run fails before the simulator starts
    jcfg, bcfg = env_cfg.actions.joints, env_cfg.actions.base
    clips = {
        "agent clip_actions": agent_cfg.clip_actions,
        "actions.joints.clip": jcfg.clip,
        "actions.base.clip": bcfg.clip,
    }
    if clipped := [name for name, clip in clips.items() if clip is not None]:
        raise RuntimeError(f"The runtime does not clip actions; the task clips with {', '.join(clipped)}.")
    require_runtime_rates(env_cfg.sim.dt * env_cfg.decimation, jcfg.stream_rate, bcfg.stream_rate)
    env_cfg.scene.num_envs = 1
    prepare_rollout_cfg(env_cfg, agent_cfg, whole_motion=False)
    env_cfg.observations.policy.base_pose_error.params["drift_std"] = 0.0
    output = Path(
        args_cli.output or PROJECT_DIR / "deploy" / "bundles" / f"dance_{checkpoint.parent.name}_{checkpoint.stem}"
    )
    if output.exists() and not args_cli.overwrite:
        raise FileExistsError(f"{output} exists; pass --overwrite.")

    with launch_simulation(env_cfg, args_cli):
        # USD once Kit runs, which brings its own pxr; before the trace, so that a failure costs no rollout
        assets = asset_record(env_cfg, DEFAULT_URDF)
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
        command = base_env.command_manager.get_term("motion")
        joints = base_env.action_manager.get_term("joints")
        base = base_env.action_manager.get_term("base")
        jcfg, bcfg = joints.cfg, base.cfg
        robot = command.robot
        # the decision period the environment really has
        require_runtime_rates(base_env.step_dt, jcfg.stream_rate, bcfg.stream_rate)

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
        joint_names = joints.joint_names
        default = robot.data.default_joint_pos.torch[0, joints.joint_ids].cpu().numpy()
        velocity = joints.velocity_limit.cpu().numpy()
        import isaaclab.utils.string as string_utils

        from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import URDF_VELOCITY_LIMIT

        urdf_velocity = np.asarray(string_utils.resolve_matching_names_values(URDF_VELOCITY_LIMIT, joint_names)[2])
        acceleration = joints.acceleration_limit.cpu().numpy()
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
            "checkpoint": project_path(checkpoint),
            "robot": {"model": "m"},
            "motion": {"file": "motion.npz", "source": project_path(command.motion.path)},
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
                "control_hold_time": CONTROL_HOLD_TIME,
                "max_target_lead": jcfg.max_target_lead,
                "target_interpolation": "smooth" if getattr(jcfg, "smooth_targets", False) else "hold",
                "se2": {
                    "velocity_limit": list(bcfg.velocity_limit),
                    "acceleration_limit": list(bcfg.acceleration_limit),
                    "minimum_time": bcfg.minimum_time,
                    "hold_time": SE2_HOLD_TIME,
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
            "training": training,
            "assets": assets,
        }
        (staging / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")

        # -- parity: exported network and runtime observations
        loaded = load_dance_contract(staging)
        parity = {}
        for name, backend in (
            ("numpy", NumpyPolicy(staging / "policy.npz")),
            ("onnxruntime", OnnxPolicy(staging / "policy.onnx")),
        ):
            # both backends return one reused buffer: copy each row before the next call
            exported = np.stack([backend(o).copy() for o in trace["observation"]])
            parity[f"{name}_action_max_error"] = max_abs_error(exported, trace["action"])
        builder = DanceObservationBuilder(loaded, loaded.load_motion())
        built = np.stack(
            [
                builder.build(
                    float(trace["time"][k]),
                    trace["base_pose"][k].astype(np.float64),
                    trace["base_velocity_b"][k],
                    trace["action"][k - 1] if k > 0 else np.zeros(env.num_actions),
                ).copy()
                for k in range(len(trace["observation"]))
            ]
        )
        parity["observation_max_error"] = max_abs_error(built, trace["observation"])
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
        require_parity(parity)
        contract["parity"] = parity
        (staging / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
        shutil.rmtree(output, ignore_errors=True)
        staging.rename(output)
        print(f"wrote {output}")
        env.close()


if __name__ == "__main__":
    main()
