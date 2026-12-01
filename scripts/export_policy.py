# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Export a trained reach policy as a bundle for the robot-side runtime in ``deploy/``.

The bundle is a directory with everything the runtime needs and nothing from Isaac Lab:

* ``contract.json``: joint names and order, action mode and scale, command and policy frame, the commanded
  body and the offset of its commanded point (the gripper tool centre point), the
  values the robot controller must be commanded with, and the checksums of the other files.
* ``policy.npz``: network weights for the NumPy backend, with the observation normalization
  folded into the first layer.
* ``policy.onnx``: the same network for ONNX Runtime (batch of one, float32, static shapes).
* ``workspace.npz``: the reachable pose bank the commands were drawn from during training, expressed
  in the policy frame.
* ``trace.npz``: states, observations and actions recorded in simulation with the original
  rsl_rl policy. The runtime's tests replay it to check observation layout and inference.

Both exported networks are compared against rsl_rl inference on the recorded trace. If either
differs by more than the tolerance the bundle is not written.

.. code-block:: bash

    uv run --extra isaacsim python scripts/export_policy.py --task Rby1Lab-Deploy-Reach-RBY1-M
    uv run --extra isaacsim python scripts/export_policy.py --task Rby1Lab-Deploy-Reach-RBY1-M \
        --checkpoint logs/rsl_rl/deploy_reach_rby1_m/<run>/model_1499.pt --output deploy/bundles/my_policy
"""

"""Parse the command-line arguments first."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Export a trained reach policy as a bundle for the robot runtime.")
parser.add_argument("--task", type=str, default="Rby1Lab-Deploy-Reach-RBY1-M", help="Name of the task.")
parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint. Defaults to the latest run.")
parser.add_argument("--output", type=str, default=None, help="Bundle directory. Defaults to deploy/bundles/<run>.")
parser.add_argument("--trace_steps", type=int, default=400, help="Number of policy steps recorded in simulation.")
parser.add_argument("--stream_rate", type=float, default=100.0, help="Rate the runtime streams commands at [Hz].")
parser.add_argument("--tolerance", type=float, default=1.0e-5, help="Largest allowed action difference to rsl_rl.")
parser.add_argument("--overwrite", action="store_true", help="Replace the bundle directory if it exists.")
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()

"""Rest everything follows."""

import datetime
import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from isaaclab.utils.math import subtract_frame_transforms

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

from isaaclab_tasks.utils import get_checkpoint_path, resolve_task_config

import rby1_lab.tasks  # noqa: F401
from rby1_lab.tasks.reach.mdp.actions import ReferenceJointPositionAction
from rby1_lab.tasks.reach.mdp.commands import PoseBankCommand
from rby1_lab.tasks.reach.mdp.observations import body_pose_in_root_frame, pose_command_in_body_frame

PROJECT_DIR = Path(__file__).resolve().parents[1]
"""Root of the rby1_lab project."""

# the runtime's own inference code is what gets verified, so it is imported rather than copied
sys.path.insert(0, str(PROJECT_DIR / "deploy"))
from rby1_reach_runtime.contract import load_contract  # noqa: E402
from rby1_reach_runtime.geometry import pose_in_frame  # noqa: E402
from rby1_reach_runtime.observation import ObservationBuilder  # noqa: E402
from rby1_reach_runtime.policy import NumpyPolicy, OnnxPolicy  # noqa: E402

CONTRACT_SCHEMA_VERSION = 5
"""Version of the ``contract.json`` layout. The runtime refuses bundles of another version."""

CONTROL_HOLD_TIME = 1.0
"""Time the robot keeps executing the last streamed command before it holds position [s]."""

CONTROLLER_PERIOD = 0.002
"""Control period of the robot controller [s]. The runtime's model of the controller runs at it."""

OBSERVATION_TERMS = {
    "joint_pos": "position of the commanded joints minus their default position [rad]",
    "joint_vel": "velocity of the commanded joints [rad/s]",
    "pose_command": "target pose of the body in the policy frame (x, y, z, qx, qy, qz, qw)",
    "actions": "previous output of the policy",
    "pose_error": "target position minus body position [m] and rotation from body to target orientation"
    " as an axis-angle vector [rad], in the command frame",
    "target_lead": "joint position target sent last minus position of the commanded joints [rad]",
}
"""Observation terms the runtime knows how to build, and what they mean."""

SDK_JOINT_NAMES = {
    "m": [
        *("wheel_fr", "wheel_fl", "wheel_rr", "wheel_rl"),
        *(f"torso_{i}" for i in range(6)),
        *(f"right_arm_{i}" for i in range(7)),
        *(f"left_arm_{i}" for i in range(7)),
        *("head_0", "head_1"),
    ],
}
"""Joint order of the rby1-sdk robot state per robot model. The runtime checks it against the robot."""

ONNX_OPSET = 13
ONNX_IR_VERSION = 8
"""Old enough for the ONNX Runtime releases packaged for Jetson."""


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fold_normalization(
    state_dict: dict[str, torch.Tensor], eps: float, action_dim: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return float32 layer weights and biases of the deterministic policy.

    rsl_rl normalizes with ``(x - mean) / (std + eps)`` before the first linear layer, which is the
    same as scaling that layer's columns and shifting its bias, so the normalization is folded in.
    A policy with state-dependent noise outputs the action mean followed by the noise scale; only
    the rows of the mean are kept.
    """
    layer_ids = sorted(int(key.split(".")[1]) for key in state_dict if key.startswith("mlp.") and "weight" in key)
    weights = [state_dict[f"mlp.{i}.weight"].double().cpu().numpy() for i in layer_ids]
    biases = [state_dict[f"mlp.{i}.bias"].double().cpu().numpy() for i in layer_ids]
    if "obs_normalizer._mean" in state_dict:
        mean = state_dict["obs_normalizer._mean"].double().cpu().numpy().reshape(-1)
        scale = 1.0 / (state_dict["obs_normalizer._std"].double().cpu().numpy().reshape(-1) + eps)
        biases[0] = biases[0] - weights[0] @ (mean * scale)
        weights[0] = weights[0] * scale
    if weights[-1].shape[0] == 2 * action_dim:
        weights[-1], biases[-1] = weights[-1][:action_dim], biases[-1][:action_dim]
    if weights[-1].shape[0] != action_dim:
        raise RuntimeError(f"The policy network has {weights[-1].shape[0]} outputs for {action_dim} actions.")
    return [w.astype(np.float32) for w in weights], [b.astype(np.float32) for b in biases]


def write_onnx(path: Path, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
    """Write the network as an ONNX graph of Gemm and Elu nodes with a fixed batch of one."""
    nodes, initializers = [], []
    tensor = "observation"
    for i, (weight, bias) in enumerate(zip(weights, biases, strict=True)):
        initializers += [numpy_helper.from_array(weight, f"weight_{i}"), numpy_helper.from_array(bias, f"bias_{i}")]
        is_last = i == len(weights) - 1
        linear = "action" if is_last else f"linear_{i}"
        nodes.append(helper.make_node("Gemm", [tensor, f"weight_{i}", f"bias_{i}"], [linear], transB=1))
        tensor = linear
        if not is_last:
            nodes.append(helper.make_node("Elu", [linear], [f"elu_{i}"], alpha=1.0))
            tensor = f"elu_{i}"
    graph = helper.make_graph(
        nodes,
        "reach_policy",
        [helper.make_tensor_value_info("observation", TensorProto.FLOAT, [1, weights[0].shape[1]])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, weights[-1].shape[0]])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", ONNX_OPSET)], producer_name="rby1_lab")
    model.ir_version = ONNX_IR_VERSION
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def main() -> None:
    """Record a trace with the rsl_rl policy, export the network and write the bundle."""
    env_cfg, agent_cfg = resolve_task_config(
        args_cli.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides
    )
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env_cfg.scene.num_envs = 4
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    checkpoint = args_cli.checkpoint
    if checkpoint is None:
        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        checkpoint = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    checkpoint = Path(checkpoint).resolve()
    run_dir = checkpoint.parent
    output_dir = Path(args_cli.output or PROJECT_DIR / "deploy" / "bundles" / f"{run_dir.name}_{checkpoint.stem}")
    if output_dir.exists() and not args_cli.overwrite:
        raise FileExistsError(f"Bundle directory exists: {output_dir}. Pass --overwrite to replace it.")

    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        base_env = env.unwrapped

        # -- the terms the runtime reproduces
        observation_terms = tuple(base_env.observation_manager.active_terms["policy"])
        if any(term not in OBSERVATION_TERMS for term in observation_terms):
            raise RuntimeError(f"The runtime builds {tuple(OBSERVATION_TERMS)}, the task observes {observation_terms}.")
        observation_sizes = [math.prod(shape) for shape in base_env.observation_manager.group_obs_term_dim["policy"]]
        if len(base_env.action_manager.active_terms) != 1 or len(base_env.command_manager.active_terms) != 1:
            raise RuntimeError("The runtime supports one action term and one command term.")
        action_term = base_env.action_manager.get_term(base_env.action_manager.active_terms[0])
        command_term = base_env.command_manager.get_term(base_env.command_manager.active_terms[0])
        if not isinstance(action_term, ReferenceJointPositionAction) or not isinstance(command_term, PoseBankCommand):
            raise RuntimeError("Only controller-aligned tasks (reference action, pose bank command) can be exported.")
        if action_term.cfg.max_target_lead is None or not action_term.cfg.use_default_offset:
            raise RuntimeError("The runtime implements offsets from the default posture with a lead limit.")
        # A policy that sees only the command gives the same output at any rate. Any other policy
        # has to run at the rate it was trained at.
        training_rate = 1.0 / base_env.step_dt
        if observation_terms != ("pose_command",) and abs(args_cli.stream_rate - training_rate) > 1.0e-6:
            raise RuntimeError(
                f"The policy observes {observation_terms} and was trained at {training_rate:g} Hz;"
                f" it cannot be streamed at {args_cli.stream_rate:g} Hz."
            )
        if agent_cfg.clip_actions is not None:
            raise RuntimeError("The runtime does not clip actions, but the agent configuration does.")
        # the frame the policy observes its pose command in
        command_observation = getattr(base_env.cfg.observations.policy, "pose_command", None)
        if command_observation is None or command_observation.func is not pose_command_in_body_frame:
            raise RuntimeError("The runtime gives the policy its pose command in the frame of a body of the robot.")
        policy_frame_id = action_term._asset.find_bodies(command_observation.params["asset_cfg"].body_names)[0][0]

        robot = action_term._asset
        model_key = "m"
        sdk_joint_names = SDK_JOINT_NAMES[model_key]
        sdk_joint_ids = [robot.joint_names.index(name) for name in sdk_joint_names]
        arm_joint_names = list(action_term._joint_names)

        # -- record a trace of one environment with the original policy
        trace_keys = (
            "observation",
            "action",
            "joint_position",
            "joint_velocity",
            "command",
            "ee_pose",
            "joint_target",
            "joint_reference",
            "joint_reference_velocity",
        )
        trace = {key: [] for key in (*trace_keys, "policy_frame_pose", "first_step")}
        obs = env.get_observations()
        first_step = True
        for _ in range(args_cli.trace_steps):
            with torch.inference_mode():
                action = policy(obs)
                data = robot.data
                # the commanded point (the body origin moved by the command's body offset)
                point_pos_w, point_quat_w = command_term.point_pose_w
                ee_pos, ee_quat = subtract_frame_transforms(
                    data.root_pos_w.torch, data.root_quat_w.torch, point_pos_w, point_quat_w
                )
                trace["first_step"].append(first_step)
                trace["observation"].append(obs["policy"][0].cpu().numpy().copy())
                trace["action"].append(action[0].cpu().numpy().copy())
                trace["joint_position"].append(data.joint_pos.torch[0, sdk_joint_ids].cpu().numpy().copy())
                trace["joint_velocity"].append(data.joint_vel.torch[0, sdk_joint_ids].cpu().numpy().copy())
                trace["command"].append(command_term.command[0].cpu().numpy().copy())
                trace["ee_pose"].append(torch.cat([ee_pos[0], ee_quat[0]]).cpu().numpy().copy())
                frame_pos, frame_quat = body_pose_in_root_frame(robot, policy_frame_id)
                trace["policy_frame_pose"].append(torch.cat([frame_pos[0], frame_quat[0]]).cpu().numpy().copy())
                obs, _, dones, _ = env.step(action)
                # the joint target the action stands for; a reset in this step has already replaced it
                joint_target = torch.clamp(
                    action[0] * action_term._scale + action_term._offset[0],
                    action_term._limits[0, :, 0],
                    action_term._limits[0, :, 1],
                )
                if not bool(dones[0]) and not torch.allclose(joint_target, action_term.processed_actions[0], atol=1e-5):
                    raise RuntimeError("The action term does not compute joint targets the way the runtime does.")
                trace["joint_target"].append(joint_target.cpu().numpy().copy())
                # the controller reference at the end of the step (filtered in position mode)
                trace["joint_reference"].append(action_term.reference[0].cpu().numpy().copy())
                trace["joint_reference_velocity"].append(action_term.reference_velocity[0].cpu().numpy().copy())
                policy.reset(dones)
                first_step = bool(dones[0])
        first_steps = np.array(trace.pop("first_step"), dtype=bool)
        trace = {key: np.stack(value).astype(np.float32) for key, value in trace.items()}
        trace["first_step"] = first_steps

        # -- values of the contract, read from the running environment rather than from constants
        state_dict = {key: value.detach() for key, value in policy.state_dict().items()}
        normalizer = getattr(policy, "obs_normalizer", None)
        eps = float(getattr(normalizer, "eps", 0.0))
        default_joint_pos = robot.data.default_joint_pos.torch[0, sdk_joint_ids].cpu().numpy()
        # The joints the policy does not command are held by their actuators, not necessarily at the
        # default posture. The runtime has to hold them where they stood in training, so the posture
        # is taken from the recording. Wheels turn freely and are not held.
        arm_in_sdk = [sdk_joint_names.index(name) for name in arm_joint_names]
        held_in_sdk = [
            i for i, name in enumerate(sdk_joint_names) if i not in arm_in_sdk and not name.startswith("wheel")
        ]
        recorded = trace["joint_position"][:, held_in_sdk]
        if float(np.ptp(recorded, axis=0).max()) > 0.01:
            raise RuntimeError("Joints the policy does not command moved during the recording.")
        held_joint_pos = recorded.mean(axis=0).round(3)
        if np.abs(held_joint_pos - default_joint_pos[held_in_sdk]).max() > 1.0e-3:
            print("[export] the joints that are not commanded were held away from their default posture:")
            for i, value in zip(held_in_sdk, held_joint_pos, strict=True):
                if abs(value - default_joint_pos[i]) > 1.0e-3:
                    print(f"    {sdk_joint_names[i]}: held at {value:.3f} rad, default {default_joint_pos[i]:.3f} rad")
        default_joint_pos = default_joint_pos.copy()
        default_joint_pos[held_in_sdk] = held_joint_pos
        scale = action_term._scale
        if torch.is_tensor(scale):
            raise RuntimeError("The runtime expects a scalar action scale.")
        limits = action_term._limits[0].cpu().numpy()
        control = {
            "rate": args_cli.stream_rate,
            "training_rate": training_rate,
            "controller_period": CONTROLLER_PERIOD,
            "training_physics_dt": base_env.physics_dt,
            "minimum_time": action_term.cfg.minimum_time,
            "velocity_limit": action_term.cfg.velocity_limit,
            "acceleration_limit": action_term.cfg.acceleration_limit,
            "cutoff_frequency": action_term.cfg.cutoff_frequency,
            "control_hold_time": CONTROL_HOLD_TIME,
            "max_target_lead": action_term.cfg.max_target_lead,
            "mode": action_term.cfg.controller,
        }
        impedance = None
        if action_term.cfg.controller == "impedance":
            action_term.cfg.validate_controller()
            # what the simulated drive used, for analysis of robot runs (the robot gets the command values)
            robot = base_env.scene["robot"]
            joint_ids = action_term._joint_ids
            impedance = {
                "joint_names": arm_joint_names,
                "stiffness": [float(v) for v in action_term.cfg.command_stiffness],
                "damping_ratio": float(action_term.cfg.command_damping_ratio),
                "torque_limit": [float(v) for v in action_term.cfg.command_torque_limit],
                "training": {
                    # nominal drive gains (each episode randomizes around them)
                    "stiffness": robot.data.default_joint_stiffness.torch[0, joint_ids].cpu().numpy().round(3).tolist(),
                    "damping": robot.data.default_joint_damping.torch[0, joint_ids].cpu().numpy().round(3).tolist(),
                    "generator": action_term.cfg.generator,
                    "command_delay_range_s": list(action_term.cfg.command_delay_range or ()),
                    "gravity_error_scale_range": list(action_term.cfg.gravity_error_scale_range or ()),
                    "bias_torque_limits": list(action_term.cfg.bias_torque_limits or ()),
                },
            }
            if len(impedance["stiffness"]) != len(arm_joint_names):
                raise RuntimeError("The impedance command needs one stiffness per commanded joint.")
        # The policy frame did not move in training, so the bank of root-frame poses is one fixed
        # set of poses in the policy frame. The runtime's grid of reachable cells is aligned with
        # the axes of the frame it is expressed in, so the two frames must not be rotated.
        frame_poses = trace["policy_frame_pose"].astype(np.float64)
        frame_motion = np.ptp(frame_poses, axis=0)
        print(
            f"[export] policy frame motion over the trace: position {frame_motion[:3].max() * 1000:.4f} mm,"
            f" quaternion {frame_motion[3:].max():.2e}"
        )
        # The torso is a stiff position servo; the impedance arm's gravity-error and friction-bias
        # torques deflect it by a few 1e-4 rad. Below 1 mm and 1e-3 (0.1 deg) the bank stays valid.
        if float(frame_motion[:3].max()) > 1.0e-3 or float(frame_motion[3:].max()) > 1.0e-3:
            raise RuntimeError("The policy frame moved during the recording.")
        policy_frame_pose = frame_poses.mean(axis=0)
        policy_frame_pose[3:] /= np.linalg.norm(policy_frame_pose[3:])
        # a rotation of 1e-3 (0.1 deg) moves a target 1 m away by 1 mm; it is snapped to the identity below
        if float(np.abs(policy_frame_pose[3:6]).max()) > 1.0e-3:
            raise RuntimeError("The policy frame is rotated against the root frame; the bank cannot be re-expressed.")
        policy_frame_pose[3:] = (0.0, 0.0, 0.0, 1.0)
        command = {
            "frame": robot.body_names[0],
            "policy_frame": robot.body_names[policy_frame_id],
            "policy_frame_pose_in_training": policy_frame_pose.round(6).tolist(),
            "body": command_term.cfg.body_name,
            "body_offset": [float(value) for value in command_term.cfg.body_offset],
            "layout": "x, y, z, qx, qy, qz, qw",
            "resampling_time": command_term.cfg.resampling_time_range[0],
        }
        bank_path = Path(command_term.cfg.bank_path)

        # -- export and verify against the rsl_rl actions of the trace
        # (everything is done before the simulation closes, because closing it ends the process)
        weights, biases = fold_normalization(state_dict, eps, len(arm_joint_names))
        staging = Path(tempfile.mkdtemp(prefix="rby1_bundle_"))
        try:
            arrays = {f"weight_{i}": weight for i, weight in enumerate(weights)}
            arrays.update({f"bias_{i}": bias for i, bias in enumerate(biases)})
            if "obs_normalizer._mean" in state_dict:
                arrays["observation_mean"] = state_dict["obs_normalizer._mean"].cpu().numpy().reshape(-1)
                arrays["observation_std"] = state_dict["obs_normalizer._std"].cpu().numpy().reshape(-1) + eps
            np.savez(staging / "policy.npz", activation=np.array("elu"), **arrays)
            write_onnx(staging / "policy.onnx", weights, biases)
            with np.load(bank_path) as bank:
                workspace = {key: bank[key] for key in bank.files}
            for key in ("position", "voxel_origin"):
                workspace[key] = (workspace[key] - policy_frame_pose[:3]).astype(workspace[key].dtype)
            metadata = json.loads(str(workspace["metadata"]))
            metadata["frame"] = command["policy_frame"]
            metadata["source_frame"] = command["frame"]
            workspace["metadata"] = np.array(json.dumps(metadata))
            np.savez(staging / "workspace.npz", **workspace)
            np.savez(staging / "trace.npz", **trace)

            parity = {}
            for name, backend in (
                ("numpy", NumpyPolicy(staging / "policy.npz")),
                ("onnxruntime", OnnxPolicy(staging / "policy.onnx")),
            ):
                exported = np.stack([backend(observation).copy() for observation in trace["observation"]])
                parity[name] = float(np.abs(exported - trace["action"]).max())
            print(f"\n[export] task: {args_cli.task}")
            print(f"  checkpoint: {checkpoint}")
            print(f"  largest action difference to rsl_rl over {args_cli.trace_steps} steps: {parity}")
            if max(parity.values()) > args_cli.tolerance:
                raise RuntimeError(f"Exported policy differs from rsl_rl by more than {args_cli.tolerance}: {parity}")

            with np.load(staging / "workspace.npz") as bank:
                if float(bank["quaternion_xyzw"][:, 3].min()) <= 0.0:
                    raise RuntimeError("The runtime assumes pose commands with a positive quaternion w.")

            # three recorded states the runtime uses to check the robot's kinematic model on connection
            samples = np.linspace(0, args_cli.trace_steps - 1, 3).astype(int)
            config_files = [run_dir / "params" / "env.yaml", run_dir / "params" / "agent.yaml"]
            contract = {
                "schema_version": CONTRACT_SCHEMA_VERSION,
                "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                "task": args_cli.task,
                "robot": {
                    "model": model_key.upper(),
                    "joint_names": sdk_joint_names,
                    "default_joint_position": default_joint_pos.astype(float).round(6).tolist(),
                },
                "observation": {
                    "terms": [
                        {"name": term, "size": size, "meaning": OBSERVATION_TERMS[term]}
                        for term, size in zip(observation_terms, observation_sizes, strict=True)
                    ],
                    "size": int(trace["observation"].shape[1]),
                },
                "action": {
                    "joint_names": arm_joint_names,
                    "mode": "offset_from_default",
                    "scale": float(scale),
                    "lower_limit": limits[:, 0].astype(float).round(6).tolist(),
                    "upper_limit": limits[:, 1].astype(float).round(6).tolist(),
                    "meaning": "joint position target = default position of the joints + scale * action, clipped"
                    " to the limits; before a target is sent it is clipped to control.max_target_lead around"
                    " the measured joint position",
                },
                "command": command,
                "control": control,
                **({"impedance": impedance} if impedance is not None else {}),
                "policy": {"default_backend": "numpy", "files": {"numpy": "policy.npz", "onnxruntime": "policy.onnx"}},
                "workspace": {"file": "workspace.npz"},
                "kinematics_check": [
                    {
                        "joint_position": trace["joint_position"][i].astype(float).round(6).tolist(),
                        "pose_in_policy_frame": pose_in_frame(
                            trace["ee_pose"][i].astype(np.float64), trace["policy_frame_pose"][i].astype(np.float64)
                        )
                        .round(6)
                        .tolist(),
                    }
                    for i in samples
                ],
                "training": {
                    "checkpoint": f"{run_dir.name}/{checkpoint.name}",
                    "checkpoint_sha256": sha256_of(checkpoint),
                    "config_sha256": {path.name: sha256_of(path) for path in config_files if path.is_file()},
                    "isaaclab": importlib.metadata.version("isaaclab"),
                    "rsl_rl": importlib.metadata.version("rsl-rl-lib"),
                },
                "parity": {
                    "tolerance": args_cli.tolerance,
                    "max_action_difference": parity,
                    "steps": args_cli.trace_steps,
                },
                "sha256": {
                    name: sha256_of(staging / name)
                    for name in ("policy.npz", "policy.onnx", "workspace.npz", "trace.npz")
                },
            }
            with open(staging / "contract.json", "w") as file:
                json.dump(contract, file, indent=2)
                file.write("\n")

            # The runtime must rebuild the recorded observations from the recorded states with the
            # contract just written. The previous action is zero after a reset, and the previous
            # joint target is the measured joint position.
            bundle = load_contract(staging, verify_files=False)
            builder = ObservationBuilder(bundle)
            last_action = np.zeros(len(arm_in_sdk), dtype=np.float32)
            for step in range(len(trace["observation"])):
                if trace["first_step"][step]:
                    last_action[:] = 0.0
                    last_target = trace["joint_position"][step, arm_in_sdk]
                rebuilt = builder.build(
                    trace["joint_position"][step],
                    trace["joint_velocity"][step],
                    trace["command"][step],
                    last_action,
                    trace["ee_pose"][step],
                    last_target,
                    trace["policy_frame_pose"][step],
                )
                if np.abs(rebuilt - trace["observation"][step]).max() > 1.0e-4:
                    raise RuntimeError(f"The runtime cannot rebuild the recorded observation of step {step}.")
                last_action[:] = trace["action"][step]
                last_target = trace["joint_target"][step]

            if output_dir.exists():
                shutil.rmtree(output_dir)  # only reached with --overwrite
            output_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staging), str(output_dir))
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        print(f"  bundle written to: {output_dir}")
        for path in sorted(output_dir.iterdir()):
            print(f"    {path.name}: {path.stat().st_size / 1024:.1f} kB")

        env.close()


if __name__ == "__main__":
    main()
