# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check an RB-Y1 robot configuration in simulation.

The script spawns fixed-base robots and runs three checks:

* **Kinematics**: random joint configurations are written to the simulator and every link pose is
  compared with forward kinematics of the reference URDF. This validates joint axes, signs and
  frame offsets of the USD asset.
* **Gravity hold**: the robot holds the ready pose under gravity; joint drift and effort are
  reported against the limits.
* **Step response**: each actuated upper-body joint tracks a position step; overshoot, settling
  error and effort saturation are reported per joint.

.. code-block:: bash

    uv run --extra isaacsim python scripts/check_robot.py --model a
    uv run --extra isaacsim python scripts/check_robot.py --model m --high_pd --physics_dt 0.002
    uv run --extra isaacsim python scripts/check_robot.py --model a --physics newton_mjwarp
"""

"""Parse the command-line arguments first."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Check an RB-Y1 robot configuration in simulation.")
parser.add_argument("--model", choices=["a", "m"], default="a", help="Robot model to check.")
parser.add_argument("--high_pd", action="store_true", help="Check the stiff arm actuator profile.")
parser.add_argument("--gripper", action="store_true", help="Check the asset with RB grippers mounted.")
parser.add_argument("--num_envs", type=int, default=64, help="Number of robots for the kinematics check.")
parser.add_argument(
    "--physics", choices=["isaacsim_physx", "newton_mjwarp"], default="isaacsim_physx", help="Physics backend."
)
parser.add_argument("--physics_dt", type=float, default=1.0 / 200.0, help="Physics step [s].")
parser.add_argument("--hold_time", type=float, default=10.0, help="Duration of the gravity-hold check [s].")
parser.add_argument("--step_size", type=float, default=0.1, help="Position step of the step-response check [rad].")
parser.add_argument("--step_time", type=float, default=2.0, help="Duration of the step-response check [s].")
parser.add_argument("--seed", type=int, default=0, help="Seed for the random joint configurations.")
add_launcher_args(parser)
args_cli = parser.parse_args()

"""Rest everything follows."""

import math
import sys
from dataclasses import MISSING
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pinocchio as pin
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass, instantiate, replace

from rby1_lab.assets import RBY1_LAB_ASSETS_DIR
from rby1_lab.assets.robots import (
    RBY1_A_CFG,
    RBY1_A_GRIPPER_CFG,
    RBY1_A_HIGH_PD_CFG,
    RBY1_M_CFG,
    RBY1_M_GRIPPER_CFG,
    RBY1_M_HIGH_PD_CFG,
)

# the workspace tools hold the one reader of urdf/core_joint_limits.json, so every URDF model here has the core's ranges
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "workspace"))
from build_reach_bank import apply_core_joint_limits

ROBOT_CFGS = {"a": RBY1_A_CFG, "m": RBY1_M_CFG}
HIGH_PD_CFGS = {"a": RBY1_A_HIGH_PD_CFG, "m": RBY1_M_HIGH_PD_CFG}
GRIPPER_CFGS = {"a": RBY1_A_GRIPPER_CFG, "m": RBY1_M_GRIPPER_CFG}
URDF_PATHS = {
    "a": RBY1_LAB_ASSETS_DIR / "robots" / "rby1" / "urdf" / "rby1_a_v1.2.urdf",
    "m": RBY1_LAB_ASSETS_DIR / "robots" / "rby1" / "urdf" / "rby1_m_v1.2.urdf",
}
UPPER_BODY_JOINTS = ["torso_.*", ".*_arm_.*", "head_.*"]

# pass/fail thresholds
FK_POS_TOL = 1.0e-3  # [m]
FK_ROT_TOL = math.radians(0.1)  # [rad]
HOLD_DRIFT_TOL = math.radians(2.0)  # [rad], allows the gravity sag of the compliant arm profile
STEP_OVERSHOOT_TOL = 0.25  # fraction of the step
STEP_ERROR_TOL = 0.02  # [rad], allows joint friction and the gravity sag of the compliant arm profile


@configclass
class CheckSceneCfg(InteractiveSceneCfg):
    """Scene with a ground plane, a light and one fixed-base robot per environment."""

    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    robot: ArticulationCfg = MISSING


def spawn_robots(model: str, high_pd: bool, gripper: bool, num_envs: int) -> tuple[Articulation, torch.Tensor]:
    """Spawn fixed-base robots and return the articulation and the environment origins."""
    robot_cfg = GRIPPER_CFGS[model] if gripper else ROBOT_CFGS[model]
    if high_pd:
        robot_cfg = replace(robot_cfg, actuators=HIGH_PD_CFGS[model].actuators)
    scene_cfg = CheckSceneCfg(num_envs=num_envs, env_spacing=2.5)
    scene_cfg.robot = replace(
        robot_cfg, prim_path="{ENV_REGEX_NS}/Robot", spawn=replace(robot_cfg.spawn, fix_root_link=True)
    )
    scene = instantiate(scene_cfg)
    return scene["robot"], scene.env_origins


def write_state(robot: Articulation, origins: torch.Tensor, joint_pos: torch.Tensor) -> None:
    """Teleport the robots to a joint configuration and make it the position target."""
    root_pose = robot.data.default_root_pose.torch.clone()
    root_pose[:, :3] += origins
    robot.write_root_pose_to_sim_index(root_pose=root_pose)
    robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros_like(robot.data.default_root_vel.torch))
    robot.write_joint_position_to_sim_index(position=joint_pos)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos))
    robot.reset()
    robot.actuators.target_command.set_position_index(value=joint_pos)
    robot.write_data_to_sim()


def step(sim: SimulationContext, robot: Articulation) -> None:
    """Advance the simulation by one physics step."""
    robot.write_data_to_sim()
    sim.step(render=False)
    robot.update(sim.get_physics_dt())


def load_urdf_model(urdf_path: str) -> pin.Model:
    """Load the kinematic model of a rby1-sdk URDF, with the joint ranges the robot's core enforces.

    The vendor URDF uses a non-standard ``capsule`` collision geometry and omits ``effort`` on
    the wheel limits, which strict URDF parsers reject. Geometry is dropped and the missing limit
    attributes are filled in before parsing; neither affects forward kinematics. The ranges are
    narrowed as for the USD assets (``urdf/core_joint_limits.json``), so the model and the
    simulated robot agree on them.
    """
    root = ElementTree.parse(urdf_path).getroot()
    for link in root.findall("link"):
        for tag in ("visual", "collision"):
            for element in link.findall(tag):
                link.remove(element)
    for limit in root.iter("limit"):
        limit.attrib.setdefault("effort", "0")
        limit.attrib.setdefault("velocity", "0")
    return apply_core_joint_limits(pin.buildModelFromXML(ElementTree.tostring(root, encoding="unicode")), urdf_path)


def check_kinematics(sim: SimulationContext, robot: Articulation, origins: torch.Tensor, urdf_path: str) -> bool:
    """Compare simulated link poses with URDF forward kinematics at random configurations."""
    model = load_urdf_model(urdf_path)
    data = model.createData()

    limits = robot.data.joint_pos_limits.torch
    lower = torch.clamp(limits[..., 0], min=-math.pi)
    upper = torch.clamp(limits[..., 1], max=math.pi)
    joint_pos = lower + torch.rand_like(lower) * (upper - lower)
    write_state(robot, origins, joint_pos)
    step(sim, robot)

    sim_joint_pos = robot.data.joint_pos.torch.cpu().numpy()
    body_pose = robot.data.body_link_pose_w.torch.cpu().numpy()
    base_id = robot.body_names.index("base")

    shared_joints = [name for name in robot.joint_names if model.existJointName(name)]
    shared_bodies = [name for name in robot.body_names if model.existFrame(name)]

    worst_pos, worst_rot, worst_pos_body, worst_rot_body = 0.0, 0.0, "", ""
    for env in range(body_pose.shape[0]):
        q = pin.neutral(model)
        for name in shared_joints:
            joint = model.joints[model.getJointId(name)]
            value = sim_joint_pos[env, robot.joint_names.index(name)]
            if joint.nq == 2:  # continuous joints are stored as (cos, sin)
                q[joint.idx_q : joint.idx_q + 2] = (math.cos(value), math.sin(value))
            else:
                q[joint.idx_q] = value
        pin.framesForwardKinematics(model, data, q)

        world_from_base = pose_to_se3(body_pose[env, base_id])
        for name in shared_bodies:
            sim_pose = world_from_base.actInv(pose_to_se3(body_pose[env, robot.body_names.index(name)]))
            ref_pose = data.oMf[model.getFrameId(name)]
            pos_error = float(np.linalg.norm(sim_pose.translation - ref_pose.translation))
            rot_error = float(np.linalg.norm(pin.log3(ref_pose.rotation.T @ sim_pose.rotation)))
            if pos_error > worst_pos:
                worst_pos, worst_pos_body = pos_error, name
            if rot_error > worst_rot:
                worst_rot, worst_rot_body = rot_error, name

    passed = worst_pos < FK_POS_TOL and worst_rot < FK_ROT_TOL
    print(
        f"\n[kinematics] {body_pose.shape[0]} configurations, {len(shared_joints)} joints, {len(shared_bodies)} links"
    )
    print(f"  joints not in URDF: {sorted(set(robot.joint_names) - set(shared_joints))[:6]} ...")
    print(f"  max position error: {worst_pos * 1e3:.4f} mm ({worst_pos_body})")
    print(f"  max rotation error: {math.degrees(worst_rot):.5f} deg ({worst_rot_body})")
    print(f"  result: {'PASS' if passed else 'FAIL'}")
    return passed


def pose_to_se3(pose: np.ndarray) -> pin.SE3:
    """Convert a ``(x, y, z, qx, qy, qz, qw)`` pose to a pinocchio transform."""
    quat = pin.Quaternion(float(pose[6]), float(pose[3]), float(pose[4]), float(pose[5]))
    return pin.SE3(quat.normalized().toRotationMatrix(), pose[:3].astype(np.float64))


def check_gravity_hold(sim: SimulationContext, robot: Articulation, origins: torch.Tensor, duration: float) -> bool:
    """Hold the ready pose under gravity and report drift and effort."""
    default_pos = robot.data.default_joint_pos.torch.clone()
    write_state(robot, origins, default_pos)
    num_steps = int(duration / sim.get_physics_dt())
    max_effort = torch.zeros_like(default_pos[0])
    finite = True
    for _ in range(num_steps):
        step(sim, robot)
        effort = robot.actuators.applied_effort.torch
        finite = finite and bool(torch.isfinite(robot.data.joint_pos.torch).all())
        max_effort = torch.maximum(max_effort, effort.abs().amax(dim=0))

    joint_ids, joint_names = robot.find_joints(UPPER_BODY_JOINTS)
    drift = (robot.data.joint_pos.torch - default_pos).abs().amax(dim=0)
    velocity = robot.data.joint_vel.torch.abs().amax(dim=0)
    effort_ratio = max_effort / robot.data.joint_effort_limits.torch[0]
    worst = int(torch.argmax(drift[joint_ids]))
    root_drift = float((robot.data.root_pos_w.torch - origins).norm(dim=-1).max())

    passed = finite and float(drift[joint_ids].max()) < HOLD_DRIFT_TOL
    print(f"\n[gravity hold] {duration:.1f} s at dt={sim.get_physics_dt():.4f}")
    print(f"  max joint drift: {math.degrees(float(drift[joint_ids].max())):.4f} deg ({joint_names[worst]})")
    print(f"  max joint speed at end: {float(velocity[joint_ids].max()):.5f} rad/s")
    print(f"  max effort / limit: {float(effort_ratio[joint_ids].max()):.3f}")
    print(f"  root position drift: {root_drift * 1e3:.4f} mm")
    print(f"  result: {'PASS' if passed else 'FAIL'}")
    return passed


def check_step_response(
    sim: SimulationContext, robot: Articulation, origins: torch.Tensor, step_size: float, duration: float
) -> bool:
    """Apply a position step to one joint per robot and report the tracking quality."""
    joint_ids, joint_names = robot.find_joints(UPPER_BODY_JOINTS)
    num_tests = min(len(joint_ids), robot.num_instances)
    default_pos = robot.data.default_joint_pos.torch.clone()
    write_state(robot, origins, default_pos)

    limits = robot.data.joint_pos_limits.torch[0]
    target = default_pos.clone()
    direction = torch.ones(num_tests, device=robot.device)
    for test in range(num_tests):
        joint_id = joint_ids[test]
        # step away from the nearer joint limit
        if default_pos[test, joint_id] + step_size > limits[joint_id, 1]:
            direction[test] = -1.0
        target[test, joint_id] += direction[test] * step_size
    robot.actuators.target_command.set_position_index(value=target)

    rows = torch.arange(num_tests, device=robot.device)
    cols = torch.as_tensor(joint_ids[:num_tests], device=robot.device)
    num_steps = int(duration / sim.get_physics_dt())
    progress = torch.zeros(num_steps, num_tests, device=robot.device)
    max_effort = torch.zeros(num_tests, device=robot.device)
    for index in range(num_steps):
        step(sim, robot)
        moved = (robot.data.joint_pos.torch[rows, cols] - default_pos[rows, cols]) * direction
        progress[index] = moved / step_size
        max_effort = torch.maximum(max_effort, robot.actuators.applied_effort.torch[rows, cols].abs())

    overshoot = (progress.amax(dim=0) - 1.0).clamp(min=0.0)
    final_error = (progress[-1] - 1.0).abs() * step_size
    reached = progress >= 0.9
    rise_time = torch.where(reached.any(dim=0), reached.float().argmax(dim=0) * sim.get_physics_dt(), torch.nan)
    effort_ratio = max_effort / robot.data.joint_effort_limits.torch[0, cols]

    finite = bool(torch.isfinite(progress).all())
    passed = finite and bool((overshoot < STEP_OVERSHOOT_TOL).all()) and bool((final_error < STEP_ERROR_TOL).all())
    print(f"\n[step response] {step_size:.2f} rad step, {duration:.1f} s at dt={sim.get_physics_dt():.4f}")
    print(f"  {'joint':<14}{'rise 90% [s]':>14}{'overshoot [%]':>15}{'final err [deg]':>17}{'effort/limit':>14}")
    for test in range(num_tests):
        print(
            f"  {joint_names[test]:<14}{float(rise_time[test]):>14.3f}{float(overshoot[test]) * 100:>15.2f}"
            f"{math.degrees(float(final_error[test])):>17.4f}{float(effort_ratio[test]):>14.3f}"
        )
    print(f"  result: {'PASS' if passed else 'FAIL'}")
    return passed


def main() -> int:
    """Run all checks and return a process exit code."""
    torch.manual_seed(args_cli.seed)
    if args_cli.physics == "newton_mjwarp":
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

        physics_cfg = NewtonCfg(
            solver_cfg=MJWarpSolverCfg(njmax=200, nconmax=100, cone="pyramidal", integrator="implicitfast"),
            num_substeps=1,
        )
    else:
        from isaaclab_physx.physics import PhysxCfg

        physics_cfg = PhysxCfg()
    sim_cfg = sim_utils.SimulationCfg(dt=args_cli.physics_dt, device=args_cli.device, physics=physics_cfg)
    with launch_simulation(sim_cfg, args_cli):
        sim = SimulationContext(sim_cfg)
        robot, origins = spawn_robots(args_cli.model, args_cli.high_pd, args_cli.gripper, args_cli.num_envs)
        sim.reset()

        profile = ("high PD" if args_cli.high_pd else "default") + (", grippers" if args_cli.gripper else "")
        print(
            f"[robot] model {args_cli.model.upper()} ({profile}): {robot.num_joints} joints, {robot.num_bodies} bodies"
        )
        print(f"  fixed base: {robot.is_fixed_base}, root link: {robot.body_names[0]}")
        print(f"  joints: {robot.joint_names}")

        results = {
            "kinematics": check_kinematics(sim, robot, origins, str(URDF_PATHS[args_cli.model])),
            "gravity hold": check_gravity_hold(sim, robot, origins, args_cli.hold_time),
            "step response": check_step_response(sim, robot, origins, args_cli.step_size, args_cli.step_time),
        }
        # Isaac Sim ends the process when the launcher context closes, so report before leaving it.
        print("\n[summary] " + ", ".join(f"{name}: {'PASS' if ok else 'FAIL'}" for name, ok in results.items()))

    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
