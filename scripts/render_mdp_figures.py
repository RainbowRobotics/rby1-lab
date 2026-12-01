# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render the scenes of ``docs/mdp.md`` and record where the quantities of the MDP fall in each image.

For one scene the script builds the task with a single environment, adds one pinhole camera per view, brings the
scene into the state the figure shows and saves every view together with a JSON file. The JSON holds the image
coordinates of the frames, keypoints and joints the document refers to (projected with each camera's own
intrinsics and pose) and the values the figure quotes. Labels and arrows are drawn afterwards by
``tools/docs/annotate_mdp_figures.py``, so changing an annotation does not need Isaac Sim.

.. code-block:: bash

    for scene in joints reach deploy_reach gear dance; do
        uv run --extra isaacsim python scripts/render_mdp_figures.py --scene $scene
    done
    uv run --extra isaacsim python tools/docs/annotate_mdp_figures.py

Scenes and tasks:

* ``joints``: joint names of RB-Y1 Model A (``Rby1Lab-Reach-RBY1-A``, arms spread so that no joint hides another);
* ``reach``: base, hand and target frames and the target box of ``Rby1Lab-Reach-RBY1-A``;
* ``deploy_reach``: the ``link_torso_5`` frame and the pose bank of ``Rby1Lab-Deploy-Reach-RBY1-M``;
* ``gear``: gear and gear base keypoints of ``Rby1Lab-GearAssembly-RBY1-A``;
* ``dance``: keypoints, base frames, support polygon and zero-moment point of ``Rby1Lab-Dance-RBY1-M`` under a
  constant random action, so that the measured state visibly differs from the reference.
"""

"""Parse the command-line arguments first."""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

SCENES = {
    "joints": "Rby1Lab-Reach-RBY1-A",
    "reach": "Rby1Lab-Reach-RBY1-A",
    "deploy_reach": "Rby1Lab-Deploy-Reach-RBY1-M",
    "gear": "Rby1Lab-GearAssembly-RBY1-A",
    "dance": "Rby1Lab-Dance-RBY1-M",
}
"""Task rendered for each scene."""

VIEWS = {
    "joints": {"front": (57.0, 1900, 1700)},
    "reach": {"wide": (78.0, 1400, 1800), "close": (60.0, 1600, 1300)},
    "deploy_reach": {"wide": (44.0, 1900, 1300)},
    "gear": {"wide": (78.0, 1400, 1800), "close": (58.0, 1700, 1400)},
    "dance": {"wide": (66.0, 1500, 1700)},
}
"""Views of each scene: focal length [mm] (horizontal aperture 20.955 mm), image width and height [px]."""

parser = argparse.ArgumentParser(description="Render the scenes of docs/mdp.md.")
parser.add_argument("--scene", choices=sorted(SCENES), required=True, help="Scene to render.")
parser.add_argument("--out", default="logs/mdp_figures", help="Directory of the raw images and JSON files.")
parser.add_argument("--steps", type=int, default=20, help="Environment steps before the images are taken.")
parser.add_argument("--samples", type=int, default=48, help="Render passes on the final state (path tracing).")
parser.add_argument("--seed", type=int, default=7, help="Seed of the environment and of the dance action.")
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()

"""Rest everything follows."""

import json
import os

import gymnasium as gym
import numpy as np
import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import CameraCfg

from isaaclab_tasks.utils import resolve_task_config

import rby1_lab.tasks  # noqa: F401

GEAR_NAMES = ("factory_gear_small", "factory_gear_medium", "factory_gear_large")
FRAME_AXIS_LENGTH = {"joints": 0.12, "reach": 0.09, "deploy_reach": 0.11, "gear": 0.045, "dance": 0.22}
"""Length of the drawn frame axes [m]."""
TOOL_FLANGE_OFFSET = (0.0, 0.0, -0.1261)
"""Gripper mount ``ee_right`` in the ``link_right_arm_6`` frame [m] (rby1-sdk URDF v1.2, fixed joint ``tool_right``)."""
FINGERTIP_OFFSET = (0.0, 0.0, -0.2616)
"""Midpoint of the closed fingertips in the ``link_right_arm_6`` frame [m] (``RBY1_GRIPPER_TCP_OFFSET``): the
end effector of the gripper tasks (Deploy Reach). The other reach tasks command the wrist link's origin."""
MIN_GOAL_DISTANCE = 0.16
"""Smallest hand-to-target distance of the Reach scenes [m], so that the position error shows."""
GROUND_COLOR = (0.035, 0.04, 0.05)
"""Tint of the ground plane: dark, so that the white robot stands out."""
DANCE_ACTION_STD = 0.5
"""Standard deviation of the constant action of the dance scene: large enough for the tracking errors to show."""
DANCE_BASE_ACTION = (-0.13, 0.45, -0.3)
"""Constant base action of the dance scene (the last three actions: vx, vy, wz corrections)."""
KEYPOINT_OFFSETS = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]])
"""Keypoints of the gear reward in the object frame, scaled by ``keypoint_scale`` (Isaac Lab ``full_6d`` + centre)."""
JOINT_FIGURE_POSE = {
    "right_arm_1": -0.55,
    "right_arm_3": -1.0,
    "left_arm_1": 0.55,
    "left_arm_3": -1.0,
}
"""Arm joints of the ``joints`` scene [rad], on top of the ready posture: elbows bent, arms away from the torso."""
RENDER_SETTINGS = {
    "/rtx/rendermode": "PathTracing",
    "/rtx/pathtracing/spp": 8,
    "/rtx/pathtracing/totalSpp": 512,
    "/rtx/pathtracing/optixDenoiser/enabled": True,
}
"""Path tracing with accumulation: the real-time mode upscales and smears the robot's edges."""


class Projector:
    """Projects world points into the image of a camera (ROS convention: x right, y down, z forward)."""

    def __init__(self, camera):
        self.pos = camera.data.pos_w.torch[0].double()
        self.quat = camera.data.quat_w_ros.torch[0].double()
        self.intrinsics = camera.data.intrinsic_matrices.torch[0].double()

    def __call__(self, points_w: torch.Tensor) -> list[list[float]]:
        points = points_w.reshape(-1, 3).double()
        local = math_utils.quat_apply(math_utils.quat_inv(self.quat).expand(len(points), 4), points - self.pos)
        pixels = (self.intrinsics @ local.T).T
        uv = pixels[:, :2] / pixels[:, 2:3]
        return uv.cpu().numpy().round(1).tolist()


def project_tree(project: Projector, tree):
    """Image coordinates of every point tensor in a nested dictionary of world points."""
    if isinstance(tree, torch.Tensor):
        return project(tree)
    return {key: project_tree(project, value) for key, value in tree.items()}


def frame_points(pos: torch.Tensor, quat: torch.Tensor, length: float) -> torch.Tensor:
    """Origin of a frame and the tips of its x, y and z axes in the world. Shape (4, 3)."""
    axes = math_utils.quat_apply(quat.expand(3, 4), torch.eye(3, device=pos.device, dtype=pos.dtype) * length)
    return torch.cat((pos.unsqueeze(0), pos + axes))


def body_pose(robot, body: str) -> tuple[torch.Tensor, torch.Tensor]:
    index = robot.find_bodies(body)[0][0]
    return robot.data.body_pos_w.torch[0, index], robot.data.body_quat_w.torch[0, index]


def unit(vector: tuple[float, float, float], device) -> torch.Tensor:
    out = torch.tensor(vector, device=device)
    return out / torch.linalg.norm(out)


# ---------------------------------------------------------------------------------------------------- scenes
def joints_world(env, length: float) -> tuple[dict, dict]:
    """Position and axis of every revolute joint of the robot, read from the USD joint prims."""
    from pxr import Usd, UsdPhysics

    robot = env.scene["robot"]
    stage = sim_utils.get_current_stage()
    root_path = "/World/envs/env_0/" + robot.cfg.prim_path.rsplit("/", 1)[-1]
    joints = {}
    # joints of an instanceable asset are instance proxies, which the default traversal skips
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        ids = robot.find_bodies(joint.GetBody1Rel().GetTargets()[0].name)[0]
        if not ids:
            continue
        body_pos = robot.data.body_pos_w.torch[0, ids[0]]
        body_quat = robot.data.body_quat_w.torch[0, ids[0]]
        local_pos = torch.tensor(list(joint.GetLocalPos1Attr().Get()), device=body_pos.device)
        rot = joint.GetLocalRot1Attr().Get()
        local_quat = torch.tensor([*rot.GetImaginary(), rot.GetReal()], device=body_pos.device)
        axis = torch.zeros(3, device=body_pos.device)
        axis["XYZ".index(joint.GetAxisAttr().Get())] = 1.0
        pos = body_pos + math_utils.quat_apply(body_quat, local_pos)
        axis_w = math_utils.quat_apply(math_utils.quat_mul(body_quat, local_quat), axis)
        joints[prim.GetName()] = torch.stack((pos - 0.5 * length * axis_w, pos, pos + 0.5 * length * axis_w))
    if not joints:
        valid = stage.GetPrimAtPath(root_path).IsValid()
        print(f"[render_mdp_figures] no revolute joints under {root_path} (prim valid: {valid})")
    return {"joints": joints}, {}


def reach_world(env, length: float, scene: str) -> tuple[dict, dict]:
    """Frames of the Reach tasks, the target box (Reach) or pose bank (Deploy Reach) and the tracking errors."""
    robot = env.scene["robot"]
    command = env.command_manager.get_term("ee_pose")
    root_pos, root_quat = robot.data.root_link_pos_w.torch[0], robot.data.root_link_quat_w.torch[0]
    wrist_pos, wrist_quat = body_pose(robot, command.cfg.body_name)
    # the commanded point: the wrist origin, or the gripper's tool centre point when the command has an offset
    point_pos, point_quat = command.point_pose_w
    ee_pos, ee_quat = point_pos[0], point_quat[0]
    goal_pos, goal_quat = command.pose_command_w[0, :3], command.pose_command_w[0, 3:]

    def base_to_world(points_b: torch.Tensor) -> torch.Tensor:
        return root_pos + math_utils.quat_apply(root_quat.expand(len(points_b), 4), points_b)

    frames = {
        "base": frame_points(root_pos, root_quat, length),
        "ee": frame_points(ee_pos, ee_quat, length),
        "wrist": frame_points(wrist_pos, wrist_quat, length),
        "goal": frame_points(goal_pos, goal_quat, length),
        # the hand's orientation drawn at the target: the angle between the two frames is the orientation error
        "ee_at_goal": frame_points(goal_pos, ee_quat, length),
    }

    def in_wrist(offset: tuple[float, float, float]) -> torch.Tensor:
        local = torch.tensor(offset, device=wrist_pos.device, dtype=wrist_pos.dtype)
        return (wrist_pos + math_utils.quat_apply(wrist_quat, local)).unsqueeze(0)

    world = {"frames": frames, "flange": in_wrist(TOOL_FLANGE_OFFSET)}
    if "ee_finger_r1" in robot.body_names:
        world["fingertip"] = in_wrist(FINGERTIP_OFFSET)
    if scene == "reach":
        ranges = command.cfg.ranges
        corners = [[x, y, z] for x in ranges.pos_x for y in ranges.pos_y for z in ranges.pos_z]
        world["target_box"] = base_to_world(torch.tensor(corners, device=root_pos.device))
    else:
        torso_pos, torso_quat = body_pose(robot, "link_torso_5")
        frames["torso_5"] = frame_points(torso_pos, torso_quat, length)
        generator = torch.Generator().manual_seed(0)
        sample = torch.randperm(len(command._bank), generator=generator)[:400].to(command._bank.device)
        world["bank"] = base_to_world(command._bank[sample, :3])
    error = math_utils.quat_error_magnitude(goal_quat.unsqueeze(0), ee_quat.unsqueeze(0))
    values = {
        "ee_body": command.cfg.body_name,
        "ee_offset": [float(value) for value in command.cfg.body_offset],
        "position_error_m": float(torch.linalg.norm(goal_pos - ee_pos)),
        "orientation_error_rad": float(error),
    }
    return world, values


def gear_world(env, length: float) -> tuple[dict, dict]:
    """Frames and keypoints of the held gear and of the gear base, and the shaft the gear goes on."""
    from rby1_lab.tasks.gear_assembly.config.rby1.joint_pos_env_cfg import GEAR_OFFSETS

    robot = env.scene["robot"]
    scale = env.reward_manager.get_term_cfg("end_effector_gear_keypoint_tracking").params.get("keypoint_scale", 1.0)
    gear_type = int(env._gear_type_manager.get_all_gear_type_indices()[0])
    assets = {"gear": env.scene[GEAR_NAMES[gear_type]], "gear_base": env.scene["factory_gear_base"]}
    poses = {
        name: (asset.data.root_link_pos_w.torch[0], asset.data.root_link_quat_w.torch[0])
        for name, asset in assets.items()
    }
    frames, keypoints = {}, {}
    for name, (pos, quat) in poses.items():
        offsets = KEYPOINT_OFFSETS.to(pos.device, pos.dtype) * scale
        frames[name] = frame_points(pos, quat, length)
        keypoints[name] = pos + math_utils.quat_apply(quat.expand(len(offsets), 4), offsets)
    (gear_pos, gear_quat), (base_pos, base_quat) = poses["gear"], poses["gear_base"]
    offset = torch.tensor([GEAR_OFFSETS[GEAR_NAMES[gear_type].removeprefix("factory_")], 0.0, 0.0])
    offset = offset.to(base_pos.device, base_pos.dtype)
    # the gear's origin coincides with the base's when it is assembled, so its hub sits at the same offset
    shaft_pos = base_pos + math_utils.quat_apply(base_quat, offset)
    hub_pos = gear_pos + math_utils.quat_apply(gear_quat, offset)
    frames["shaft"] = frame_points(shaft_pos, base_quat, length)
    frames["wrist"] = frame_points(*body_pose(robot, "link_right_arm_6"), length)
    world = {"frames": frames, "keypoints": keypoints, "hub": hub_pos.unsqueeze(0)}
    distance = torch.linalg.norm(keypoints["gear"] - keypoints["gear_base"], dim=1)
    values = {
        "gear_type": GEAR_NAMES[gear_type],
        "keypoint_scale_m": float(scale),
        "keypoint_distance_m": float(distance.mean()),
        "hub_to_shaft_m": float(torch.linalg.norm(hub_pos - shaft_pos)),
    }
    return world, values


def dance_world(env, length: float) -> tuple[dict, dict]:
    """Measured and reference keypoints and base frames, support polygon and zero-moment point of the dance."""
    from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import SUPPORT_POLYGON
    from rby1_lab.tasks.dance.mdp.support_reaction import support_zmp_windows

    command = env.command_manager.get_term("motion")
    robot = env.scene["robot"]
    base_w = robot.data.body_pos_w.torch[0, command.base_body_id]
    pose, ref = command.base_pose[0], command.ref_base_pose[0]
    ground = torch.stack((base_w[0], base_w[1], torch.zeros_like(base_w[0])))
    ref_ground = ground + torch.stack((ref[0] - pose[0], ref[1] - pose[1], torch.zeros_like(ref[0])))

    def yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
        return torch.stack((torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.cos(yaw / 2)))

    def base_to_world(points_b: torch.Tensor, origin: torch.Tensor) -> torch.Tensor:
        return origin + math_utils.quat_apply(yaw_quat(pose[2]).expand(len(points_b), 4), points_b)

    polygon = torch.tensor(SUPPORT_POLYGON, device=base_w.device, dtype=base_w.dtype)
    zmp = support_zmp_windows(env)[0]
    on_floor = torch.zeros(1, 1, device=base_w.device, dtype=base_w.dtype)
    world = {
        "frames": {
            "base": frame_points(ground, yaw_quat(pose[2]), length),
            "base_ref": frame_points(ref_ground, yaw_quat(ref[2]), length),
        },
        # both keypoint sets in the measured base frame, as the reward compares them
        "keypoints": base_to_world(command.keypoints_b[0], base_w),
        "keypoints_ref": base_to_world(command.ref_keypoints_b[0], base_w),
        "support_polygon": base_to_world(torch.cat((polygon, on_floor.expand(len(polygon), 1)), dim=1), ground),
        "zmp": base_to_world(torch.cat((zmp[-1:], on_floor), dim=1), ground),
    }
    delta = ref - pose
    cos, sin = torch.cos(pose[2]), torch.sin(pose[2])
    values = {
        "keypoint_bodies": [robot.body_names[i] for i in command.body_ids],
        "support_polygon_b": [list(vertex) for vertex in SUPPORT_POLYGON],
        "zmp_windows_b": zmp.cpu().numpy().round(4).tolist(),
        # reference base pose seen from the measured base: (dx, dy, dyaw)
        "base_error_b": [
            float(cos * delta[0] + sin * delta[1]),
            float(-sin * delta[0] + cos * delta[1]),
            float(torch.atan2(torch.sin(delta[2]), torch.cos(delta[2]))),
        ],
    }
    return world, values


def view_poses(env, scene: str) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Camera eye and look-at target of every view of the scene [m], from the scene's current state."""
    robot = env.scene["robot"]
    device = env.device
    root = robot.data.root_link_pos_w.torch[0]

    def offset(x: float, y: float, z: float) -> torch.Tensor:
        return torch.tensor([x, y, z], device=device)

    if scene == "joints":
        centre = root + offset(0.0, 0.0, 0.78)
        return {"front": (centre + offset(5.0, -1.9, 2.2), centre)}
    if scene == "reach":
        command = env.command_manager.get_term("ee_pose")
        middle = 0.5 * (body_pose(robot, command.cfg.body_name)[0] + command.pose_command_w[0, :3])
        centre = root + offset(0.05, -0.05, 0.78)
        return {
            "wide": (centre + 5.2 * unit((1.0, -0.85, 0.5), device), centre),
            "close": (middle + 1.5 * unit((1.0, -0.6, 0.55), device), middle),
        }
    if scene == "deploy_reach":
        centre = body_pose(robot, "link_torso_5")[0] + offset(0.15, -0.2, -0.22)
        command = env.command_manager.get_term("ee_pose")
        middle = 0.5 * (body_pose(robot, command.cfg.body_name)[0] + command.pose_command_w[0, :3])
        centre = 0.5 * (centre + middle)
        return {"wide": (centre + 3.6 * unit((1.0, -0.8, 0.5), device), centre)}
    if scene == "gear":
        gear_base = env.scene["factory_gear_base"].data.root_link_pos_w.torch[0]
        middle = 0.5 * (gear_base + body_pose(robot, "link_right_arm_6")[0])
        centre = root + offset(0.15, -0.15, 0.8)
        return {
            "wide": (centre + 5.2 * unit((1.0, -1.0, 0.55), device), centre),
            "close": (middle + 2.1 * unit((0.75, -1.0, 0.7), device), middle),
        }
    base = robot.data.body_pos_w.torch[0, env.command_manager.get_term("motion").base_body_id]
    centre = torch.stack((base[0], base[1], torch.zeros_like(base[0]))) + offset(0.0, 0.0, 0.78)
    return {"wide": (centre + 5.6 * unit((1.0, -0.75, 0.45), device), centre)}


# ---------------------------------------------------------------------------------------------------- main
def configure(env_cfg, scene: str) -> None:
    """Single deterministic environment with a dark ground, a key light and one camera per view."""
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args_cli.seed
    env_cfg.episode_length_s = max(env_cfg.episode_length_s, 60.0)
    commands = getattr(env_cfg, "commands", None)
    for term in vars(commands).values() if hasattr(commands, "__dict__") else ():
        if hasattr(term, "debug_vis"):
            term.debug_vis = False
    if scene == "joints":
        env_cfg.scene.robot.init_state.joint_pos = {**env_cfg.scene.robot.init_state.joint_pos, **JOINT_FIGURE_POSE}
    if scene in ("joints", "reach"):
        # the reset would offset the arm joints at random
        env_cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    ground = getattr(env_cfg.scene, "ground", None)
    if ground is not None:
        ground.spawn.color = GROUND_COLOR
    else:
        # the dance scene has no ground; the planar base carries the robot, so this one is only seen
        env_cfg.scene.doc_ground = AssetBaseCfg(
            prim_path="/World/DocGround", spawn=sim_utils.GroundPlaneCfg(color=GROUND_COLOR)
        )
    env_cfg.scene.doc_key_light = AssetBaseCfg(
        prim_path="/World/DocKeyLight",
        spawn=sim_utils.DistantLightCfg(intensity=1800.0, angle=2.0, color=(1.0, 0.98, 0.95)),
        # shining down from the front right of the robot (x, y, z, w)
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.32, 0.25, 0.1, 0.9)),
    )
    for view, (focal_length, width, height) in VIEWS[scene].items():
        camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/DocCamera_" + view,
            update_period=0,
            width=width,
            height=height,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=focal_length, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.05, 1e4)
            ),
        )
        setattr(env_cfg.scene, f"doc_camera_{view}", camera)


def main() -> None:
    scene = args_cli.scene
    task = SCENES[scene]
    env_cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides)
    configure(env_cfg, scene)

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(task, cfg=env_cfg).unwrapped
        env.reset()
        robot = env.scene["robot"]
        zero = torch.zeros(1, env.action_manager.total_action_dim, device=env.device)
        action = zero
        if scene == "dance":
            generator = torch.Generator().manual_seed(args_cli.seed)
            action = (DANCE_ACTION_STD * torch.randn(1, zero.shape[1], generator=generator)).to(env.device)
            # the base lags behind and to the right of the reference and turns away from it
            action[0, -3:] = torch.tensor(DANCE_BASE_ACTION, device=env.device)
        if scene in ("reach", "deploy_reach"):
            # resample until the target is visibly away from the hand
            command = env.command_manager.get_term("ee_pose")
            for _ in range(60):
                env.step(zero)
                goal = command.pose_command_w[0, :3]
                if torch.linalg.norm(goal - body_pose(robot, command.cfg.body_name)[0]) >= MIN_GOAL_DISTANCE:
                    break
                env.reset()
        for _ in range(args_cli.steps):
            env.step(action)

        # the state is final: place the cameras and let the path tracer accumulate on the still scene
        cameras = {view: env.scene[f"doc_camera_{view}"] for view in VIEWS[scene]}
        for view, (eye, target) in view_poses(env, scene).items():
            cameras[view].set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))
        for name, value in RENDER_SETTINGS.items():
            env.sim.set_setting(name, value)
        for _ in range(args_cli.samples):
            env.sim.render()

        length = FRAME_AXIS_LENGTH[scene]
        if scene == "joints":
            world, values = joints_world(env, length)
        elif scene in ("reach", "deploy_reach"):
            world, values = reach_world(env, length, scene)
        elif scene == "gear":
            world, values = gear_world(env, length)
        else:
            world, values = dance_world(env, length)

        os.makedirs(args_cli.out, exist_ok=True)
        from PIL import Image

        record = {"scene": scene, "task": task, "values": values, "views": {}}
        for view, camera in cameras.items():
            camera.update(dt=0.0, force_recompute=True)
            image = camera.data.output["rgb"].torch[0, ..., :3].cpu().numpy().astype(np.uint8)
            file = f"{scene}_{view}.png"
            Image.fromarray(image).save(os.path.join(args_cli.out, file))
            record["views"][view] = {
                "image": file,
                "size": [image.shape[1], image.shape[0]],
                **project_tree(Projector(camera), world),
            }
        with open(os.path.join(args_cli.out, f"{scene}.json"), "w") as file:
            json.dump(record, file, indent=1, ensure_ascii=False)
        print(f"[render_mdp_figures] wrote {args_cli.out}/{scene}.json and {len(cameras)} view(s)")
        print(f"[render_mdp_figures] values: {json.dumps(values, ensure_ascii=False)}")
        env.close()


if __name__ == "__main__":
    main()
