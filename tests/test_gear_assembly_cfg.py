# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The RB-Y1 gear assembly configuration: grasp geometry, finger directions, controller model and observations."""

import pytest
import torch

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import rby1_lab.tasks  # noqa: F401
from rby1_lab.tasks.gear_assembly.config.rby1 import joint_pos_env_cfg as gear_cfg
from rby1_lab.tasks.gear_assembly.mdp.events import finger_positions
from rby1_lab.tasks.reach.mdp.actions_cfg import ReferenceJointPositionActionCfg
from rby1_lab.tasks.reach.mdp.reference_generator import TrapezoidalGenerator

TASK = "Rby1Lab-GearAssembly-RBY1-A"


def _quat_apply(quat_xyzw, vector):
    x, y, z, w = quat_xyzw
    q = torch.tensor([x, y, z])
    v = torch.tensor(vector, dtype=torch.float32)
    t = 2.0 * torch.linalg.cross(q, v)
    return v + w * t + torch.linalg.cross(q, t)


@pytest.mark.unit
def test_grasp_puts_the_wrist_straight_above_each_shaft():
    """In the gear frame the wrist is at the shaft position, ``GEAR_GRASP_HEIGHT`` above the gear origin."""
    for name, offset in gear_cfg.GEAR_OFFSETS.items():
        in_gear = _quat_apply(gear_cfg.GRASP_ROT_OFFSET, gear_cfg.GEAR_OFFSETS_GRASP[name])
        torch.testing.assert_close(in_gear, torch.tensor([offset, 0.0, gear_cfg.GEAR_GRASP_HEIGHT]), atol=1e-6, rtol=0)
    # the fingertips, 0.2616 m below the wrist, are above the toothed disc (26.3 mm) and on the hub (45 mm)
    fingertip = gear_cfg.GEAR_GRASP_HEIGHT - 0.2616
    assert 0.0263 + 0.002 < fingertip < 0.045 - 0.010
    # the fingers close along the wrist x axis, which the grasp turns onto the gear y axis
    torch.testing.assert_close(
        _quat_apply(gear_cfg.GRASP_ROT_OFFSET, [1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0]), atol=1e-6, rtol=0
    )


@pytest.mark.unit
def test_finger_positions_open_both_fingers_outwards():
    """r1 opens towards negative and r2 towards positive positions; each takes half of the gap."""
    signs = torch.tensor(gear_cfg.FINGER_OPENING_SIGNS)
    positions = finger_positions(torch.tensor([0.0, 0.05, 0.1]), signs)
    torch.testing.assert_close(positions, torch.tensor([[0.0, 0.0], [-0.025, 0.025], [-0.05, 0.05]]))


@pytest.mark.unit
def test_gear_hubs_fit_the_gripper():
    """Every hub is narrower than the largest pad gap (2 x 0.05 m) with room to open around it."""
    for diameter in gear_cfg.GEAR_HUB_DIAMETERS.values():
        assert diameter + 0.01 < 0.1


@pytest.mark.unit
def test_generator_limits_follow_one_action_within_three_policy_steps():
    """Through the 100 Hz stream and a 10 ms delay, one 0.025 rad action is 90 % done within three policy steps."""
    generator = TrapezoidalGenerator(1, 1, "cpu")
    generator.reset(slice(None), torch.zeros(1, 1))
    delay, period, dt = 0.010, 1.0 / 30.0, 0.002
    origin, reached, target = 0.0, None, gear_cfg.ACTION_SCALE
    for step in range(int(0.3 / dt)):
        now = step * dt
        # a command sent every 10 ms re-plans the generator 10 ms later from its current state
        if step % 5 == 0 and now >= delay:
            position, velocity = generator.at_time(torch.tensor([now - origin]))
            generator.update(
                slice(None),
                position,
                velocity,
                torch.full((1, 1), target),
                gear_cfg.REFERENCE_VELOCITY_LIMIT,
                gear_cfg.REFERENCE_ACCELERATION_LIMIT,
                gear_cfg.REFERENCE_MINIMUM_TIME,
            )
            origin = now
        position, _ = generator.at_time(torch.tensor([now - origin]))
        if reached is None and position.item() >= 0.9 * target:
            reached = now
    assert reached is not None and reached <= 3 * period


@pytest.mark.unit
def test_relative_action_rejects_the_default_offset():
    cfg = ReferenceJointPositionActionCfg(
        asset_name="robot",
        joint_names=["j"],
        velocity_limit=1.0,
        acceleration_limit=1.0,
        minimum_time=0.1,
        cutoff_frequency=5.0,
        relative_anchor="measured",
        use_default_offset=True,
    )
    with pytest.raises(ValueError, match="use_default_offset"):
        cfg.validate_controller()


@pytest.mark.unit
def test_gear_env_matches_the_example_interface():
    """Policy rate, action and observations follow the example, so Isaac ROS nodes can serve the policy."""
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    assert 1.0 / (cfg.sim.dt * cfg.decimation) == pytest.approx(30.0)
    action = cfg.actions.arm_action
    assert action.relative_anchor == "measured" and not action.use_default_offset
    assert action.scale == 0.025
    assert list(action.joint_names) == gear_cfg.ARM_JOINT_NAMES
    assert action.controller == "impedance" and action.generator == "exact" and action.cutoff_frequency is None
    action.validate_controller()
    policy = cfg.observations.policy
    # the order of Isaac ROS's obs_order: arm_dof_pos, arm_dof_vel, shaft_pos, shaft_quat
    terms = [name for name in vars(policy) if name in ("joint_pos", "joint_vel", "gear_shaft_pos", "gear_shaft_quat")]
    assert terms == ["joint_pos", "joint_vel", "gear_shaft_pos", "gear_shaft_quat"]
    for term in ("joint_pos", "joint_vel"):
        assert getattr(policy, term).params["asset_cfg"].joint_names == gear_cfg.ARM_JOINT_NAMES
    # the robot is fixed at the origin, so the example's env-frame shaft pose is the base-frame pose
    assert cfg.scene.robot.spawn.fix_root_link
    assert cfg.scene.robot.init_state.pos == (0.0, 0.0, 0.0)
    assert cfg.scene.stand is None
    # the right arm runs the impedance law with the gear task's torque margins; the other joints hold still
    actuators = cfg.scene.robot.actuators
    assert actuators["right_arm_impedance_3"].joint_effort_limit == pytest.approx(31.4)
    assert not any(name.startswith("arm_") for name in actuators)
    assert "right_gripper" in actuators
    # the grasp and the terminations use the same offsets
    grasp = cfg.events.set_robot_to_grasp_pose.params
    assert cfg.terminations.gear_dropped.params["gear_offsets_grasp"] == grasp["gear_offsets_grasp"]
    assert cfg.terminations.gear_dropped.params["grasp_rot_offset"] == list(grasp["grasp_rot_offset"])
    assert not hasattr(cfg.scene, "table")
    assert cfg.scene.factory_gear_base.init_state.pos == gear_cfg.GEAR_BASE_POSITION


@pytest.mark.unit
@pytest.mark.parametrize("task", [TASK, "Rby1Lab-GearAssembly-RBY1-A-CoreLaw"])
def test_dropping_or_tilting_the_gear_never_pays(task):
    """Ending early costs more than staying at the reset distance for the whole episode."""
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    term = cfg.rewards.termination_penalty
    assert set(term.params["term_keys"]) == {"gear_dropped", "gear_orientation_exceeded"}
    penalty = -term.weight * cfg.sim.dt * cfg.decimation  # the reward manager scales by the step interval
    assert penalty == pytest.approx(gear_cfg.TERMINATION_PENALTY)
    keypoint_weight = -cfg.rewards.end_effector_gear_keypoint_tracking.weight
    worst_remaining_loss = keypoint_weight * 0.09 * cfg.episode_length_s  # keypoint distance at reset ~0.09 m
    assert penalty > worst_remaining_loss
