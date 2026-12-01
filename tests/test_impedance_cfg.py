# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The impedance deploy configuration models the joint impedance controller; the position one is unchanged."""

import sys
from pathlib import Path

import numpy as np
import pytest

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import rby1_lab.tasks  # noqa: F401
from rby1_lab.assets.robots import RBY1_M_HIGH_PD_CFG, rby1_impedance_arm_actuators
from rby1_lab.tasks.reach.config.rby1.deploy_env_cfg import IMPEDANCE_TORQUE_LIMIT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "workspace"))


def _load(task_id):
    return load_cfg_from_registry(task_id, "env_cfg_entry_point")


@pytest.mark.unit
def test_position_deploy_env_is_unchanged():
    cfg = _load("Rby1Lab-Deploy-Reach-RBY1-M")
    action = cfg.actions.arm_action
    assert action.controller == "position"
    assert action.generator == "approximate"
    assert action.cutoff_frequency == 5.0
    assert action.cutoff_frequency_scale_range == (0.8, 1.25)
    assert action.command_delay_range is None
    assert action.gravity_error_scale_range is None
    assert action.bias_torque_limits is None
    assert not action.feedforward_velocity
    assert set(cfg.scene.robot.actuators) == set(RBY1_M_HIGH_PD_CFG.actuators)
    for name, actuator in RBY1_M_HIGH_PD_CFG.actuators.items():
        assert cfg.scene.robot.actuators[name].stiffness == actuator.stiffness
        assert cfg.scene.robot.actuators[name].damping == actuator.damping


@pytest.mark.unit
def test_impedance_deploy_env_models_the_impedance_controller():
    cfg = _load("Rby1Lab-Deploy-Reach-RBY1-M-Impedance")
    action = cfg.actions.arm_action
    action.validate_controller()
    assert action.controller == "impedance"
    assert action.generator == "exact"
    assert action.cutoff_frequency is None and action.cutoff_frequency_scale_range is None
    assert action.command_stiffness == (900.0, 900.0, 900.0, 500.0, 500.0, 500.0, 1000.0)
    assert action.command_damping_ratio == 1.0
    assert action.command_torque_limit == (70.0, 70.0, 70.0, 40.0, 15.0, 15.0, 20.0)
    assert action.command_delay_range[1] < 2.0 / action.stream_rate
    assert len(action.bias_torque_limits) == 7 and action.gravity_error_scale_range == (0.0, 0.15)
    # same generator limits as the position task
    position = _load("Rby1Lab-Deploy-Reach-RBY1-M").actions.arm_action
    for field in ("velocity_limit", "acceleration_limit", "minimum_time", "max_target_lead", "scale"):
        assert getattr(action, field) == getattr(position, field)

    actuators = cfg.scene.robot.actuators
    right = {name: a for name, a in actuators.items() if name.startswith("right_arm_impedance")}
    expressions = sorted(expr for a in right.values() for expr in a.joint_names_expr)
    assert expressions == sorted(
        ["right_arm_0", "right_arm_1", "right_arm_2", "right_arm_3", "right_arm_[4-5]", "right_arm_6"]
    )
    # realized stiffness is above the commanded one; the effort limit leaves room for gravity
    assert actuators["right_arm_impedance_0"].stiffness > 900.0
    assert actuators["right_arm_impedance_3"].joint_effort_limit < 40.0
    # the left arm and the torso keep the position servo
    assert actuators["left_arm_shoulder"].stiffness == RBY1_M_HIGH_PD_CFG.actuators["arm_shoulder"].stiffness
    assert actuators["left_arm_shoulder"].joint_names_expr == ["left_arm_[0-2]"]
    assert actuators["torso_lower"].stiffness == RBY1_M_HIGH_PD_CFG.actuators["torso_lower"].stiffness
    assert not any(name.startswith("arm_") for name in actuators)


@pytest.mark.unit
def test_impedance_controller_settings_are_validated():
    cfg = _load("Rby1Lab-Deploy-Reach-RBY1-M-Impedance").actions.arm_action
    from isaaclab.utils import replace

    with pytest.raises(ValueError, match="filter"):
        replace(cfg, cutoff_frequency=5.0).validate_controller()
    with pytest.raises(ValueError, match="command_stiffness"):
        replace(cfg, command_stiffness=None).validate_controller()
    with pytest.raises(ValueError, match="two stream periods"):
        replace(cfg, command_delay_range=(0.0, 0.03)).validate_controller()


@pytest.mark.unit
def test_reach_effort_limits_follow_the_gravity_rule():
    """The Reach impedance arm's effort limits are the commanded torque limit minus the largest gravity torque over
    the reach bank, within a documented gap.

    The constants come from the URDF masses before 2026-11-27. With the shipped measured-mass URDF the rule gives up
    to 2.5 N*m less (right_arm_1: 41.5 against 44.0; ``tools/workspace/gravity_caps.py`` prints every joint). The
    tolerance documents that gap while the constants are kept for the trained Reach checkpoints; tighten it to
    0.5 N*m when re-derived constants are adopted.
    """
    from gravity_caps import (
        ASSET_DIR,
        DEFAULT_POSES,
        configured_limits,
        derived_effort_limits,
        load_poses,
        max_gravity_torques,
    )

    model, joint_names, joint_positions, fixed = load_poses(DEFAULT_POSES)
    gravity = max_gravity_torques(ASSET_DIR / "urdf" / f"rby1_{model}_v1.2.urdf", joint_names, joint_positions, fixed)
    derived = derived_effort_limits(IMPEDANCE_TORQUE_LIMIT, gravity)
    actuators = rby1_impedance_arm_actuators("right")
    groups = ("0", "1", "2", "3", "45", "45", "6")
    configured = np.array([actuators[f"right_arm_impedance_{group}"].joint_effort_limit for group in groups])
    gap = np.abs(configured - derived)
    assert gap.max() <= 3.0, dict(zip(joint_names, gap.round(2), strict=True))
    np.testing.assert_array_equal(configured_limits("reach", joint_names)[1], configured)
