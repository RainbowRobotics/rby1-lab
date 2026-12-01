# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The impedance deploy configuration models the joint impedance controller; the position one is unchanged."""

import pytest

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import rby1_lab.tasks  # noqa: F401
from rby1_lab.assets.robots import RBY1_M_HIGH_PD_CFG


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
