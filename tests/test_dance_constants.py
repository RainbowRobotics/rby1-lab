# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Values the dance task and the robot runtime keep apart and must agree on.

The runtime is installed on the robot's UPC on its own, so it keeps its own literals; these tests tie them to the
task's. The runtime is imported from ``deploy/`` without the robot SDK.
"""

from pathlib import Path

import pytest

from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import RBY1MDanceEnvCfg

DEPLOY_DIR = Path(__file__).resolve().parents[1] / "deploy"


@pytest.mark.unit
def test_runtime_base_stops_match_the_training_terminations(monkeypatch):
    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    from rby1_reach_runtime.dance_session import DanceSafetyConfig

    # a robot run stops where a training episode ends: a stricter stop ends runs the policy would recover from,
    # a looser one lets the base go where the policy was never trained
    termination = RBY1MDanceEnvCfg().terminations.base_pose_error.params
    safety = DanceSafetyConfig()
    assert safety.max_base_position_error == termination["max_position_error"]
    assert safety.max_base_yaw_error == termination["max_yaw_error"]
