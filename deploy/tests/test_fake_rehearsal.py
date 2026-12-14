# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""``tools/fake_rehearsal.py``: the runs it makes of a playback bundle and its exit codes.

The rehearsal itself needs rby1-sdk and the repository's robot descriptions (the fake robot's kinematics) and is
skipped without them, as in a deploy directory copied alone to a UPC.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

DEPLOY_DIR = Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("fake_rehearsal", DEPLOY_DIR / "tools/fake_rehearsal.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


tool = _tool()


def test_playback_bundle_is_rehearsed_as_a_dry_run_and_a_playback(dance_bundle, dance_dynamics, tmp_path, capfd):
    # dance_dynamics: skips without rby1-sdk or the repository's robot descriptions. capfd, not capsys: the session
    # arms faulthandler on sys.stderr, which needs a real file descriptor
    assert tool.main([str(dance_bundle), "--log-dir", str(tmp_path)]) == 0
    printed = capfd.readouterr().out
    assert "playback only" in printed and "policy trace parity" not in printed
    assert "model M dry-run  1x: completed" in printed and "model M playback 1x: completed" in printed
    assert "control" not in printed and printed.rstrip().endswith("2 of 2 runs completed")
    # the runs are the runtime's own sessions: each leaves its log
    assert len(list(tmp_path.rglob("steps.csv"))) == 2


def test_a_folder_without_the_robot_descriptions_cannot_be_rehearsed(dance_bundle, tmp_path, capsys):
    pytest.importorskip("rby1_sdk")
    assert tool.main([str(dance_bundle), "--urdf-dir", str(tmp_path)]) == 2
    assert "has no rby1_m_v1.2.urdf, rby1_a_v1.2.urdf (--urdf-dir)" in capsys.readouterr().out


def test_a_bundle_the_runtime_refuses_cannot_be_rehearsed(tmp_path, capsys):
    assert tool.main([str(tmp_path)]) == 2
    printed = capsys.readouterr().out
    assert "error: cannot rehearse" in printed and "ContractError" in printed
