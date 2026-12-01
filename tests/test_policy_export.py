# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The checks a policy export must pass before it writes a bundle, and the ONNX file it writes."""

import contextlib
import hashlib
import importlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rby1_lab.policy_export import (
    ACTION_TOLERANCE,
    OBSERVATION_TOLERANCE,
    max_abs_error,
    require_parity,
    require_runtime_rates,
    write_onnx,
)

V15_PARITY = {
    "numpy_action_max_error": 2.98e-7,
    "onnxruntime_action_max_error": 3.76e-7,
    "observation_max_error": 1.91e-6,
}
"""The parity of the deployed bundle ``dance_upload_63-77_crisp_v15``."""


@pytest.mark.unit
def test_parity_gate_passes_small_errors():
    require_parity(V15_PARITY)
    require_parity(V15_PARITY | {"target_interpolation": "smooth"})


@pytest.mark.unit
def test_parity_gate_rejects_an_onnx_error():
    with pytest.raises(RuntimeError, match="onnxruntime_action_max_error 0.01") as error:
        require_parity(V15_PARITY | {"onnxruntime_action_max_error": 1e-2})
    assert "numpy" not in str(error.value)


@pytest.mark.unit
def test_parity_gate_rejects_an_observation_error_at_its_own_tolerance():
    require_parity(V15_PARITY | {"observation_max_error": OBSERVATION_TOLERANCE})
    with pytest.raises(RuntimeError, match="observation_max_error"):
        require_parity(V15_PARITY | {"observation_max_error": 2.0 * OBSERVATION_TOLERANCE})
    with pytest.raises(RuntimeError, match="numpy_action_max_error"):
        require_parity(V15_PARITY | {"numpy_action_max_error": 2.0 * ACTION_TOLERANCE})


@pytest.mark.unit
def test_nan_in_a_later_row_reaches_the_gate():
    predicted = np.array([[0.1], [np.nan], [0.2]])
    # the reduction before took Python's max over rows, which drops a NaN that is not first
    assert max(float(np.abs(row).max()) for row in predicted) == 0.2
    error = max_abs_error(predicted, np.zeros_like(predicted))
    assert np.isnan(error)
    with pytest.raises(RuntimeError, match="nan"):
        require_parity(V15_PARITY | {"numpy_action_max_error": error})


@pytest.mark.unit
def test_a_missing_or_empty_comparison_fails():
    assert np.isnan(max_abs_error(np.zeros((0, 25)), np.zeros((0, 25))))
    # a backend that returned (1, A) rows would otherwise be compared with every row of the trace
    with pytest.raises(ValueError, match="shapes"):
        max_abs_error(np.zeros((3, 1, 25)), np.zeros((3, 25)))
    with pytest.raises(RuntimeError, match="observation_max_error"):
        require_parity({"numpy_action_max_error": 0.0})
    with pytest.raises(RuntimeError, match="backend action errors"):
        require_parity({"observation_max_error": 0.0})


@pytest.mark.unit
def test_onnx_file_reproduces_the_network(tmp_path):
    onnxruntime = pytest.importorskip("onnxruntime")
    rng = np.random.default_rng(3)
    sizes = (110, 64, 32, 25)
    weights = [rng.normal(0.0, 0.3, (n_out, n_in)).astype(np.float32) for n_in, n_out in itertools.pairwise(sizes)]
    biases = [rng.normal(0.0, 0.1, n_out).astype(np.float32) for n_out in sizes[1:]]
    write_onnx(tmp_path / "policy.onnx", weights, biases)
    session = onnxruntime.InferenceSession(str(tmp_path / "policy.onnx"), providers=["CPUExecutionProvider"])
    for observation in rng.normal(0.0, 1.0, (5, 1, sizes[0])).astype(np.float32):
        layer = observation.astype(np.float64)
        for i, (weight, bias) in enumerate(zip(weights, biases, strict=True)):
            layer = layer @ weight.T + bias
            if i < len(weights) - 1:
                layer = np.where(layer > 0.0, layer, np.expm1(layer))
        (action,) = session.run(None, {"observation": observation})
        np.testing.assert_allclose(action, layer, atol=1e-5)


@pytest.mark.unit
def test_runtime_rates_are_checked_on_both_sides():
    require_runtime_rates(0.1, 100.0, 100.0)
    require_runtime_rates(25 * 0.004, 100.0, 100.0)
    for step_dt in (0.05, 0.2, float("nan")):
        with pytest.raises(RuntimeError, match="lead_time and max_state_age"):
            require_runtime_rates(step_dt, 100.0, 100.0)
    with pytest.raises(RuntimeError, match="joints at 100 Hz and the base at 50 Hz"):
        require_runtime_rates(0.1, 100.0, 50.0)


# -- the trace's commands against the runtime's command law

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEPLOY_DIR = PROJECT_DIR / "deploy"
GOLDEN = DEPLOY_DIR / "tests" / "data" / "dance_commands_golden.npz"
"""The runtime's own commands in five fake runs (``deploy/tests/test_dance_golden.py``)."""
TEST_MOTION = PROJECT_DIR / "src" / "rby1_lab" / "assets" / "data" / "motions" / "test_groove.npz"
OFFSETS = [0.0, 0.1, 0.2, 0.5]


@pytest.fixture
def export_script(monkeypatch):
    """``scripts/export_dance_policy.py`` loaded without Kit, for its functions; ``main`` is not run."""
    pytest.importorskip("isaaclab_rl.rsl_rl")
    # the launcher's two functions only: the rest of the package stays importable for the task modules
    app = importlib.import_module("isaaclab.app")
    monkeypatch.setattr(app, "add_launcher_args", lambda parser: parser.add_argument("--device", default=None))
    monkeypatch.setattr(app, "launch_simulation", lambda env_cfg, args: contextlib.nullcontext())
    monkeypatch.setattr(sys, "argv", ["export_dance_policy.py", "--checkpoint", "model.pt"])
    # the exporter puts deploy/ on the path when it is loaded
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(
        "_export_dance_commands", PROJECT_DIR / "scripts" / "export_dance_policy.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _policy_bundle(directory: Path, interpolation: str, actions=None):
    """The bundle of the runtime's golden runs: the playback tool's control block on the test motion with the policy
    section of ``deploy/tests/test_dance.py:policy_bundle``, streaming with ``interpolation``; loaded by the runtime.
    With ``actions``, a dance task's action configuration, its stream rate, scales, target lead and base limits are
    the task's, as the export writes them."""
    from rby1_reach_runtime.dance_contract import load_dance_contract

    spec = importlib.util.spec_from_file_location(
        "_make_playback_bundle", DEPLOY_DIR / "tools" / "make_playback_bundle.py"
    )
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    control = tool.control_block()
    control["target_interpolation"] = interpolation
    control["se2"]["reference_interpolation"] = interpolation
    joint_scale, base_scale = 0.25, [0.3, 0.3, 0.5]
    if actions is not None:
        joint_scale, base_scale = actions.joints.scale, list(actions.base.scale)
        control["rate"] = actions.joints.stream_rate
        control["max_target_lead"] = actions.joints.max_target_lead
        control["se2"].update(
            velocity_limit=list(actions.base.velocity_limit),
            wheel_speed_limit=actions.base.wheel_speed_limit,
            wheel_radius=actions.base.wheel_radius,
            mecanum_lever=actions.base.mecanum_lever,
        )
    joints = len(control["joint_names"])
    terms = [
        {"name": "phase", "size": 3},
        {"name": "reference_joints", "size": joints * len(OFFSETS)},
        {"name": "base_pose_error", "size": 4},
        {"name": "base_velocity", "size": 3},
        {"name": "reference_base_velocity", "size": 3 * len(OFFSETS)},
        {"name": "actions", "size": joints + 3},
    ]
    directory.mkdir()
    (directory / "motion.npz").write_bytes(TEST_MOTION.read_bytes())
    contract = {
        "schema_version": 4,
        "created": "2026-12-02T00:00:00",
        "task": "Rby1Lab-Dance-RBY1-M",
        "robot": {"model": "m"},
        "motion": {"file": "motion.npz", "source": "test_groove.npz"},
        "control": control,
        "policy": {
            "files": {},
            "observation": {"terms": terms, "reference_offsets": OFFSETS},
            "action": {"joint_scale": joint_scale, "base_scale": base_scale},
        },
        "sha256": {"motion.npz": hashlib.sha256((directory / "motion.npz").read_bytes()).hexdigest()},
    }
    (directory / "contract.json").write_text(json.dumps(contract))
    return load_dance_contract(directory)


def _columns(record: np.ndarray, columns: list[str], names) -> np.ndarray:
    return record[:, [columns.index(name) for name in names]]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("case", "interpolation", "speed"), [("control_hold", "hold", 1.0), ("control_smooth_half", "smooth", 0.5)]
)
def test_command_law_reproduces_the_runtimes_golden_record(export_script, tmp_path, case, interpolation, speed):
    """The export's copy of the command law sends what ``DanceSession`` sent, step by step: the record's actions and
    measured joints in, its joint targets and base commands out (default 1 s correction ramp, as the runs had)."""
    contract = _policy_bundle(tmp_path / "bundle", interpolation)
    with np.load(GOLDEN) as data:
        columns, record = [str(column) for column in data["columns"]], data[case]
    names, every = contract.joint_names, export_script.decision_every(contract)
    steps = np.arange(len(record))
    actions = _columns(record, columns, [f"action_{i}" for i in range(len(names) + 3)])[::every]
    commands = export_script.runtime_commands(
        contract,
        actions,
        steps,
        _columns(record, columns, [f"q_{name}" for name in names]),
        speed=speed,
        policy_ramp_time=1.0,
    )
    np.testing.assert_allclose(record[:, columns.index("motion_time")], steps / contract.rate * speed, atol=1e-6)
    # the test motion stays inside 95 % of the robot's ranges, so the runtime's range clip (its model's) is idle here;
    # the record keeps seven significant digits (test_dance_golden.py's tolerance)
    targets = _columns(record, columns, [f"target_{name}" for name in names])
    np.testing.assert_allclose(commands["joint_stream_target"], targets, rtol=0.0, atol=1e-5)
    se2 = _columns(record, columns, ["se2_vx", "se2_vy", "se2_wz"])
    np.testing.assert_allclose(commands["se2_command"], se2, rtol=0.0, atol=1e-5)
    # the corrections are there: the law is checked with them, not only the reference
    assert np.abs(actions).max() > 0.05
    if interpolation == "hold":
        # held for the decision: the decision's target is what is sent
        np.testing.assert_allclose(commands["joint_target"], targets, rtol=0.0, atol=1e-5)


def _law_trace(export_script, contract, decisions: int, rng) -> dict[str, np.ndarray]:
    """A trace whose commands follow the runtime's law, in the float32 the export stores; from rest at time 0."""
    n, every = len(contract.joint_names), export_script.decision_every(contract)
    actions = rng.normal(0.0, 0.3, (decisions, n + 3))
    positions = np.stack(
        [contract.motion.sample(contract.motion.joint_pos, k * 0.1 + 0.09) for k in range(decisions)]
    ) + rng.normal(0.0, 0.3, (decisions, n))
    commands = export_script.runtime_commands(
        contract, actions, np.arange(decisions) * every + every - 1, positions, lower=-2.0, upper=2.0
    )
    trace = {key: value.astype(np.float32) for key, value in commands.items()}
    trace.update(
        action=actions.astype(np.float32),
        joint_stream_position=positions.astype(np.float32),
        time=(np.arange(decisions, dtype=np.float32) + 1.0) * np.float32(0.1),
    )
    return trace


@pytest.mark.unit
def test_command_parity_passes_the_law_and_names_the_command_that_leaves_it(export_script, tmp_path):
    contract = _policy_bundle(tmp_path / "bundle", "smooth")
    trace = _law_trace(export_script, contract, 30, np.random.default_rng(0))
    errors = export_script.runtime_command_errors(trace, contract, -2.0, 2.0, 30)
    assert set(errors) == {"joint_target_max_error", "joint_stream_target_max_error", "se2_command_max_error"}
    # float32 storage only
    assert max(errors.values()) < 1e-6
    export_script.require_command_parity(errors)

    # the older simulation law sent each decision's last command 2 ms late and computed it for then: 0.092 s into the
    # decision at 0.92 of the correction's step
    n = len(contract.joint_names)
    motion, scale = contract.motion, contract.policy.joint_scale
    late = trace["joint_stream_target"].astype(np.float64)
    for k in range(1, 30):
        previous, new = scale * trace["action"][k - 1, :n], scale * trace["action"][k, :n]
        target = motion.sample(motion.joint_pos, k * 0.1 + 0.1 + 0.092) + previous + 0.92 * (new - previous)
        position = trace["joint_stream_position"][k]
        late[k] = np.clip(np.clip(target, -2.0, 2.0), position - 0.5, position + 0.5)
    errors = export_script.runtime_command_errors(trace | {"joint_stream_target": late}, contract, -2.0, 2.0, 30)
    assert errors["joint_stream_target_max_error"] > 10 * export_script.COMMAND_TOLERANCE
    with pytest.raises(RuntimeError, match=r"joint_stream_target_max_error 0\.0\d+"):
        export_script.require_command_parity(errors)

    # a NaN in a later row of the base commands
    broken = trace["se2_command"].copy()
    broken[17, 2] = np.nan
    errors = export_script.runtime_command_errors(trace | {"se2_command": broken}, contract, -2.0, 2.0, 30)
    with pytest.raises(RuntimeError, match="se2_command_max_error nan"):
        export_script.require_command_parity(errors)
    # rows past the ones compared do not count (the row an episode ended in holds the reset's commands)
    export_script.require_command_parity(
        export_script.runtime_command_errors(trace | {"se2_command": broken}, contract, -2.0, 2.0, 17)
    )
    # nothing compared proves nothing
    with pytest.raises(RuntimeError, match="nan"):
        export_script.require_command_parity(export_script.runtime_command_errors(trace, contract, -2.0, 2.0, 0))
    with pytest.raises(ValueError, match="decisions of the actions"):
        export_script.runtime_commands(contract, trace["action"][:2], np.array([20]), np.zeros((1, n)))


@pytest.mark.unit
def test_last_send_step_is_the_physics_step_of_the_decisions_last_command(export_script):
    # 250 Hz physics, 100 Hz stream: the tenth command of a decision is due 0.09 s in and goes out on step 23 (0.092 s)
    assert {export_script.last_send_step(k, 25, 1.0 / 250.0, 100.0) for k in range(200)} == {23}
    # 500 Hz physics: on step 45, at 0.09 s exactly
    assert {export_script.last_send_step(k, 50, 1.0 / 500.0, 100.0) for k in range(200)} == {45}
    # 9.6 commands a decision (24 steps of 4 ms): the step moves with the decision
    assert [export_script.last_send_step(k, 24, 1.0 / 250.0, 100.0) for k in range(6)] == [23, 21, 22, 23, 22, 23]


def _older_simulation_fraction(send, decision_send, step_dt, stream_rate):
    """The fraction the dance terms took before they computed each command for its nominal time: that of the time of
    the physics step sending the command, the first at or after its time (0.92 for a decision's tenth command on 250 Hz
    physics). The sample time follows the fraction, so this is the older law whole."""
    from test_reference_generator import PHYSICS_DT

    def sending_step(index):
        return torch.ceil(index.double() / (stream_rate * PHYSICS_DT) - 1e-9)

    elapsed = (sending_step(send) - sending_step(decision_send)) * PHYSICS_DT
    return torch.clamp(elapsed / step_dt, 0.0, 1.0).float()


def _record_dance_trace(export_script, actions: np.ndarray, limits: torch.Tensor, offset: torch.Tensor, *, end=False):
    """The commands the export records from the dance task's own terms, run in the environment's order.

    Per decision, as ``main`` and ``ManagerBasedRLEnv.step`` do it: the motion command for the decision, the recorder's
    ``before_step``, the actions processed once, then on each physics step the joints moved (``offset`` from the
    reference) and the terms applied, then the recorder's ``after_step``. With ``end`` the terms are reset in the last
    decision, as a termination resets them before the export reads the commands.
    """
    from test_reference_generator import DECIMATION, PHYSICS_DT, begin_decision, dance_terms_without_physics

    rig = dance_terms_without_physics(limits)
    recorder = export_script.CommandRecorder(rig.joints, rig.base, rig.command, DECIMATION, PHYSICS_DT)
    motion, n = rig.command.motion, len(rig.joints.joint_names)
    trace = {key: [] for key in ("action", *export_script.CommandRecorder.KEYS)}
    for k, action in enumerate(actions):
        begin_decision(rig.command, k)
        recorder.before_step(trace)
        trace["action"].append(action)
        row = torch.tensor(action, dtype=torch.float32).unsqueeze(0)
        rig.joints.process_actions(row[:, :n])
        rig.base.process_actions(row[:, n:])
        for i in range(DECIMATION):
            now = torch.tensor([(k * DECIMATION + i) * PHYSICS_DT])
            rig.asset.data.joint_pos.torch[0, 3:] = motion.sample(motion.joint_pos, now)[0] + offset
            rig.joints.apply_actions()
            rig.base.apply_actions()
        if end and k == len(actions) - 1:
            rig.joints.reset()
            rig.base.reset()
        recorder.after_step(trace, k)
    recorder.check_sampling(len(trace["action"]))
    return rig, {key: np.asarray(value, dtype=np.float32) for key, value in trace.items()}


@pytest.mark.unit
def test_command_parity_checks_what_the_export_records_from_the_dance_terms(export_script, tmp_path, monkeypatch):
    """The export's recorder and command gate on the dance task's own terms against the runtime's command law.

    The rows line up with the runtime's steps (the time read before the step, the joints of each decision's last send,
    the terms' stream clock from the trace's start) with the range and lead clips acting; the older simulation law
    fails the gate; the row of an episode that ended is left out, and a trace with no row left is refused.
    """
    from test_reference_generator import DANCE_JOINTS

    from rby1_lab.tasks.dance.config.rby1.dance_env_cfg import RBY1MDanceEnvCfg

    contract = _policy_bundle(tmp_path / "bundle", "smooth", RBY1MDanceEnvCfg().actions)
    assert list(contract.joint_names) == DANCE_JOINTS
    n, decisions = len(DANCE_JOINTS), 8
    # right_arm_1's range ends half way through its swing over the trace: the range clip acts
    swing = contract.motion.joint_pos[: round((decisions + 1) * 0.1 * contract.motion.fps) + 1, 7]
    limits = torch.tensor([[-10.0, 10.0]] * n)
    limits[7, 1] = 0.5 * float(swing.min() + swing.max())
    # the robot 0.6 rad off the reference on every third joint: the lead clip acts there
    offset = torch.tensor(np.where(np.arange(n) % 3 == 0, 0.6, 0.05) * np.where(np.arange(n) % 2 == 0, 1.0, -1.0))
    actions = np.random.default_rng(1).normal(0.0, 0.3, (decisions, n + 3)).astype(np.float32)

    rig, trace = _record_dance_trace(export_script, actions, limits, offset.float())
    errors = export_script.trace_command_errors(trace, contract, rig.joints, ended=False)
    assert max(errors.values()) < 1e-5, errors
    export_script.require_command_parity(errors)
    streamed, measured = trace["joint_stream_target"], trace["joint_stream_position"]
    assert np.isclose(streamed[:, 7], limits[7, 1].item(), rtol=0.0, atol=1e-6).any()
    assert np.isclose(np.abs(streamed - measured), 0.5, rtol=0.0, atol=1e-5).any()

    # the row the episode ended in holds the reset's commands: left out, the rest passes
    rig, ended = _record_dance_trace(export_script, actions, limits, offset.float(), end=True)
    export_script.require_command_parity(export_script.trace_command_errors(ended, contract, rig.joints, ended=True))
    with pytest.raises(RuntimeError, match="joint_stream_target_max_error"):
        export_script.require_command_parity(
            export_script.trace_command_errors(ended, contract, rig.joints, ended=False)
        )
    first = {key: value[:1] for key, value in ended.items()}
    with pytest.raises(RuntimeError, match="ended in its first decision"):
        export_script.trace_command_errors(first, contract, rig.joints, ended=True)

    # the older law, 2 ms of reference and 2 % of the correction's step off on each decision's last command
    monkeypatch.setattr("rby1_lab.tasks.dance.mdp.actions.stream_fraction", _older_simulation_fraction)
    rig, older = _record_dance_trace(export_script, actions, limits, offset.float())
    errors = export_script.trace_command_errors(older, contract, rig.joints, ended=False)
    assert errors["joint_target_max_error"] < 1e-5
    sent_late = (errors["joint_stream_target_max_error"], errors["se2_command_max_error"])
    assert min(sent_late) > 10 * export_script.COMMAND_TOLERANCE
    with pytest.raises(RuntimeError, match="joint_stream_target_max_error .*se2_command_max_error"):
        export_script.require_command_parity(errors)
