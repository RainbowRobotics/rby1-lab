# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The operator documents say what the code does: stop codes, defaults, options and record columns of the dance.

These tests live in the lab suite, not in ``deploy/tests``: the runtime suite also runs on a robot's UPC, where a
documentation edit must not fail it. The runtime is imported from ``deploy/`` without the robot SDK. Table cells are
compared as exact option strings (``--max-state-age 0.1``), so no unit or Korean text is parsed.
"""

import ast
import importlib
import os
import re
from pathlib import Path
from unittest import mock

import pytest

pytestmark = pytest.mark.unit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = PROJECT_ROOT / "deploy"
RUNBOOK = DEPLOY_DIR / "RUNBOOK.md"
PIPELINE = PROJECT_ROOT / "docs" / "dance_pipeline.md"

DANCE_SECTION = "## 댄스 "
STOP_CODE_HEADING = "### 댄스 정지 코드"

THRESHOLD_ROWS = {
    "max_state_age": "stale_state",
    "max_loop_delay": "loop_delay",
    "max_schedule_slip": "loop_delay",
    "joint_speed_factor": "joint_speed",
    "max_tracking_error": "tracking",
    "min_link_distance": "self_collision",
    "max_start_posture_error": "posture",
    "stage_half_size": "stage",
    "max_base_position_error": "base_tracking",
    "max_base_yaw_error": "base_tracking",
}
"""Row of the dance stop table that documents each ``DanceSafetyConfig`` threshold."""
NOT_A_STOP = {"joint_limit_factor"}
"""``DanceSafetyConfig`` fields that clamp targets instead of stopping the dance."""
SCHEDULE_SLIP_DEFAULT = "max(0.1 s, 2 × `--max-loop-delay`)"

OPTION_SOURCES = (
    DEPLOY_DIR / "run_dance.py",
    DEPLOY_DIR / "tools" / "check_motion_clearance.py",
    DEPLOY_DIR / "tools" / "analyze_dance_run.py",
    DEPLOY_DIR / "tools" / "make_playback_bundle.py",
    PROJECT_ROOT / "tools" / "dance" / "retarget_dance.py",
)
"""Programs whose options the dance section may name (the retargeter for the motion's ``--min-distance``)."""


@pytest.fixture()
def runtime(monkeypatch):
    """The dance runtime modules, imported from ``deploy/`` as the robot's UPC runs them."""
    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    # run_dance sets thread-count variables at import; they must not leak into later tests' subprocesses
    with mock.patch.dict(os.environ):
        run_dance = importlib.import_module("run_dance")
    session = importlib.import_module("rby1_reach_runtime.dance_session")
    return run_dance, session


def section(text: str, heading: str) -> str:
    """Text from the line that starts with ``heading`` to the next heading of the same or a higher level."""
    level = len(heading) - len(heading.lstrip("#"))
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    end = next(
        (
            i
            for i in range(start + 1, len(lines))
            if lines[i].startswith("#") and len(lines[i]) - len(lines[i].lstrip("#")) <= level
        ),
        len(lines),
    )
    return "\n".join(lines[start:end])


def stop_table() -> dict[str, str]:
    """Rows of the dance stop table by code: the whole row text."""
    rows = {}
    for line in section(RUNBOOK.read_text(encoding="utf-8"), STOP_CODE_HEADING).splitlines():
        match = re.match(r"\| `(\w+)` \|", line)
        if match:
            assert match.group(1) not in rows, f"stop code {match.group(1)} has two rows"
            rows[match.group(1)] = line
    return rows


def raised_stop_codes() -> set[str]:
    """First argument of every ``SafetyViolation(...)`` in the dance runtime modules."""
    codes = set()
    for path in sorted((DEPLOY_DIR / "rby1_reach_runtime").glob("dance_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "SafetyViolation":
                code = node.args[0] if node.args else None
                assert isinstance(code, ast.Constant) and isinstance(code.value, str), (
                    f"{path.name}:{node.lineno}: a stop code that is not a literal; update this test and the RUNBOOK"
                )
                codes.add(code.value)
    return codes


def defined_options() -> set[str]:
    names = {"--help"}  # argparse adds it to every program
    for path in OPTION_SOURCES:
        names.update(re.findall(r"add_argument\(\s*\"(--[a-z0-9-]+)\"", path.read_text(encoding="utf-8")))
    return names


def test_dance_stop_table_lists_the_codes_the_runtime_raises():
    raised, documented = raised_stop_codes(), set(stop_table())
    assert raised - documented == set(), f"RUNBOOK '{STOP_CODE_HEADING}' lacks rows for {sorted(raised - documented)}"
    assert documented - raised == set(), f"RUNBOOK '{STOP_CODE_HEADING}' has rows the runtime never raises"


def test_dance_stop_table_names_every_threshold_with_its_default(runtime):
    run_dance, session = runtime
    config = session.DanceSafetyConfig()
    fields = set(vars(config)) - NOT_A_STOP
    assert fields == set(THRESHOLD_ROWS), "a new dance threshold needs its row in the RUNBOOK stop table"
    options = {action.dest: action for action in run_dance.build_parser()._actions}
    rows = stop_table()
    for name, code in THRESHOLD_ROWS.items():
        default = getattr(config, name)
        assert options[name].default == default, f"run_dance --{name} does not default to DanceSafetyConfig"
        flag = "--" + name.replace("_", "-")
        if default is None:
            expected = f"`{flag}`"
        elif isinstance(default, tuple):
            expected = f"`{flag} {' '.join(str(value) for value in default)}`"
        else:
            expected = f"`{flag} {default}`"
        assert expected in rows[code], f"row {code} must name {expected}"


def test_documented_schedule_slip_default_is_the_runtimes(runtime):
    _, session = runtime
    assert SCHEDULE_SLIP_DEFAULT in stop_table()["loop_delay"], f"row loop_delay must give {SCHEDULE_SLIP_DEFAULT}"
    for loop_delay in (0.01, 0.05, 0.2, 1.0):
        config = session.DanceSafetyConfig(max_loop_delay=loop_delay)
        assert config.schedule_slip_limit() == pytest.approx(max(0.1, 2.0 * loop_delay))
    # the LAN recipe of the RUNBOOK
    assert session.DanceSafetyConfig(max_loop_delay=0.2).schedule_slip_limit() == pytest.approx(0.4)
    assert "`--max-loop-delay 0.2`(슬립 한계 0.4 s)" in stop_table()["loop_delay"]


def test_dance_section_names_only_existing_options():
    defined = defined_options()
    text = section(RUNBOOK.read_text(encoding="utf-8"), DANCE_SECTION)
    named = set()
    for line in text.splitlines():
        if "docker run" not in line:  # the simulator container's own options
            named.update(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", line))
    assert named, "the dance section names no option"
    assert named - defined == set(), f"the dance section names options no dance program has: {sorted(named - defined)}"


def steps_csv_bullet() -> str:
    """The ``steps.csv`` bullet of the dance record paragraph, up to the next bullet."""
    lines = section(RUNBOOK.read_text(encoding="utf-8"), DANCE_SECTION).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("- `steps.csv`"))
    end = next(i for i in range(start + 1, len(lines)) if not lines[i].startswith("  "))
    return "\n".join(lines[start:end])


def test_dance_record_columns_are_documented(runtime):
    _, session = runtime
    log = session.DanceLog(Path("unused"), 1, ("j",), action_size=1)
    documented = steps_csv_bullet()
    exact = set(session.DanceLog.SCALARS) | set(session.DanceLog.TIMING)
    for column in log.columns:
        name = column if column in exact else column[: column.rfind("_") + 1] + "*"
        assert f"`{name}`" in documented, f"steps.csv column {column} is not in the RUNBOOK dance record paragraph"


def test_dance_outcomes_are_documented():
    source = (DEPLOY_DIR / "rby1_reach_runtime" / "dance_session.py").read_text(encoding="utf-8")
    outcomes = set(re.findall(r"outcome, reason(?:, failure)? = \"(\w+)\"", source))
    assert outcomes == {"completed", "stopped", "declined", "interrupted", "error"}
    documented = section(RUNBOOK.read_text(encoding="utf-8"), DANCE_SECTION)
    for outcome in outcomes:
        assert f"`{outcome}`" in documented, f"outcome {outcome} is not in the RUNBOOK dance section"


def test_evaluation_and_export_name_the_motion():
    # without the override the scripts use the task's default motion, not the one the checkpoint learned
    override = "env.commands.motion.motion_file="
    rows = [line for line in PIPELINE.read_text(encoding="utf-8").splitlines() if re.match(r"\| (8|9)\. ", line)]
    assert len(rows) == 2 and all(override in row for row in rows)
    for script in ("evaluate_dance.py", "export_dance_policy.py"):
        docstring = ast.get_docstring(ast.parse((PROJECT_ROOT / "scripts" / script).read_text(encoding="utf-8")))
        assert override in docstring and "test_groove_stance.npz" in docstring, script
