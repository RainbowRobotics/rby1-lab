# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The RUNBOOK's dance upload, policy-bundle and run-analysis paragraphs name the files, keys and values the code has.

Lab suite only, like ``test_docs.py``: the runtime suite also runs on a robot's UPC, where a documentation edit must
not fail it. Nothing here connects to a robot or needs the robot SDK.
"""

import ast
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = PROJECT_ROOT / "deploy"
RUNBOOK = DEPLOY_DIR / "RUNBOOK.md"
RUNTIME_PACKAGE = "rby1_reach_runtime"
V15_BUNDLE = DEPLOY_DIR / "bundles" / "dance_upload_63-77_crisp_v15"

DANCE_SECTION = "## 댄스 "
UPLOAD_CHECK = "`python3 run_dance.py --help`"
NEW_RUNTIME_MODULES = ("stop_signals", "dance_command_law")
"""Runtime modules added after the runtime the robots ran on 2026-11-24: an upload of changed files only needs them."""
DANCE_TOOLS = ("analyze_dance_run.py", "check_motion_clearance.py", "make_playback_bundle.py")
"""The dance tools of ``deploy/tools``; the others belong to Reach."""
ANALYSIS_PARAGRAPHS = ("요약과 재생용 모션 추출", "**정책 번들과 런타임")
"""First lines of the run-analysis paragraphs and of the paragraph after them."""

# Blocks the robot SDK, as on a machine without it, and prints the runtime modules '--help' loaded.
_HELP_PROBE = """
import importlib.abc, json, runpy, sys

class NoSdk(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "rby1_sdk" or name.startswith("rby1_sdk."):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return None

sys.meta_path.insert(0, NoSdk())
sys.path.insert(0, sys.argv[1])
sys.argv = ["run_dance.py", "--help"]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as stop:
    code = stop.code
print(json.dumps({"exit": code, "modules": sorted(m for m in sys.modules if m.startswith("rby1_reach_runtime."))}))
"""


def dance_section() -> str:
    """The dance section of the RUNBOOK, up to the next second-level heading."""
    lines = RUNBOOK.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(DANCE_SECTION))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end])


def paragraphs(text: str, first: str, after: str) -> str:
    """Lines of ``text`` from the one that starts with ``first`` up to the one that starts with ``after``, excluded."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(first))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith(after))
    return "\n".join(lines[start:end])


def runtime_imports(path: Path) -> set[str]:
    """Runtime modules ``path`` imports at run time (``from rby1_reach_runtime.X`` or ``from .X``), without the ones
    imported only for type checking."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    type_only = {
        id(node)
        for guard in ast.walk(tree)
        if isinstance(guard, ast.If) and "TYPE_CHECKING" in ast.unparse(guard.test)
        for node in ast.walk(guard)
    }
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or id(node) in type_only or node.module is None:
            continue
        if node.level == 1:
            found.add(node.module.split(".")[0])
        elif node.module.startswith(f"{RUNTIME_PACKAGE}."):
            found.add(node.module.split(".")[1])
    return found


def dance_runtime_modules() -> set[str]:
    """Every runtime module that ``run_dance.py`` and the dance tools need, transitively."""
    entries = [DEPLOY_DIR / "run_dance.py", *(DEPLOY_DIR / "tools" / name for name in DANCE_TOOLS)]
    pending = set().union(*(runtime_imports(path) for path in entries))
    needed = set()
    while pending:
        module = pending.pop()
        needed.add(module)
        pending |= runtime_imports(DEPLOY_DIR / RUNTIME_PACKAGE / f"{module}.py") - needed
    return needed


def test_upload_check_loads_every_runtime_module_a_dance_needs():
    # the RUNBOOK's check after an upload of changed files: '--help' fails on any missing module, without the SDK
    result = subprocess.run(
        [sys.executable, "-B", "-c", _HELP_PROBE, str(DEPLOY_DIR)],
        cwd=DEPLOY_DIR,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    probe = json.loads(result.stdout.strip().splitlines()[-1])
    assert probe["exit"] == 0
    loaded = {name.split(".")[1] for name in probe["modules"]}
    needed = dance_runtime_modules()
    assert needed <= loaded, f"'run_dance.py --help' does not load {sorted(needed - loaded)}"
    # the paragraph with the check, not the whole section: later paragraphs name the same files for other reasons
    upload = next((text for text in dance_section().split("\n\n") if UPLOAD_CHECK in text), None)
    assert upload is not None, f"the dance section must give the upload check {UPLOAD_CHECK}"
    for module in NEW_RUNTIME_MODULES:
        assert module in needed, f"{module} is no longer a dance module; update NEW_RUNTIME_MODULES and the RUNBOOK"
        assert f"`{RUNTIME_PACKAGE}/{module}.py`" in upload, f"the upload note must name {module}.py"


def test_base_velocity_paragraph_matches_the_runtime(monkeypatch):
    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    law = importlib.import_module(f"{RUNTIME_PACKAGE}.dance_command_law")
    contract = importlib.import_module(f"{RUNTIME_PACKAGE}.dance_contract")
    section = dance_section()
    assert "`policy.observation.base_velocity_source`" in section
    # every source the contract knows is named; the one control feeds is also what the loader reads a bundle without
    # the key as (v15, exported before the key)
    for source in contract.BASE_VELOCITY_SOURCES:
        assert f"`{source}`" in section, f"the dance section must name the base velocity source {source}"
    before_the_key = contract.load_dance_contract(V15_BUNDLE)
    assert "base_velocity_source" not in before_the_key.raw["policy"]["observation"], "use a bundle without the key"
    assert before_the_key.policy.base_velocity_source == law.RUNTIME_BASE_VELOCITY_SOURCE
    # the run.json key the record paragraph names is the one the session writes under "bundle"
    assert "`bundle.base_velocity_source`" in section
    tree = ast.parse((DEPLOY_DIR / RUNTIME_PACKAGE / "dance_session.py").read_text(encoding="utf-8"))
    bundle_keys = {
        key.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for name, value in zip(node.keys, node.values, strict=True)
        if isinstance(name, ast.Constant) and name.value == "bundle" and isinstance(value, ast.Dict)
        for key in value.keys
        if isinstance(key, ast.Constant)
    }
    assert "base_velocity_source" in bundle_keys


def test_limits_file_recipe_matches_the_tools():
    text = paragraphs(dance_section(), *ANALYSIS_PARAGRAPHS)
    writer = "tools/dance/write_limits_file.py"
    assert (PROJECT_ROOT / writer).is_file()
    written = re.findall(rf"{re.escape(writer)} (\S+\.json)", text)
    read = re.findall(r"--limits-from (\S+\.json)", text)
    assert written and read and set(written) == set(read), "the RUNBOOK must read the limits file it writes"
    # every summary key the analysis paragraphs name is one the tool writes
    source = (DEPLOY_DIR / "tools" / "analyze_dance_run.py").read_text(encoding="utf-8")
    literals = {node.value for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Constant)}
    keys = {key for key in re.findall(r"`([a-z][a-z0-9_]*)`", text) if "_" in key}
    assert {"limits_from", "peak_torque_over_gear_rating", "peak_current_over_limit"} <= keys
    assert keys - literals == set(), f"the analysis paragraphs name keys the tool does not write: {keys - literals}"


def test_run_dance_examples_use_its_options_and_mark_the_owner_run():
    path = DEPLOY_DIR / "run_dance.py"
    source = path.read_text(encoding="utf-8")
    docstring = ast.get_docstring(ast.parse(source))
    defined = set(re.findall(r"add_argument\(\s*\"(--[a-z0-9-]+)\"", source)) | {"--help"}
    named = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", docstring))
    assert named - defined == set(), f"run_dance.py's docstring names options it lacks: {sorted(named - defined)}"
    # customer runs go up to 0.9x (owner decision 2026-12-01): the 1x example with music is the owner's run, said in
    # the comment block right above it
    lines = docstring.splitlines()
    audio = next(i for i, line in enumerate(lines) if "--audio " in line and not line.lstrip().startswith("#"))
    command = next(i for i in range(audio, -1, -1) if lines[i].lstrip().startswith("python3 run_dance.py"))
    comment = []
    for line in reversed(lines[:command]):
        if not line.lstrip().startswith("#"):
            break
        comment.append(line)
    assert "owner only" in " ".join(comment), "the --audio example must be marked as the owner's run"
