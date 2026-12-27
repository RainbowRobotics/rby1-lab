#!/usr/bin/env python3
# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Make a dance bundle without a policy, for the playback stage, from a motion file.

The default control settings are those of the rby1_lab dance task (``tasks/dance/config/rby1/dance_env_cfg.py``);
the lab test ``test_playback_tool_matches_the_dance_task`` in ``tests/test_dance_constants.py`` keeps the two in step.
A bundle exported from a trained policy has the same values per joint name, but in its own joint order and with its
interpolation flags; ``--control-from`` copies such a (Model M) bundle's control block, so that a playback sends
exactly what that policy's runs send.

The bundle is built in ``<output>.staging`` and checked there with the runtime's loader, which refuses a motion the
runtime would refuse; only then does it replace ``<output>``, by renaming. ``--overwrite`` replaces only an empty
directory or an exact playback bundle (no policy, no files besides ``contract.json`` and the ones it lists), so a
policy bundle or an added file is never deleted. On any refusal the tool prints one ``error:`` line, exits 1 and has
changed nothing.

The summary of a written bundle has a ``feasibility:`` line, the motion's verdict against the robot's joint ranges,
speeds and torques, with its warnings (torque margin, ZMP support, the runtime's clamped range, no core limits)
(:func:`feasibility_line`, from ``tools/dance/motion_feasibility.py`` of the rby1_lab tree, which needs Pinocchio).
A deploy directory installed alone (UPC) prints ``not computed`` there and how to get the verdict; the verdict never
stops the bundle.

.. code-block:: bash

    python3 tools/make_playback_bundle.py --motion ../src/rby1_lab/assets/data/motions/test_groove.npz \
        --output bundles/dance_test_groove_playback
    # the control block of a policy bundle
    python3 tools/make_playback_bundle.py --motion bundles/dance_upload_63-77_crisp_v15/motion.npz \
        --output bundles/dance_upload_63-77_crisp_v15_playback --control-from bundles/dance_upload_63-77_crisp_v15
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import time
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

DEPLOY_DIR = Path(__file__).resolve().parents[1]
# only when missing: a caller that put deploy/ on the path (the lab tests) takes it off again, a second entry would stay
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from rby1_reach_runtime.contract import ContractError  # noqa: E402
from rby1_reach_runtime.dance_contract import (  # noqa: E402
    LEGACY_ROBOT_MODEL_VERSION,
    DanceContract,
    hardware_version,
    load_dance_contract,
    motion_hardware_version,
)

JOINT_NAMES = (
    *(f"torso_{i}" for i in range(6)),
    *(f"right_arm_{i}" for i in range(7)),
    *(f"left_arm_{i}" for i in range(7)),
    "head_0",
    "head_1",
)
PLAYBACK_TASKS = {"v1.2": "Rby1Lab-Dance-RBY1-M", "v1.3": "Rby1Lab-Dance-RBY1-M-v1.3"}
"""The dance task of each hardware version, named in the contract of its playback bundles (the default control
settings are the same for both: their URDFs command the same joints at the same speeds)."""

READY = {
    "torso_1": 0.1, "torso_2": -0.2, "torso_3": 0.1,
    "right_arm_0": 0.2, "right_arm_1": -0.2, "right_arm_3": -1.0, "right_arm_5": 0.7,
    "left_arm_0": 0.2, "left_arm_1": 0.2, "left_arm_3": -1.0, "left_arm_5": 0.7,
}  # fmt: skip
URDF_VELOCITY_LIMIT = {
    r"torso_[0-2]": 2.0944,
    r"torso_[3-5]": 3.1416,
    r".*_arm_[0-3]": 3.1416,
    r".*_arm_[4-5]": 6.2832,
    r".*_arm_6": 2.0944,
    r"head_[0-1]": 3.14,
}
VELOCITY_LIMIT = {
    r"torso_[0-2]": 1.9,
    r"torso_[3-5]": 2.8,
    r".*_arm_[0-3]": 3.1416,
    r".*_arm_[4-5]": 6.2832,
    r".*_arm_6": 2.0944,
    r"head_[0-1]": 2.8,
}
"""Command velocity limits [rad/s], as the training environment sends them: the URDF limits for the arms, 0.9 times
them for torso and head."""
ACCELERATION_LIMIT = {r"torso_.*": 20.0, r".*_arm_.*": 80.0, r"head_.*": 80.0}
ACCELERATION_GROUPS = ("torso", "arm", "head")
"""Names of the :data:`ACCELERATION_LIMIT` groups, in its order: the order of ``--acceleration`` and of the
retargeter's ``--acceleration``."""
JOINT_ACCELERATION_LIMIT = {r".*_arm_3": 60.0}
"""Joints the training environment commands below their group's limit [rad/s^2] (since 2026-12-09; the retargeter's
default keeps to it too). ``--acceleration`` sets whole groups and leaves these out."""

MOTION_FILE = "motion.npz"
LIMIT_TOLERANCE = 1e-3
"""Relative excess over a limit that is still reported as within it: motion files are float32, and a retargeted
reference reaches its limits exactly."""


class BundleError(Exception):
    """A refusal of the tool; nothing on disk was changed."""


def joint_value(table: dict[str, float], name: str) -> float:
    """The value of the first pattern of ``table`` that matches the whole joint name."""
    for pattern, value in table.items():
        if re.fullmatch(pattern, name):
            return value
    raise KeyError(f"no entry for joint {name}")


def per_joint(table: dict[str, float], names: Sequence[str] = JOINT_NAMES) -> list[float]:
    return [joint_value(table, name) for name in names]


def acceleration_group(name: str) -> int | None:
    """Index in :data:`ACCELERATION_GROUPS` of the group the joint belongs to; None for a joint of no group."""
    return next((i for i, pattern in enumerate(ACCELERATION_LIMIT) if re.fullmatch(pattern, name)), None)


def acceleration_table(acceleration: Sequence[float]) -> dict[str, float]:
    """:data:`ACCELERATION_LIMIT` with the (torso, arm, head) values of ``acceleration`` [rad/s^2]."""
    return dict(zip(ACCELERATION_LIMIT, (float(value) for value in acceleration), strict=True))


def control_block(acceleration: Sequence[float] | None = None) -> dict:
    """Control settings of the dance task; ``acceleration`` (torso, arm, head) [rad/s^2] overrides the default,
    every joint of a group then taking the group's value."""
    # the per-joint entries first: joint_value takes the first pattern that matches
    table = (
        {**JOINT_ACCELERATION_LIMIT, **ACCELERATION_LIMIT} if acceleration is None else acceleration_table(acceleration)
    )
    return {
        "rate": 100.0,
        "decision_rate": 10.0,
        "joint_names": list(JOINT_NAMES),
        "default_joint_position": [READY.get(name, 0.0) for name in JOINT_NAMES],
        "velocity_limit": per_joint(VELOCITY_LIMIT),
        "urdf_velocity_limit": per_joint(URDF_VELOCITY_LIMIT),
        "acceleration_limit": per_joint(table),
        "minimum_time": 0.05,
        "cutoff_frequency": 10.0,
        "control_hold_time": 1.0,
        "max_target_lead": 0.5,
        "se2": {
            "velocity_limit": [1.5, 1.5, 6.0],
            "wheel_speed_limit": 180.0 * 2.0 * 3.141592653589793 / 60.0,
            "wheel_radius": 0.076,
            "mecanum_lever": 0.49,
            "acceleration_limit": [4.0, 4.0, 12.0],
            "minimum_time": 0.02,
            "hold_time": 0.3,
        },
    }


def copied_control(source: DanceContract, acceleration: Sequence[float] | None = None) -> dict:
    """The control block of another bundle; ``acceleration`` (torso, arm, head) replaces its limits by joint name,
    since that bundle may list its joints in another order."""
    control = copy.deepcopy(source.raw["control"])
    if acceleration is not None:
        try:
            control["acceleration_limit"] = per_joint(acceleration_table(acceleration), control["joint_names"])
        except KeyError as error:
            raise BundleError(f"--acceleration cannot be applied to {source.directory}: {error.args[0]}") from error
    return control


def motion_file_hardware_version(motion: Path) -> str:
    """Hardware version the motion file names in its metadata, v1.2 for one that names none (every motion from before
    the retargeter wrote it). A file that cannot be read counts as naming none: the runtime's loader, which checks the
    finished bundle, says what is wrong with it."""
    try:
        with np.load(motion, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"])) if "metadata" in data.files else {}
    except (OSError, EOFError, KeyError, TypeError, ValueError, zipfile.BadZipFile):
        return LEGACY_ROBOT_MODEL_VERSION
    return motion_hardware_version(metadata) or LEGACY_ROBOT_MODEL_VERSION


def sibling(output: Path, suffix: str) -> Path:
    return output.with_name(output.name + suffix)


def check_replaceable(output: Path) -> None:
    """Refuse an existing ``output`` that is not an empty directory or an exact playback bundle."""
    if output.is_symlink():
        raise BundleError(f"{output} is a symbolic link; --overwrite replaces only a directory")
    if not output.is_dir():
        raise BundleError(f"{output} is not a directory")
    present = sorted(path.name for path in output.iterdir())
    if not present:
        return
    contract_path = output / "contract.json"
    if not contract_path.is_file():
        raise BundleError(f"{output} is not a playback bundle: it has no contract.json but {present}")
    try:
        raw = json.loads(contract_path.read_bytes())
    except (OSError, ValueError) as error:
        raise BundleError(f"{output} is not a playback bundle: cannot read contract.json ({error})") from error
    if not isinstance(raw, dict) or raw.get("schema_version") != 4:
        raise BundleError(f"{output} is not a playback bundle: contract.json is not a schema 4 dance contract")
    if raw.get("policy") is not None:
        raise BundleError(f"{output} holds a policy; --overwrite replaces only a playback bundle")
    listed = raw.get("sha256")
    if not isinstance(listed, dict):
        raise BundleError(f"{output} is not a playback bundle: contract.json has no sha256 object")
    extra = [name for name in present if name != "contract.json" and name not in listed]
    if extra:
        raise BundleError(f"{output} holds files its contract does not list: {extra}; move them away first")


def own_motion_source(motion: Path, output: Path) -> str | None:
    """``motion.source`` of the bundle at ``output`` when ``motion`` is that bundle's own motion file: a remade
    bundle keeps naming where its motion came from, not the bundle it was remade from."""
    own = output / MOTION_FILE
    if not output.is_dir() or not own.is_file() or not os.path.samefile(motion, own):
        return None
    section = json.loads((output / "contract.json").read_bytes()).get("motion")
    source = section.get("source") if isinstance(section, dict) else None
    return source if isinstance(source, str) else None


def remove_new_directories(directories: Sequence[Path]) -> None:
    """Remove the directories this run created, nearest first; one that is not empty stays, with its parents."""
    for directory in directories:
        try:
            directory.rmdir()
        except OSError:
            return


def build_bundle(
    motion: str | Path,
    output: str | Path,
    acceleration: Sequence[float] | None = None,
    control_from: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Write the playback bundle of ``motion`` to ``output`` and return its directory.

    ``acceleration`` (torso, arm, head) [rad/s^2] replaces the acceleration limits; ``control_from`` names a dance
    bundle whose control block is copied (and recorded as ``control_source``) instead of the dance task's settings.
    Raises :class:`BundleError`, with nothing on disk changed, when the motion is not a file, ``output`` exists
    without ``overwrite`` or is not replaceable (:func:`check_replaceable`), an earlier run left its work
    directories, ``control_from`` does not load, is not a Model M bundle or is one for another hardware version than
    the motion's, or the runtime's loader refuses the new bundle.

    The bundle is for the hardware version the motion names in its metadata (``robot.model_version``; v1.2 for a
    motion that names none), and the runtime runs it only on a robot of that version.
    """
    motion = Path(motion)
    # absolute and normalised, links not resolved: '.' gets a name, and a link to a bundle stays a link
    output = Path(os.path.abspath(output))
    if not motion.is_file():
        raise BundleError(f"the motion {motion} is not a file")
    if not output.name:
        raise BundleError(f"--output {output} names no directory")
    if output.exists() or output.is_symlink():
        if not overwrite:
            raise BundleError(f"{output} exists; pass --overwrite to replace it")
        check_replaceable(output)
    staging, previous = sibling(output, ".staging"), sibling(output, ".previous")
    for leftover in (staging, previous):
        if leftover.exists() or leftover.is_symlink():
            raise BundleError(f"{leftover} is left by an earlier run; check and remove it")
    version = motion_file_hardware_version(motion)
    source = None
    if control_from is None:
        control = control_block(acceleration)
    else:
        try:
            source = load_dance_contract(control_from)
        except ContractError as error:
            raise BundleError(f"--control-from {control_from} is not a bundle the runtime loads: {error}") from error
        # the joint names are the same on both models, so the loader could not tell another model's limits apart
        if source.robot_model != "m":
            raise BundleError(
                f"--control-from {control_from} is a bundle of robot model {source.robot_model!r};"
                " this tool writes Model M ('m') bundles"
            )
        if hardware_version(source.robot_model_version) != hardware_version(version):
            raise BundleError(
                f"--control-from {control_from} is a bundle for hardware {source.robot_model_version}, the motion"
                f" {motion} was made for {version}"
            )
        control = copied_control(source, acceleration)
    contract = {
        "schema_version": 4,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "task": f"{PLAYBACK_TASKS.get(version, PLAYBACK_TASKS[LEGACY_ROBOT_MODEL_VERSION])} (playback)",
        "robot": {"model": "m", "model_version": version},
        "motion": {"file": MOTION_FILE, "source": own_motion_source(motion, output) or str(motion)},
        "control": control,
    }
    if source is not None:
        contract["control_source"] = {"bundle": str(control_from), "contract_sha256": source.sha256}
        if acceleration is not None:
            contract["control_source"]["acceleration"] = [float(value) for value in acceleration]
    contract["policy"] = None

    new_directories = [parent for parent in staging.parents if not parent.exists()]
    try:
        staging.parent.mkdir(parents=True, exist_ok=True)
        staging.mkdir()
    except OSError as error:
        remove_new_directories(new_directories)
        if isinstance(error, FileExistsError):
            # made by another run since the check above: its work, not this run's to remove
            raise BundleError(f"{staging} was made by another run meanwhile; check and remove it") from error
        raise BundleError(f"cannot write {staging}: {error}") from error
    try:
        shutil.copyfile(motion, staging / MOTION_FILE)
        contract["sha256"] = {MOTION_FILE: hashlib.sha256((staging / MOTION_FILE).read_bytes()).hexdigest()}
        (staging / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
        load_dance_contract(staging)
    except BaseException as error:
        # an interrupted run too: a staging directory left behind would refuse every later run
        shutil.rmtree(staging, ignore_errors=True)
        remove_new_directories(new_directories)
        if isinstance(error, ContractError):
            raise BundleError(f"the runtime would refuse the bundle: {error}") from error
        if isinstance(error, OSError):
            raise BundleError(f"cannot write {staging}: {error}") from error
        raise
    try:
        swap(staging, output, previous)
    except BundleError:
        remove_new_directories(new_directories)
        raise
    return output


def swap(staging: Path, output: Path, previous: Path) -> None:
    """Put ``staging`` in place of ``output`` by renaming, the old ``output`` aside until the new one is in place."""
    moved = False
    try:
        if output.exists():
            output.rename(previous)
            moved = True
        staging.rename(output)
    except OSError as error:
        if moved:
            try:
                previous.rename(output)
            except OSError as restore_error:
                # an OSError, not a BundleError: something did change
                raise OSError(
                    f"cannot replace {output} ({error}) nor put it back ({restore_error}): the old bundle is in"
                    f" {previous}, the new one in {staging}"
                ) from error
        shutil.rmtree(staging, ignore_errors=True)
        raise BundleError(f"cannot replace {output}: {error}") from error
    if moved:
        try:
            shutil.rmtree(previous)
        except OSError as error:
            # the new bundle is in place; the next run refuses to start until the old one is gone
            print(f"warning: the old bundle stays in {previous} ({error}); remove it by hand")


def retargeted_acceleration(metadata: object) -> tuple[float, ...] | None:
    """(torso, arm, head) acceleration limits [rad/s^2] the motion was retargeted with, from its metadata.

    The retargeter stores its arguments as text: ``'[20.0, 80.0, 80.0]'``, in older motions ``'(20.0, 40.0, 40.0)'``.
    The runtime's loader accepts any JSON as metadata, so anything else reads as unknown.
    """
    if not isinstance(metadata, dict):
        return None
    args = metadata.get("args")
    value = args.get("acceleration") if isinstance(args, dict) else None
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            return None
    if not isinstance(value, (list, tuple)) or len(value) != len(ACCELERATION_GROUPS):
        return None
    if not all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
        return None
    return tuple(float(item) for item in value)


def retargeted_joint_acceleration(metadata: object, names: Sequence[str]) -> list[float | None] | None:
    """Acceleration limit [rad/s^2] each of ``names`` was retargeted with (None for a joint of no group), from the
    motion's metadata; None if it does not say.

    ``joint_acceleration_limit`` (per joint, since 2026-12-14) where the motion has it. Else the group values
    (:func:`retargeted_acceleration`) with the ``PATTERN=VALUE`` entries of ``args.joint_acceleration`` over them, as
    the retargeter applied them (crisp_v7 and crisp_v8; text like ``"['.*_arm_3=60']"``).
    """
    groups = retargeted_acceleration(metadata)
    if groups is None:
        return None
    stored = metadata.get("joint_acceleration_limit")
    if isinstance(stored, dict) and all(isinstance(stored.get(name), (int, float)) for name in names):
        return [float(stored[name]) for name in names]
    limits = [None if (group := acceleration_group(name)) is None else groups[group] for name in names]
    entries = metadata["args"].get("joint_acceleration")
    if isinstance(entries, str):
        try:
            entries = ast.literal_eval(entries)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            return None
    for entry in entries if isinstance(entries, (list, tuple)) else ():
        pattern, _, value = str(entry).rpartition("=")
        try:
            matched = [i for i, name in enumerate(names) if re.fullmatch(pattern, name)]
            number = float(value)
        except (re.error, ValueError):
            return None
        for i in matched:
            limits[i] = number
    return limits


def grouped_acceleration(names: Sequence[str], limits: Sequence[float | None]) -> list[list[float]]:
    """The distinct per-joint limits [rad/s^2] in each of :data:`ACCELERATION_GROUPS`."""
    grouped: list[set[float]] = [set() for _ in ACCELERATION_GROUPS]
    for name, limit in zip(names, limits, strict=True):
        group = acceleration_group(name)
        if group is not None and limit is not None:
            grouped[group].add(limit)
    return [sorted(values) for values in grouped]


def sent_acceleration(contract: DanceContract) -> list[list[float]]:
    """The distinct acceleration limits [rad/s^2] the bundle sends in each of :data:`ACCELERATION_GROUPS`."""
    return grouped_acceleration(contract.joint_names, contract.acceleration_limit.tolist())


def format_groups(groups: Sequence[Sequence[float]]) -> str:
    """``(20.0, 80.0, 80.0)``: one value per group, ``low-high`` for a group with several, ``-`` for an empty one."""

    def one(values: Sequence[float]) -> str:
        if not values:
            return "-"
        low, high = min(values), max(values)
        return repr(low) if low == high else f"{low!r}-{high!r}"

    return "(" + ", ".join(one(values) for values in groups) + ")"


def acceleration_mismatch(contract: DanceContract) -> str | None:
    """A warning when the bundle sends other acceleration limits than the motion was retargeted with: the robot's
    trajectory generator then shapes the reference differently from what the retargeting checked."""
    names = contract.joint_names
    retargeted = retargeted_joint_acceleration(contract.motion.metadata, names)
    if retargeted is None:
        return None
    pairs = zip(retargeted, contract.acceleration_limit.tolist(), strict=True)
    if all(made is None or abs(sent - made) <= 1e-6 * max(1.0, abs(made)) for made, sent in pairs):
        return None
    return (
        f"warning: the motion was retargeted with acceleration limits ({', '.join(ACCELERATION_GROUPS)})"
        f" {format_groups(grouped_acceleration(names, retargeted))} rad/s^2;"
        f" the bundle sends {format_groups(sent_acceleration(contract))}"
    )


def peak_ratio(values: np.ndarray, limits: np.ndarray) -> tuple[float, int, float]:
    """Largest ``|value| / limit`` over the frames, the column it is in and the value there."""
    # a two-frame motion has no second difference
    peaks = np.abs(values).max(axis=0, initial=0.0)
    ratios = peaks / limits
    column = int(np.argmax(ratios))
    return float(ratios[column]), column, float(peaks[column])


def feasibility_line(motion_file: Path) -> str:
    """The motion's verdict against the robot's limits (``tools/dance/motion_feasibility.py`` of the rby1_lab tree),
    or why it was not computed: that tool needs Pinocchio, which a deploy directory installed alone (UPC) lacks."""
    import importlib.util

    tool = DEPLOY_DIR.parent / "tools" / "dance" / "motion_feasibility.py"
    advice = "run tools/dance/motion_feasibility.py on the motion in the rby1_lab environment"
    if not tool.is_file():
        return f"  feasibility: not computed (no {tool}); {advice}"
    path = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location("motion_feasibility", tool)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except ImportError as error:
        return f"  feasibility: not computed ({error}); {advice}"
    except Exception as error:  # noqa: BLE001 - a broken Pinocchio or NumPy build; the rest of the summary must show
        return f"  feasibility: not computed ({type(error).__name__}: {error}); {advice}"
    finally:
        # the dance tools put their directory on the path to import each other; this process imports by its own
        sys.path[:] = path
    try:
        with _quiet_stderr_fd():
            result = module.recheck(motion_file)
    except Exception as error:  # noqa: BLE001 - the bundle is written; the rest of its summary must still show
        return f"  feasibility: not computed ({type(error).__name__}: {error}); {advice}"
    verdict = module.verdict_summary(result["feasibility"]["verdict"])
    # a path from where the user runs this tool (usually deploy/), so the hint runs as printed
    details = f"{os.path.relpath(tool)} {motion_file}"
    return f"  feasibility: {verdict} (torque margin {result['margin']:g}; details: {details})"


@contextlib.contextmanager
def _quiet_stderr_fd():
    """Send what native code writes to file descriptor 2 to /dev/null for the block. Pinocchio's URDF parser (urdfdom)
    prints an 'Error:' line for each capsule collision it does not know, over a hundred for the RB-Y1; the model does
    not use the collisions, and after a bundle that was written those lines read as a failure. Errors that matter
    reach the caller as exceptions."""
    sys.stderr.flush()
    saved = os.dup(2)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 2)
            try:
                yield
            finally:
                sys.stderr.flush()
                os.dup2(saved, 2)
    finally:
        os.close(saved)


def summary_lines(contract: DanceContract) -> list[str]:
    """What the bundle plays, with which control block, and how close its motion comes to the limits it sends;
    ``warning:`` lines last."""
    motion, raw = contract.motion, contract.raw
    origin = "the dance task's settings"
    control_source = raw.get("control_source")
    if isinstance(control_source, dict):
        digest = str(control_source.get("contract_sha256"))[:12]
        origin = f"copied from {control_source.get('bundle')} (contract.json sha256 {digest})"
    lines = [
        f"wrote {contract.directory}",
        f"  motion: {motion.duration:.2f} s at {motion.fps:g} Hz, from {raw['motion'].get('source')}",
        f"  control: {origin}; acceleration limits ({', '.join(ACCELERATION_GROUPS)})"
        f" {format_groups(sent_acceleration(contract))} rad/s^2",
    ]
    # Per-step second differences of the positions: a playback streams positions only, and the robot's generator
    # follows each step's change. A central difference would halve a one-step jump and read zero for frame-to-frame
    # chatter, which a recorded run's export (velocities differentiated from positions) carries.
    acceleration = np.diff(motion.joint_pos, n=2, axis=0) / motion.dt**2
    checks = (
        ("joint speed", motion.joint_vel, contract.velocity_limit, contract.joint_names, "velocity_limit"),
        ("joint acceleration", acceleration, contract.acceleration_limit, contract.joint_names, "acceleration_limit"),
        ("base speed", motion.base_vel_b, contract.se2_velocity_limit, ("vx", "vy", "wz"), "se2 velocity_limit"),
    )
    warnings = []
    for label, values, limits, columns, limit_name in checks:
        ratio, column, peak = peak_ratio(values, limits)
        lines.append(
            f"  {label}: peak {ratio:.2f} x {limit_name} at {columns[column]} ({peak:.4g} of {limits[column]:g})"
        )
        if ratio > 1.0 + LIMIT_TOLERANCE:
            warnings.append(
                f"warning: the motion's {label} is {ratio:.2f} x the bundle's {limit_name} at {columns[column]};"
                " the robot's generator holds the command to the limit there and follows the reference late"
            )
    lines.append(feasibility_line(contract.path(contract.motion_file)))
    mismatch = acceleration_mismatch(contract)
    if mismatch is not None:
        warnings.append(mismatch)
    return lines + warnings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace --output if it is an empty directory or a playback bundle (no policy, no unlisted files).",
    )
    parser.add_argument(
        "--acceleration",
        type=float,
        nargs=3,
        default=None,
        metavar=("TORSO", "ARM", "HEAD"),
        help="Joint acceleration limits sent with every command [rad/s^2]; must match the motion's retargeting.",
    )
    parser.add_argument(
        "--control-from",
        type=Path,
        default=None,
        metavar="BUNDLE",
        help="Copy the control block of this Model M dance bundle (e.g. the policy bundle of the same motion)"
        " instead of the dance task's settings; --acceleration still replaces its acceleration limits.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        output = build_bundle(args.motion, args.output, args.acceleration, args.control_from, args.overwrite)
    except BundleError as error:
        print(f"error: {error}; nothing changed", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    try:
        summary = summary_lines(load_dance_contract(output))
    except Exception as error:
        # the bundle is in place: exit 1 would claim that nothing changed
        summary = [f"wrote {output}", f"warning: cannot summarise it ({type(error).__name__}: {error})"]
    print("\n".join(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
