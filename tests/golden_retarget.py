# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Regression goldens of the dance retargeter (``tools/dance/retarget_dance.py``) and the synthetic dancer.

The goldens hold the retargeter's output for fixed inputs, written once from a known code state; a later change that
is not meant to move the output must reproduce every array bit for bit:

* G1: the 63-75 clip with the crisp_v6 arguments and the IK's torque limit on (``--torque-limit``, the default until
  2026-12-01);
* G2: the same with ``--no-torque-limit``;
* G3: the synthetic dancer of :func:`dancer_keypoints` with the default arguments of then, the IK's torque limit on
  (``--torque-limit``), run from the keypoint file stored next to the goldens (``G3_keypoints.npz``), so a change of
  the fixture is not taken for a change of the retargeter;
* G4: the turning 63-75_rot clip with ``--base-yaw follow --hand-frame joint --torque-limit``: the base-yaw follow
  path on real data and the only golden whose keypoints carry joint rotations (the synthetic dancer has none).

Every golden also runs with :data:`LEGACY_ARGUMENTS`, the switches that restore the defaults the goldens were made
with where a later package changed them.

Each golden is the motion file the retargeter writes, plus the float64 joint positions and base pose it was written
from (``joint_pos_f64``, ``base_pose_f64``): the motion file keeps float32 only.

.. code-block:: bash

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tests/golden_retarget.py write   # once, from the reference code
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tests/golden_retarget.py check   # after a change: exit code 1 if moved
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tools" / "dance"))

import retarget_dance  # noqa: E402

GOLDEN_DIR = PROJECT_ROOT / "tests" / "data" / "retarget_golden"
KEYPOINT_DIR = PROJECT_ROOT / "tools" / "dance" / "gemx" / "keypoints"
CLIP_63_75 = KEYPOINT_DIR / "upload_T_F-B7fyTlc_63-75.npz"
CLIP_63_75_ROT = KEYPOINT_DIR / "upload_T_F-B7fyTlc_63-75_rot.npz"
SYNTHETIC_KEYPOINTS = "G3_keypoints.npz"
"""File name of the synthetic dancer's keypoints in the golden directory."""
CRISP_V6_ARGUMENTS = (
    "--hip-roll-cost",
    "20",
    "--chest-roll-source",
    "pelvis",
    "--chest-roll-cost",
    "5",
    "--chest-roll-gain",
    "-2.0",
)
"""The arguments of upload_63-77_crisp_v6.npz that differ from the defaults (its metadata ``args``)."""

LEGACY_ARGUMENTS = (
    "--range-margin-fraction",
    "0",
    "--no-com-wheels",
    "--arm-frame",
    "heading",
    "--no-torque-shaping",
    "--joint-acceleration",
    ".*_arm_3=80",
)
"""Switches that restore the defaults the goldens were made with, where a later package changed them (retarget-6:
the joint range margin, 0.05 rad on every joint; retarget-2: the arm segments in the dancer's heading frame, the
default up to crisp_v6; torque shaping: the IK's motion as it is; 2026-12-09: arm_3 at the arms' 80 rad/s^2, where the
commanded limit is 60 since) or the owner may change them (retarget-5:
--com-wheels, off until the owner decides). The torque limit inside the IK, on by default until the shaping stage
came, is set by each golden: G2 runs without it."""

GOLDENS = {
    "G1": (CLIP_63_75, (*CRISP_V6_ARGUMENTS, "--torque-limit", *LEGACY_ARGUMENTS)),
    "G2": (CLIP_63_75, (*CRISP_V6_ARGUMENTS, "--no-torque-limit", *LEGACY_ARGUMENTS)),
    "G3": (None, ("--torque-limit", *LEGACY_ARGUMENTS)),
    "G4": (CLIP_63_75_ROT, ("--base-yaw", "follow", "--hand-frame", "joint", "--torque-limit", *LEGACY_ARGUMENTS)),
}
"""Golden name -> (keypoint file, None for the stored synthetic dancer; arguments besides --keypoints/--output).

A package that changes a default adds the switch that restores it to :data:`LEGACY_ARGUMENTS`; the synthetic run R0 of
the tests reads G3's arguments from here.
"""

VOLATILE_METADATA = frozenset({"keypoints", "args.keypoints", "args.output"})
"""Metadata entries that name where the files were, not what the retargeter computed (dotted paths)."""

FILE_NAME_METADATA = frozenset({"args.urdf", "torque_limit.gear_ratings_urdf"})
"""Metadata entries that hold an absolute path inside the checkout: compared by file name only, so a worktree or a
moved checkout passes (a change of the file's content moves the arrays)."""

SWING_FREQUENCY = 0.7
"""Arm swing of the synthetic dancer [Hz]: slow enough for the default acceleration limits, fast enough to move."""

_BODY = {
    # the dancer standing, in her own frame (x forward, y left, z up) [m]
    "Hips": (0.0, 0.0, 0.95),
    "Spine1": (0.0, 0.0, 1.05),
    "Chest": (0.0, 0.0, 1.25),
    "Neck1": (0.0, 0.0, 1.40),
    "Neck2": (0.0, 0.0, 1.45),
    "Head": (0.0, 0.0, 1.50),
    "HeadEnd": (0.0, 0.0, 1.65),
    "LeftEye": (0.08, 0.03, 1.55),
    "RightEye": (0.08, -0.03, 1.55),
    "LeftLeg": (0.0, 0.09, 0.90),
    "RightLeg": (0.0, -0.09, 0.90),
    "LeftFoot": (0.0, 0.09, 0.05),
    "RightFoot": (0.0, -0.09, 0.05),
    "LeftArm": (0.0, 0.18, 1.38),
    "RightArm": (0.0, -0.18, 1.38),
}
_ARM_LENGTHS = (0.28, 0.25, 0.08)
"""Upper arm, forearm and hand (wrist to middle knuckle) [m]."""
_ARM_ABDUCTION = 0.3
"""Sideways spread of the upper arm [rad] (half of it for forearm and hand): keeps the arms clear of the body."""
_WRIST_BEND = 0.3
"""Hand bent off the forearm [rad], so the hand direction differs from the forearm's."""


def _limb_direction(angle: np.ndarray, spread: float, sign: float) -> np.ndarray:
    """Unit vectors ``(T, 3)`` turned forward by ``angle`` from hanging down, spread sideways by ``spread``.

    ``sign`` is +1 for the left side (+y) and -1 for the right.
    """
    vector = np.stack(
        [np.sin(angle) * math.cos(spread), np.full_like(angle, sign * math.sin(spread)), -np.cos(angle)], axis=1
    )
    return vector / np.linalg.norm(vector, axis=1, keepdims=True)


def dancer_keypoints(
    path: Path, heading_deg: float = 0.0, turn_deg: float = 0.0, seconds: float = 1.5, fps: float = 30.0
) -> Path:
    """Write a keypoint file of a standing dancer who swings her arms, in the layout ``load_keypoints`` reads.

    The file holds the 21 joints the retargeter uses. The arms swing back and forth in antiphase at
    :data:`SWING_FREQUENCY` with the elbows bent (well above ``--min-elbow-flexion``, so the elbow plane is defined).
    The whole dancer is turned about the vertical by ``heading_deg`` from facing the camera (+y of the keypoint
    frame, ``CAMERA_FACING_YAW``) and turns by a further ``turn_deg`` over the first second, smoothly; her pelvis
    stays above the origin. Returns ``path``.
    """
    times = np.arange(0.0, seconds + 1e-9, 1.0 / fps)
    ramp = np.clip(times / 1.0, 0.0, 1.0)
    turn = math.radians(turn_deg) * ramp**2 * (3 - 2 * ramp)  # smoothstep: the turn starts and ends at rest
    yaw = retarget_dance.CAMERA_FACING_YAW + math.radians(heading_deg) + turn

    local = {name: np.tile(position, (len(times), 1)) for name, position in _BODY.items()}
    phase = 2.0 * np.pi * SWING_FREQUENCY * times
    upper_length, fore_length, hand_length = _ARM_LENGTHS
    for side, sign, offset in (("Left", 1.0, 0.0), ("Right", -1.0, np.pi)):
        flexion = 0.5 + 0.35 * np.sin(phase + offset)  # shoulder: forward from hanging down [rad]
        elbow = 1.2 + 0.2 * np.sin(phase + offset + 0.5)  # elbow bend [rad]
        fore = local[f"{side}Arm"] + upper_length * _limb_direction(flexion, _ARM_ABDUCTION, sign)
        hand = fore + fore_length * _limb_direction(flexion + elbow, 0.5 * _ARM_ABDUCTION, sign)
        local[f"{side}ForeArm"] = fore
        local[f"{side}Hand"] = hand
        local[f"{side}HandMiddle1"] = hand + hand_length * _limb_direction(
            flexion + elbow + _WRIST_BEND, 0.5 * _ARM_ABDUCTION, sign
        )

    names = list(local)
    rotation = retarget_dance.rot_z(yaw)
    positions = np.einsum("tij,tnj->tni", rotation, np.stack([local[name] for name in names], axis=1))
    np.savez(
        path,
        fps=np.float64(fps),
        times=times,
        joint_names=np.array(names),
        positions=positions,
        metadata=json.dumps({"fps": fps, "source": "tests/golden_retarget.py:dancer_keypoints"}),
    )
    return path


@dataclass
class RetargetRun:
    """Result of one in-process retargeter run."""

    exit_code: int
    arrays: dict[str, np.ndarray]
    """Every array of the written motion file, plus ``joint_pos_f64`` and ``base_pose_f64``."""
    metadata: dict = field(default_factory=dict)
    seconds: float = 0.0
    output: str = ""
    """What the retargeter printed (its report, warnings and notes)."""


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


@contextmanager
def _recording_write_motion(captured: dict[str, np.ndarray]):
    """Let the retargeter's ``write_motion`` also keep the float64 arrays it is given."""
    original = retarget_dance.write_motion

    def recording(path, fps, joint_pos, base_pose, *args, **kwargs):
        captured["joint_pos_f64"] = np.array(joint_pos, dtype=np.float64)
        captured["base_pose_f64"] = np.array(base_pose, dtype=np.float64)
        return original(path, fps, joint_pos, base_pose, *args, **kwargs)

    retarget_dance.write_motion = recording
    try:
        yield
    finally:
        retarget_dance.write_motion = original


def run_retarget(argv: Iterable[str], output: Path) -> RetargetRun:
    """Run ``retarget_dance.main`` in this process with ``argv`` plus ``--output output`` and load what it wrote."""
    captured: dict[str, np.ndarray] = {}
    printed = io.StringIO()
    start = time.perf_counter()
    try:
        with _recording_write_motion(captured), redirect_stdout(printed):
            exit_code = retarget_dance.main([*argv, "--output", str(output)])
    finally:
        # passed on as well: the command line and pytest's capture show it as before
        sys.stdout.write(printed.getvalue())
    seconds = time.perf_counter() - start
    if not captured:
        raise RuntimeError("retarget_dance did not call its module-level write_motion: update run_retarget")
    arrays = _load(output)
    arrays.update(captured)
    return RetargetRun(exit_code, arrays, json.loads(str(arrays["metadata"])), seconds, printed.getvalue())


def golden_keypoints(name: str, directory: Path = GOLDEN_DIR) -> Path:
    """Keypoint file a golden is run from: G3 reads the synthetic dancer stored in ``directory``."""
    keypoints = GOLDENS[name][0]
    return keypoints if keypoints is not None else directory / SYNTHETIC_KEYPOINTS


def golden_arguments(name: str, directory: Path = GOLDEN_DIR) -> list[str]:
    """Retargeter arguments of a golden, without ``--output``."""
    return ["--keypoints", str(golden_keypoints(name, directory)), *GOLDENS[name][1]]


def _value_differences(golden, fresh, path: str, ignore: frozenset[str], by_name: frozenset[str]) -> list[str]:
    """Where a JSON value differs; keys the fresh value adds are allowed (new keys are only appended)."""
    if isinstance(golden, dict):
        if not isinstance(fresh, dict):
            return [f"metadata {path}: {golden!r} -> {fresh!r}"]
        out = []
        for key, value in golden.items():
            child = f"{path}.{key}" if path else key
            if child in ignore:
                continue
            if key not in fresh:
                out.append(f"metadata {child}: missing")
            else:
                out.extend(_value_differences(value, fresh[key], child, ignore, by_name))
        return out
    if isinstance(golden, list):
        if not isinstance(fresh, list) or len(golden) != len(fresh):
            return [f"metadata {path}: {golden!r} -> {fresh!r}"]
        pairs = enumerate(zip(golden, fresh, strict=True))
        return [d for i, (g, f) in pairs for d in _value_differences(g, f, f"{path}[{i}]", ignore, by_name)]
    if path in by_name and isinstance(golden, str) and isinstance(fresh, str):
        golden, fresh = Path(golden).name, Path(fresh).name
    both_nan = isinstance(golden, float) and isinstance(fresh, float) and math.isnan(golden) and math.isnan(fresh)
    if both_nan or (type(golden) is type(fresh) and golden == fresh):
        return []
    return [f"metadata {path}: {golden!r} -> {fresh!r}"]


def differences(
    golden: Mapping[str, np.ndarray],
    fresh: Mapping[str, np.ndarray],
    ignore: Iterable[str] = VOLATILE_METADATA,
    by_name: Iterable[str] = FILE_NAME_METADATA,
) -> list[str]:
    """What differs between a golden and a fresh run; empty if every array is equal.

    Every array of the golden except ``metadata`` must be in the fresh run with the same dtype, shape and values
    (``np.array_equal``). The metadata JSON must hold every entry of the golden's with the same value, except the
    dotted paths in ``ignore``, and the path-valued entries in ``by_name``, which need the same file name only; entries
    the fresh run adds are allowed.
    """
    out = []
    for key, expected in golden.items():
        if key == "metadata":
            continue
        if key not in fresh:
            out.append(f"{key}: missing")
            continue
        actual = np.asarray(fresh[key])
        if actual.dtype != expected.dtype or actual.shape != expected.shape:
            out.append(f"{key}: {expected.dtype}{expected.shape} -> {actual.dtype}{actual.shape}")
        elif not np.array_equal(expected, actual):
            if np.issubdtype(expected.dtype, np.number):
                worst = np.unravel_index(np.argmax(np.abs(actual - expected)), expected.shape)
                out.append(f"{key}: differs, largest at {worst}: {expected[worst]!r} -> {actual[worst]!r}")
            else:
                out.append(f"{key}: differs")
    out.extend(
        _value_differences(
            json.loads(str(golden["metadata"])),
            json.loads(str(fresh["metadata"])),
            "",
            frozenset(ignore),
            frozenset(by_name),
        )
    )
    return out


def fixture_differences(directory: Path = GOLDEN_DIR) -> list[str]:
    """What differs between :func:`dancer_keypoints` today and the synthetic keypoints G3 was made from.

    The synthetic runs of the tests (R0, F) regenerate their keypoints, so a fixture change moves them but not G3.
    """
    with tempfile.TemporaryDirectory() as scratch:
        fresh = _load(dancer_keypoints(Path(scratch) / SYNTHETIC_KEYPOINTS))
    return differences(_load(directory / SYNTHETIC_KEYPOINTS), fresh, ignore=(), by_name=())


def missing_inputs(directory: Path, names: Iterable[str]) -> list[str]:
    """Goldens or keypoint files a check of ``names`` needs that are not there."""
    out = []
    for name in names:
        for path in (directory / f"{name}.npz", golden_keypoints(name, directory)):
            if not path.is_file():
                out.append(str(path))
    return sorted(set(out))


def _write(directory: Path, names: list[str]) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    if "G3" in names:
        # only a G3 rewrite replaces its input: the stored keypoints must stay the ones G3.npz was made from
        dancer_keypoints(directory / SYNTHETIC_KEYPOINTS)
    with tempfile.TemporaryDirectory() as scratch:
        for name in names:
            run = run_retarget(golden_arguments(name, directory), Path(scratch) / f"{name}.npz")
            np.savez(directory / f"{name}.npz", **run.arrays)
            print(f"{name}: exit code {run.exit_code}, {len(run.arrays['dof_positions'])} frames, {run.seconds:.1f} s")
    return 0


def _report(label: str, found: list[str], state: str) -> None:
    print(f"{label}: {state if found else 'equal'}")
    for line in found[:20]:
        print(f"  {line}")


def _check(directory: Path, names: list[str]) -> int:
    missing = missing_inputs(directory, names)
    if missing:
        print("missing: " + ", ".join(missing))
        return 2
    failed = False
    with tempfile.TemporaryDirectory() as scratch:
        for name in names:
            run = run_retarget(golden_arguments(name, directory), Path(scratch) / f"{name}.npz")
            found = differences(_load(directory / f"{name}.npz"), run.arrays)
            failed |= bool(found)
            _report(f"{name} ({run.seconds:.1f} s)", found, "MOVED")
    if "G3" in names:
        found = fixture_differences(directory)
        failed |= bool(found)
        _report(f"{SYNTHETIC_KEYPOINTS} against dancer_keypoints()", found, "FIXTURE CHANGED (not the retargeter)")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("write", "check"))
    parser.add_argument(
        "names", nargs="*", metavar="NAME", help=f"Goldens to write or check (default: all of {list(GOLDENS)})."
    )
    parser.add_argument("--directory", type=Path, default=GOLDEN_DIR)
    args = parser.parse_args(argv)
    unknown = sorted(set(args.names) - set(GOLDENS))
    if unknown:
        parser.error(f"unknown golden(s) {unknown}; known: {list(GOLDENS)}")
    names = args.names or list(GOLDENS)
    return _write(args.directory, names) if args.action == "write" else _check(args.directory, names)


if __name__ == "__main__":
    raise SystemExit(main())
