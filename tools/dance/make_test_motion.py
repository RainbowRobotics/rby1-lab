# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Write a synthetic dance-like motion for developing and testing the dance task and runtime.

From the dance stance (``motion_io.DANCE_STANCE``) the robot sways its torso, swings and raises its arms in turn and
nods on the beat, while the base drives a figure eight and turns. Amplitudes and tempo are parameters, so the same
script gives a gentle and a dynamic motion. A motion that asks for more speed or acceleration than the dance task's
joint commands allow is still written, with a warning per joint (stderr); ``--strict`` then exits with status 1.

The shipped ``test_groove.npz`` and ``test_groove_stance.npz`` are generator revision 1 (:data:`GENERATOR_REVISION`)
and are kept as they are (owner decision): the default training motion, tests and the runtime's golden records are
built on them. Write new test motions elsewhere:

.. code-block:: bash

    uv run --extra isaacsim python tools/dance/make_test_motion.py --output /tmp/test_groove.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# motion_io only: a synthetic motion needs neither the retargeter nor pink. READY and DANCE_STANCE are imported by
# name, so make_test_motion.READY and make_test_motion.DANCE_STANCE keep working
from motion_io import (  # noqa: E402
    DANCE_STANCE,
    DEFAULT_URDF,
    JOINT_NAMES,
    MECANUM_LX_LY,
    MECANUM_RADIUS,
    READY,  # noqa: F401
    REFERENCE_BASE_ACCELERATION,
    REFERENCE_BASE_VELOCITY,
    WHEEL_SPEED_LIMIT,
    joint_limits,
    joint_value,
    limit_base_path,
    load_model,
    one_step_accelerations,
    write_motion,
)

GENERATOR_REVISION = 2
"""Metadata ``generator_revision`` of the motions this script writes; files without it are revision 1, whose torso_2
term (amplitude 0.15) peaks at 23.56 rad/s^2 against the commanded 20 at 120 bpm. Revision 2: torso_2 amplitude 0.12,
and the metadata key ``command_limit_excess`` (:func:`command_limit_excess`)."""


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def make_motion(duration: float, fps: float, bpm: float, amplitude: float, path_size: float):
    """Joint positions (T, 22) and base pose (T, 3) of the synthetic motion."""
    t = np.arange(int(round(duration * fps)) + 1) / fps
    beat = 2.0 * np.pi * bpm / 60.0
    # fade in over two beats and out over two beats, so the motion starts and ends at rest in the dance stance
    envelope = smoothstep(t / (120.0 / bpm)) * smoothstep((duration - t) / (120.0 / bpm))
    q = np.tile([DANCE_STANCE.get(name, 0.0) for name in JOINT_NAMES], (len(t), 1))
    index = {name: i for i, name in enumerate(JOINT_NAMES)}
    a = amplitude * envelope

    def add(name, value):
        q[:, index[name]] += value

    # torso: hip sway on the half beat, chest twist on the bar
    add("torso_5", 0.35 * a * np.sin(beat * t / 2.0))
    add("torso_4", 0.15 * a * np.sin(beat * t / 2.0 + np.pi / 2.0))
    add("torso_1", 0.10 * a * (1.0 - np.cos(beat * t)))
    # 0.12: at 120 bpm and 50 fps its frame steps peak at 18.85 rad/s^2, inside the commanded 20
    add("torso_2", -0.12 * a * (1.0 - np.cos(beat * t)))
    # arms: alternate raises (arm_0, arm_1), arm_3 on the beat, arm_6 and arm_5 on the beat
    raise_right = 0.5 * (1.0 - np.cos(beat * t / 4.0))
    raise_left = 0.5 * (1.0 + np.cos(beat * t / 4.0))
    add("right_arm_0", -1.2 * a * raise_right)
    add("left_arm_0", -1.2 * a * raise_left)
    add("right_arm_1", -0.4 * a * raise_right)
    add("left_arm_1", 0.4 * a * raise_left)
    add("right_arm_3", -0.4 * a * (0.5 + 0.5 * np.sin(beat * t)))
    add("left_arm_3", -0.4 * a * (0.5 - 0.5 * np.sin(beat * t)))
    add("right_arm_6", 0.15 * a * np.sin(beat * t))
    add("left_arm_6", -0.15 * a * np.sin(beat * t))
    add("right_arm_5", 0.3 * a * np.sin(beat * t / 2.0))
    add("left_arm_5", 0.3 * a * np.sin(beat * t / 2.0 + np.pi))
    # head: nod on the beat, look along the sway
    add("head_1", 0.15 * a * np.sin(beat * t))
    add("head_0", -0.3 * a * np.sin(beat * t / 2.0))

    # base: figure eight over two bars with a slow turn, faded like the upper body
    period = 8.0 * 60.0 / bpm * 2.0
    phase = 2.0 * np.pi * t / period
    fade = smoothstep(t / (240.0 / bpm)) * smoothstep((duration - t) / (240.0 / bpm))
    x = path_size * np.sin(phase) * fade
    y = 0.5 * path_size * np.sin(2.0 * phase) * fade
    yaw = 0.6 * np.sin(phase / 2.0) * fade
    return q, np.stack([x, y, yaw], axis=1)


def command_limit_excess(joint_pos: np.ndarray, fps: float) -> list[str]:
    """Joints whose frame steps ask for more speed or acceleration than the dance task's joint commands allow.

    The robot's controller follows a streamed target with at most these limits (``rby1_drive_data.VELOCITY_LIMIT``,
    ``ACCELERATION_LIMIT``), so a test motion beyond them is not what the robot or the simulated robot does.

    Args:
        joint_pos: Joint positions (T, 22) [rad] in the order of ``motion_io.JOINT_NAMES``.
        fps: Frame rate [Hz].

    Returns:
        One entry per joint and limit exceeded, e.g. ``"torso_2 acceleration 23.56 rad/s^2 > 20"``.
    """
    # imported after motion_io, which puts the source tree on the path when rby1_lab is not installed
    from rby1_lab.assets.rby1_drive_data import ACCELERATION_LIMIT, VELOCITY_LIMIT

    speed = np.abs(np.diff(joint_pos, axis=0)).max(axis=0) * fps
    acceleration = np.abs(one_step_accelerations(joint_pos, fps)).max(axis=0)
    excess = []
    for j, name in enumerate(JOINT_NAMES):
        for kind, value, limit, unit in (
            ("speed", speed[j], joint_value(VELOCITY_LIMIT, name), "rad/s"),
            ("acceleration", acceleration[j], joint_value(ACCELERATION_LIMIT, name), "rad/s^2"),
        ):
            if value > limit:
                excess.append(f"{name} {kind} {value:.2f} {unit} > {limit:g}")
    return excess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=24.0, help="[s]")
    parser.add_argument("--fps", type=float, default=50.0, help="[Hz]")
    parser.add_argument("--bpm", type=float, default=120.0)
    parser.add_argument("--amplitude", type=float, default=1.0, help="Scale of the upper-body motion [-].")
    parser.add_argument("--path_size", type=float, default=0.8, help="Half length of the figure eight [m].")
    parser.add_argument(
        "--urdf",
        type=Path,
        default=DEFAULT_URDF,
        help="URDF copy of the hardware version the motion is for (default: Model M v1.2). The motion is kept inside"
        " its joint ranges and checked against its ratings.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 when a joint asks for more speed or acceleration than the dance task's joint"
        " commands allow. The motion is written and the excess printed either way; without --strict the exit status"
        " is 0.",
    )
    args = parser.parse_args()

    model = load_model(args.urdf)
    q, base = make_motion(args.duration, args.fps, args.bpm, args.amplitude, args.path_size)
    lower, upper, _ = joint_limits(model)
    q = np.clip(q, lower + 0.05, upper - 0.05)
    excess = command_limit_excess(q, args.fps)
    # the base path within Model M's limits (wheel rim speed, velocity, acceleration), as for retargeted dances
    base = limit_base_path(
        base,
        1.0 / args.fps,
        np.array(REFERENCE_BASE_VELOCITY),
        np.array(REFERENCE_BASE_ACCELERATION),
        wheel_speed=WHEEL_SPEED_LIMIT * MECANUM_RADIUS,
        lever=MECANUM_LX_LY,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "source": "synthetic (tools/dance/make_test_motion.py)",
        "args": {k: str(v) for k, v in vars(args).items()},
        "generator_revision": GENERATOR_REVISION,
        "command_limit_excess": excess,
    }
    report = write_motion(args.output, args.fps, q, base, metadata, model, args.urdf)
    print(f"wrote {args.output}")
    print(json.dumps({k: v for k, v in report.items() if k not in ("min_limit_margin_rad",)}, indent=1))
    for entry in excess:
        print(f"warning [command_limits]: {entry}; lower --amplitude or --bpm", file=sys.stderr)
    # exit status 1 only with --strict, the retargeter's rule (owner decision 2026-12-01): scripts chaining on it work
    if args.strict and excess:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
