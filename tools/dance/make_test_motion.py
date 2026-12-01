# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Write a synthetic dance-like motion for developing and testing the dance task and runtime.

It stands in for a retargeted choreography until one exists: from the ready pose the robot sways its
torso, swings and raises its arms in turn and nods on the beat, while the base drives a figure eight
and turns. Amplitudes and tempo are parameters, so the same script gives a gentle and a dynamic motion.

.. code-block:: bash

    uv run python tools/dance/make_test_motion.py --output src/rby1_lab/assets/data/motions/test_groove.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from motion_io import (  # noqa: E402
    JOINT_NAMES,
    MECANUM_LX_LY,
    MECANUM_RADIUS,
    WHEEL_SPEED_LIMIT,
    joint_limits,
    load_model,
    write_motion,
)

READY = {
    "torso_1": 0.1,
    "torso_2": -0.2,
    "torso_3": 0.1,
    "right_arm_0": 0.2,
    "right_arm_1": -0.2,
    "right_arm_3": -1.0,
    "right_arm_5": 0.7,
    "left_arm_0": 0.2,
    "left_arm_1": 0.2,
    "left_arm_3": -1.0,
    "left_arm_5": 0.7,
}
"""Ready pose of the robot asset [rad]; joints not listed are at zero."""

DANCE_STANCE = {**READY, "torso_1": 0.69, "torso_2": -0.62, "torso_3": -0.07}
"""Base posture of a dance [rad]: the ready arms with the chest upright, 25 cm ahead of and 8 cm below its ready
position. The support is the triangle of the front wheel contacts and the middle of the rear axle
(``motion_io.SUPPORT_POLYGON``), whose rear narrows to a point. The base carries half of the robot's 163 kg 5.4 cm
behind the origin, so in the ready pose the whole center of mass sits 2.7 cm behind it, 10 cm from the triangle's
slanted edges. Here it is 6.0 cm ahead (``motion_io.COM_TARGET_X``) and 3 cm lower, 13 cm from those edges and
18 cm from the front one. Standing still it withstands 3.9 m/s^2 braking, 6.5 forward, 3.2 sideways and 2.9 in the
worst direction (forward and sideways at once); the ready pose 2.0. Gravity holds torso_1 at 141 N*m of 270; every
further centimeter toward the triangle's center (9.2 cm ahead) costs 16 N*m (2026-11-10)."""


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def make_motion(duration: float, fps: float, bpm: float, amplitude: float, path_size: float):
    """Joint positions (T, 22) and base pose (T, 3) of the synthetic motion."""
    t = np.arange(int(round(duration * fps)) + 1) / fps
    beat = 2.0 * np.pi * bpm / 60.0
    # fade in over two beats and out over two beats, so the motion starts and ends at rest in the ready pose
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
    add("torso_2", -0.15 * a * (1.0 - np.cos(beat * t)))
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=24.0, help="[s]")
    parser.add_argument("--fps", type=float, default=50.0, help="[Hz]")
    parser.add_argument("--bpm", type=float, default=120.0)
    parser.add_argument("--amplitude", type=float, default=1.0, help="Scale of the upper-body motion [-].")
    parser.add_argument("--path_size", type=float, default=0.8, help="Half length of the figure eight [m].")
    args = parser.parse_args()

    model = load_model()
    q, base = make_motion(args.duration, args.fps, args.bpm, args.amplitude, args.path_size)
    lower, upper, _ = joint_limits(model)
    q = np.clip(q, lower + 0.05, upper - 0.05)
    # the base path within Model M's limits (wheel rim speed, velocity, acceleration), as for retargeted dances
    from retarget_dance import limit_base_path

    base = limit_base_path(
        base,
        1.0 / args.fps,
        np.array([1.5, 1.5, 6.0]),
        np.array([3.0, 3.0, 12.0]),
        wheel_speed=WHEEL_SPEED_LIMIT * MECANUM_RADIUS,
        lever=MECANUM_LX_LY,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "source": "synthetic (tools/dance/make_test_motion.py)",
        "args": {k: str(v) for k, v in vars(args).items()},
    }
    report = write_motion(args.output, args.fps, q, base, metadata, model)
    print(f"wrote {args.output}")
    print(json.dumps({k: v for k, v in report.items() if k not in ("min_limit_margin_rad",)}, indent=1))


if __name__ == "__main__":
    main()
