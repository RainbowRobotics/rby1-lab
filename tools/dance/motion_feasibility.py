# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check a dance motion file against the robot's limits again, without rewriting it.

Computes the check the retargeter stores in a motion's metadata (``feasibility``, :func:`motion_io.check_motion`) with
today's tables and URDF, and prints its verdict (:func:`motion_io.feasibility_verdict`):

* hard checks, which fail the motion: ``joint_limits`` (joint ranges), ``joint_speed`` (URDF speed limits),
  ``torque_ratings`` (gear momentary rating and drive current-limit torque, under the post-check and the one-step
  acceleration estimates);
* warnings: ``torque_margin`` (above ``1 - --margin`` of a rating), ``support`` (zero-moment point beyond what the
  policy is expected to recover), ``runtime_range`` (outside the middle 95 % of the ranges that the dance task and the
  runtime clamp targets to), ``core_limits`` (the URDF has no core ranges listed).

It also prints the verdict of the check stored in the file: a file written before a check existed lists it as
``not checked``. ``--json`` writes the whole check with the file's sha256.

Exit status: 0 when no hard check failed (warnings allowed); 1 when a hard check failed, and with ``--strict`` also
when a check warned; 2 when the motion or the URDF cannot be read, the ``--json`` file cannot be written, or the
command line is wrong (an unknown option, a ``--margin`` outside [0, 1)). Model M only (:mod:`motion_io`).

.. code-block:: bash

    .venv/bin/python tools/dance/motion_feasibility.py src/rby1_lab/assets/data/motions/<name>.npz
    .venv/bin/python tools/dance/motion_feasibility.py <motion>.npz --strict --json <name>_feasibility.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_TOOLS_DIR = str(Path(__file__).resolve().parent)
# motion_io is a sibling module, not a package; no second entry when the caller has the directory on its path
# already (make_playback_bundle loads this file by path and restores its own path afterwards)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from motion_io import (  # noqa: E402
    TORQUE_MARGIN,
    check_motion,
    feasibility_verdict,
    load_model,
    motion_urdf,
    read_motion,
    verdict_exit_status,
    verdict_messages,
    verdict_summary,
)


def recheck(path: Path, urdf: Path | None = None, margin: float = TORQUE_MARGIN) -> dict:
    """The check of a motion file with today's tables: the file, its sha256, frames and rate, the URDF, the margin, the
    new ``feasibility`` block and the verdict of the block stored in the file (None if it has none).

    Without ``urdf`` the motion is checked against the hardware version it was made for
    (:func:`motion_io.motion_urdf`).

    Raises:
        OSError: The motion or the URDF cannot be opened.
        ValueError: The motion is not one (:func:`motion_io.read_motion`), or names a robot model that is not known.
    """
    path = Path(path)
    fps, joint_pos, base_pose, metadata = read_motion(path)
    urdf = motion_urdf(metadata, urdf)
    if not urdf.is_file():
        raise FileNotFoundError(f"No robot description at {urdf}.")
    stored = metadata.get("feasibility")
    return {
        "motion": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "frames": len(joint_pos),
        "fps": fps,
        "urdf": str(urdf),
        "margin": margin,
        "feasibility": check_motion(load_model(urdf), fps, joint_pos, base_pose, urdf, margin),
        "stored_verdict": feasibility_verdict(stored) if isinstance(stored, dict) else None,
    }


def summary(result: dict) -> dict:
    """The figures behind the verdict, for the terminal; ``--json`` has the whole check."""
    block = result["feasibility"]
    keys = ("margin", "within_ratings", "within_margin", "over_ratings", "over_margin", "post_check", "one_step")
    return {
        "verdict": block["verdict"],
        "limit_violations": block["limit_violations"],
        "peak_speed_ratio": dict(sorted(block["peak_speed_ratio"].items(), key=lambda kv: -kv[1])[:5]),
        "torque": {key: block["torque"][key] for key in keys},
        "support": block["support"],
        "limits": block["limits"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("motion", type=Path, help="Motion file (.npz), e.g. a bundle's motion.npz.")
    parser.add_argument(
        "--urdf",
        type=Path,
        default=None,
        help="Robot description (default: the copy of the hardware version the motion names in its metadata, Model M"
        " v1.2 for a motion that names none).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=TORQUE_MARGIN,
        help="Fraction of the torque ratings kept free for the controller's corrections; above 1 - margin the check"
        " warns (default %(default)s, motion_io.TORQUE_MARGIN).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 on a warning too (torque_margin, support, runtime_range, core_limits).",
    )
    parser.add_argument("--json", type=Path, default=None, metavar="OUT", help="Write the whole check to this file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # written so that NaN fails it too: with a NaN margin every motion would warn
    if not 0.0 <= args.margin < 1.0:
        parser.error(f"--margin must be in [0, 1), got {args.margin}")
    try:
        result = recheck(args.motion, args.urdf, args.margin)
    except (OSError, ValueError, RuntimeError) as error:
        # RuntimeError: Pinocchio refuses a URDF it cannot build a model from
        print(f"error: {error}", file=sys.stderr)
        return 2
    block = result["feasibility"]
    print(
        f"{result['motion']}: {result['frames']} frames at {result['fps']:g} Hz ({block['duration_s']} s),"
        f" sha256 {result['sha256'][:12]}, torque margin {result['margin']:g}, robot description"
        f" {Path(result['urdf']).name}"
    )
    print(json.dumps(summary(result), indent=1))
    for line in verdict_messages(block):
        print(line)
    stored = result["stored_verdict"]
    print(f"stored check (metadata of the file): {verdict_summary(stored) if stored is not None else 'none'}")
    print(f"verdict: {verdict_summary(block['verdict'])}")
    if args.json is not None:
        try:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(result, indent=1) + "\n")
        except OSError as error:
            print(f"error: cannot write {args.json}: {error}", file=sys.stderr)
            return 2
    return verdict_exit_status(block["verdict"], args.strict)


if __name__ == "__main__":
    sys.exit(main())
