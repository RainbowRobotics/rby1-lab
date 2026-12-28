# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Joint torques of simulated, recorded and reference dance motions against the gear ratings and the drive limits.

Reads joint and base positions and computes the torques the gears pass on to the links, by inverse dynamics with the
base's motion (:func:`motion_io.link_torques`), and the torques the drives deliver for them with the rotors and the
friction (:func:`motion_io.drive_torques`). It prints a JSON report (:func:`motion_io.torque_report`): each gear's
peak against its momentary rating and its time above its repeated rating, each drive's peak against the torque at its
firmware current limit and its time above it, and their judgement (``within_ratings``, ``within_margin`` with
``--margin``). The ratings and the model are those of the hardware version the file names in its metadata
(``robot_model``; Model M v1.2 for a file that names none) unless ``--urdf`` gives a description; the report names the
one used (``robot_description``). With several runs, peaks are the largest of any run and times the mean per run that
gets torques.

It runs in its own process: ``scripts/evaluate_dance.py`` calls it after the simulation instead of loading
Pinocchio next to Isaac Sim, and keeps the report under ``link_torque``.

Input ``.npz``, always with ``fps`` and ``dof_names`` (``base_x``, ``base_y``, ``base_yaw`` and the 22 joints, any
order; other degrees of freedom are ignored):

* a trajectory: ``positions`` (runs, frames, dofs) or (frames, dofs), optionally ``lengths`` (runs,), the frames of
  each run that belong to it (``scripts/evaluate_dance.py``); a file with ``positions`` is read as one;
* a motion: ``dof_positions`` (frames, dofs), one run: a reference (``motion_io.write_motion``), a simulated rollout
  (``scripts/record_dance_rollout.py``) or a robot record (``deploy/tools/analyze_dance_run.py --export-motion``).

Runs with fewer than :data:`MIN_FRAMES` frames are left out and listed (``skipped_runs``); lengths beyond the frames
are cut to them and counted (``clipped_runs``).

The accelerations come from the positions, so simulated and measured positions are smoothed first (a Gaussian of
:data:`SMOOTHING` seconds unless ``--smoothing`` says otherwise; ``position_smoothing_s`` gives the one used). A
reference is not smoothed: its frames are judged as stored with the post-check acceleration estimate, and its figures
are the ``post_check`` block of ``motion_io.check_motion``. The verdict on what is streamed, which judges the one-step
estimate too, is ``tools/dance/motion_feasibility.py``'s. For a robot record the
measured motor current against the firmware limit decides whether a drive reached its limit
(``deploy/tools/analyze_dance_run.py``); the model ratio here is only indicative.

Exit status: 0 with the report on stdout; 2 when the input or the URDF cannot be read, holds no run with
:data:`MIN_FRAMES` frames, or the command line is wrong, with the cause as the last line on stderr.

.. code-block:: bash

    .venv/bin/python tools/dance/motion_torques.py trajectory.npz
    .venv/bin/python tools/dance/motion_torques.py measured.npz --margin 0.15
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

_TOOLS_DIR = str(Path(__file__).resolve().parent)
# motion_io is a sibling module, not a package; no second entry when the caller has the directory on its path already
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from motion_io import (  # noqa: E402
    BASE_DOF_NAMES,
    JOINT_NAMES,
    TORQUE_MARGIN,
    drive_torques,
    link_torques,
    load_floating_model,
    motion_urdf,
    torque_report,
)

MIN_FRAMES = 5
"""Fewest frames of a run that gets torques: a run that ended in its first physics steps has no motion to judge, and
its derivatives would be those of the ends only."""

SMOOTHING = 0.012
"""Gaussian sigma [s] on simulated and measured positions: twice-differentiated physics steps and robot states carry
accelerations the drives never deliver. ``docs/dance_pipeline.md`` compares 12, 30 and 50 ms."""

MEASURED_KIND = "measured"
"""``kind`` in the metadata of a robot record (``deploy/tools/analyze_dance_run.py --export-motion``)."""

ROLLOUT_SOURCE = "scripts/record_dance_rollout.py"
"""``source`` in the metadata of a simulated rollout: the robot's physics-step positions in the simulation, subsampled
by the script's ``--rate``."""

GEAR_KEYS = ("peak_over_momentary_rating", "peak_n_m", "time_above_repeated_rating_s")
"""The gear figures of :func:`motion_io.torque_report`, the first keys of every report since the tool's first one."""

_ENTRIES = ("fps", "dof_names", "positions", "dof_positions", "lengths", "metadata")


@dataclass(frozen=True)
class Runs:
    """The runs of a trajectory or a motion file that get torques (:func:`load_positions`)."""

    fps: float
    dof_names: list[str]
    positions: list[np.ndarray]
    """Positions (frames, dofs) of each run with at least :data:`MIN_FRAMES` frames, cut to its length."""
    skipped: list[int]
    """Indices of the runs with fewer frames, left out."""
    clipped: int
    """Number of runs whose length was beyond the file's frames, cut to them."""
    smoothing: float
    """Gaussian sigma [s] for these positions when none is given (:func:`default_smoothing`)."""
    metadata: dict
    """The file's metadata, empty when it has none: it names the hardware version the positions are of
    (``robot_model``), which gives the robot description when none is given (:func:`motion_io.motion_urdf`)."""


def default_smoothing(entry: str, metadata: dict) -> float:
    """Gaussian sigma [s] on the positions of a file without ``--smoothing``: :data:`SMOOTHING` for a trajectory
    (``entry`` ``positions``), a robot record and a simulated rollout, 0 for any other motion file (a reference).

    The sigma is in seconds, so it removes the same frequencies at any frame rate: a robot record at 100 Hz and a
    rollout at any ``--rate`` are smoothed as the evaluation's physics-step trajectory is. A rollout at the physics
    rate unsmoothed would be judged on the jitter :data:`SMOOTHING` exists for."""
    simulated_or_measured = (
        entry == "positions" or metadata.get("kind") == MEASURED_KIND or metadata.get("source") == ROLLOUT_SOURCE
    )
    return SMOOTHING if simulated_or_measured else 0.0


def load_positions(path: Path) -> Runs:
    """The runs of a trajectory or a motion file (see the module's description), checked before any torque.

    Raises:
        OSError: The file cannot be opened.
        ValueError: It is no such file: not an ``.npz`` archive, an entry or a degree of freedom missing, positions of
            another shape than ``dof_names``, not one length per run, a negative length, positions that are not finite
            in a run, or no run with :data:`MIN_FRAMES` frames.
    """
    entries = _read_entries(Path(path))
    entry = "positions" if "positions" in entries else "dof_positions"
    missing = [key for key in ("fps", "dof_names", entry) if key not in entries]
    if missing:
        raise ValueError(
            f"'{path}' lacks the entries {missing}: a trajectory has fps, dof_names and positions, a motion fps,"
            " dof_names and dof_positions."
        )
    fps = np.asarray(entries["fps"], dtype=float)
    if fps.size != 1 or not np.isfinite(fps).all() or float(fps.reshape(())) <= 0.0:
        raise ValueError(f"'{path}' needs one finite fps > 0, not {fps.tolist()}.")
    names = [str(name) for name in np.atleast_1d(entries["dof_names"])]
    needed = (*BASE_DOF_NAMES, *JOINT_NAMES)
    absent = [name for name in needed if name not in names]
    if absent:
        raise ValueError(f"'{path}' lacks the degrees of freedom {absent} in its dof_names.")
    repeated = sorted({name for name in needed if names.count(name) > 1})
    if repeated:
        raise ValueError(f"'{path}' names the degrees of freedom {repeated} more than once.")

    positions = np.asarray(entries[entry], dtype=float)
    shapes = (2, 3) if entry == "positions" else (2,)
    if positions.ndim not in shapes or positions.shape[-1] != len(names):
        layout = "(runs, frames, dofs) or (frames, dofs)" if entry == "positions" else "(frames, dofs)"
        raise ValueError(
            f"'{path}' has {entry} of shape {positions.shape}; it needs {layout} for its {len(names)} dof_names."
        )
    positions = positions[None] if positions.ndim == 2 else positions
    lengths = _run_lengths(path, entries.get("lengths") if entry == "positions" else None, positions.shape[:2])
    clipped = int((lengths > positions.shape[1]).sum())
    lengths = np.minimum(lengths, positions.shape[1])
    skipped = [int(i) for i in np.flatnonzero(lengths < MIN_FRAMES)]
    kept = [i for i in range(len(lengths)) if lengths[i] >= MIN_FRAMES]
    if not kept:
        raise ValueError(f"'{path}' has no run with at least {MIN_FRAMES} frames (lengths {lengths.tolist()}).")
    columns = [names.index(name) for name in needed]
    runs = [positions[i, : lengths[i]] for i in kept]
    not_finite = [i for i, run in zip(kept, runs, strict=True) if not np.isfinite(run[:, columns]).all()]
    if not_finite:
        raise ValueError(f"'{path}' has positions that are not finite in the runs {not_finite}.")
    metadata = _metadata(entries)
    return Runs(
        fps=float(fps.reshape(())),
        dof_names=names,
        positions=runs,
        skipped=skipped,
        clipped=clipped,
        smoothing=default_smoothing(entry, metadata),
        metadata=metadata,
    )


def _read_entries(path: Path) -> dict[str, np.ndarray]:
    """The entries of an ``.npz`` file this tool reads (:data:`_ENTRIES`)."""
    try:
        loaded = np.load(path, allow_pickle=False)
        # an .npy file loads as one array, which has no entries
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            raise ValueError("not an .npz archive")
        with loaded as data:
            return {key: data[key] for key in _ENTRIES if key in data.files}
    except (ValueError, EOFError, zipfile.BadZipFile) as error:
        # np.load opens any file: a text or empty file fails on opening, a damaged entry on access
        raise ValueError(f"'{path}' cannot be read: {type(error).__name__}: {error}") from error


def _run_lengths(path: Path, lengths: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    """Frames (runs,) of each run: ``lengths`` as given, all frames without it."""
    runs, frames = shape
    if lengths is None:
        return np.full(runs, frames)
    lengths = np.asarray(lengths)
    if lengths.shape != (runs,):
        raise ValueError(f"'{path}' needs one length per run: lengths of shape {lengths.shape} for {runs} runs.")
    # whole numbers in a float array count as well: the frame counts matter, not how they were stored
    integral = np.issubdtype(lengths.dtype, np.integer) or (
        np.issubdtype(lengths.dtype, np.floating)
        and np.isfinite(lengths).all()
        and (lengths == np.round(lengths)).all()
    )
    if not integral:
        raise ValueError(f"'{path}' has lengths that are not whole frame counts: {lengths.tolist()}.")
    lengths = lengths.astype(np.int64)
    negative = [int(i) for i in np.flatnonzero(lengths < 0)]
    if negative:
        raise ValueError(f"'{path}' has negative lengths for the runs {negative}: {lengths.tolist()}.")
    return lengths


def _metadata(entries: dict[str, np.ndarray]) -> dict:
    """The JSON object in a file's ``metadata`` entry; empty when there is none."""
    try:
        metadata = json.loads(str(entries["metadata"])) if "metadata" in entries else {}
    except json.JSONDecodeError:
        return {}
    return metadata if isinstance(metadata, dict) else {}


def run_torques(
    positions: np.ndarray, names: list[str], fps: float, smoothing: float, urdf: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Link and drive torques (frames, 22) of one run; positions are smoothed first because accelerations come from
    them."""
    joint_pos = positions[:, [names.index(name) for name in JOINT_NAMES]].astype(np.float64)
    base_pose = positions[:, [names.index(name) for name in BASE_DOF_NAMES]].astype(np.float64)
    if smoothing > 0.0:
        joint_pos = gaussian_filter1d(joint_pos, smoothing * fps, axis=0, mode="nearest")
        base_pose = gaussian_filter1d(base_pose, smoothing * fps, axis=0, mode="nearest")
    link = link_torques(load_floating_model(urdf), fps, joint_pos, base_pose)
    return link, drive_torques(link, fps, joint_pos, urdf)


def report(path: Path, smoothing: float | None = None, urdf: Path | None = None, margin: float = TORQUE_MARGIN) -> dict:
    """Torque report of every run in a trajectory or motion file (:func:`load_positions`).

    Args:
        path: Trajectory or motion file.
        smoothing: Gaussian sigma on the positions [s]; None takes the file's default (:func:`default_smoothing`).
        urdf: Robot description whose efforts are the momentary gear ratings; its hardware version gives the drive
            tables (``motion_io.drive_tables``). None takes the copy of the hardware version the file names
            (:func:`motion_io.motion_urdf`; Model M v1.2 for a file that names none): one fixed default would judge a
            Model M v1.3 motion with the v1.2 wrist and its ratings.
        margin: Fraction of the ratings the judgement keeps free (``within_margin``).

    Raises:
        OSError: The file or the URDF cannot be opened.
        ValueError: The file is no trajectory or motion with a run to judge (:func:`load_positions`), or it names a
            robot model the registry does not have.
    """
    runs = load_positions(path)
    urdf = motion_urdf(runs.metadata, urdf)
    if not urdf.is_file():
        raise FileNotFoundError(f"No robot description at {urdf}.")
    sigma = runs.smoothing if smoothing is None else smoothing
    torques = [run_torques(run, runs.dof_names, runs.fps, sigma, urdf) for run in runs.positions]
    # counting the samples of all runs at fps times the number of runs gives the mean time per run
    figures = torque_report(
        np.concatenate([link for link, _ in torques]),
        runs.fps * len(torques),
        urdf,
        drive_torque=np.concatenate([drive for _, drive in torques]),
        margin=margin,
    )
    # the keys of earlier reports keep their place; the drive figures, the judgement and the run lists follow them
    gear = {key: figures.pop(key) for key in GEAR_KEYS}
    return {
        **gear,
        "runs": len(torques),
        "position_smoothing_s": sigma,
        **figures,
        "skipped_runs": runs.skipped,
        "clipped_runs": runs.clipped,
        "robot_description": urdf.name,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trajectory", type=Path, help="Trajectory (positions) or motion (dof_positions) file, .npz.")
    parser.add_argument(
        "--smoothing",
        type=float,
        default=None,
        help=f"Gaussian sigma on the positions [s] (default {SMOOTHING} for simulated and measured positions, 0 for"
        " a reference motion).",
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        default=None,
        help="Robot description (default: the copy of the hardware version the file names in its metadata, Model M"
        " v1.2 for a file that names none).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=TORQUE_MARGIN,
        help="Fraction of the ratings kept free for the controller's corrections: within_margin is false above"
        " 1 - margin (default %(default)s, motion_io.TORQUE_MARGIN).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # written so that NaN fails them too
    if not 0.0 <= args.margin < 1.0:
        parser.error(f"--margin must be in [0, 1), got {args.margin}")
    if args.smoothing is not None and not 0.0 <= args.smoothing < np.inf:
        parser.error(f"--smoothing must be a finite sigma >= 0 [s], got {args.smoothing}")
    try:
        result = report(args.trajectory, args.smoothing, args.urdf, args.margin)
    except (OSError, ValueError, RuntimeError) as error:
        # RuntimeError: Pinocchio refuses a URDF it cannot build a model from. The cause is the last stderr line,
        # the one scripts/evaluate_dance.py keeps.
        print(f"error: {error}", file=sys.stderr)
        return 2
    if result["skipped_runs"]:
        print(
            f"warning: runs {result['skipped_runs']} have fewer than {MIN_FRAMES} frames and are left out",
            file=sys.stderr,
        )
    if result["clipped_runs"]:
        print(
            f"warning: {result['clipped_runs']} run lengths were beyond the frames and are cut to them", file=sys.stderr
        )
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
