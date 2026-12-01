# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Joint torques of simulated or recorded dance motions against the gear ratings.

Reads joint and base positions, computes the torques the gears pass on to the links by inverse dynamics with the
base's motion (:func:`motion_io.link_torques`) and prints a JSON report (:func:`motion_io.torque_report`). With
several runs, peaks are the largest of any run and times above the repeated rating the mean per run.

It runs in its own process: ``scripts/evaluate_dance.py`` calls it after the simulation instead of loading
Pinocchio next to Isaac Sim.

Input ``.npz``: ``fps``, ``dof_names`` (``base_x``, ``base_y``, ``base_yaw`` and the joints, any order) and
``positions`` (runs, frames, dofs) or (frames, dofs), optionally ``lengths`` (runs,) for runs that ended early.

.. code-block:: bash

    uv run python tools/dance/motion_torques.py trajectory.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))

from motion_io import (  # noqa: E402
    BASE_DOF_NAMES,
    DEFAULT_URDF,
    JOINT_NAMES,
    link_torques,
    load_floating_model,
    torque_report,
)


def run_torques(positions: np.ndarray, names: list[str], fps: float, smoothing: float, urdf: Path) -> np.ndarray:
    """Link torques (frames, 22) of one run; positions are smoothed first because accelerations come from them."""
    joint_pos = positions[:, [names.index(name) for name in JOINT_NAMES]].astype(np.float64)
    base_pose = positions[:, [names.index(name) for name in BASE_DOF_NAMES]].astype(np.float64)
    if smoothing > 0.0:
        joint_pos = gaussian_filter1d(joint_pos, smoothing * fps, axis=0, mode="nearest")
        base_pose = gaussian_filter1d(base_pose, smoothing * fps, axis=0, mode="nearest")
    return link_torques(load_floating_model(urdf), fps, joint_pos, base_pose)


def report(path: Path, smoothing: float, urdf: Path) -> dict:
    """Torque report of every run in a trajectory file."""
    with np.load(path, allow_pickle=False) as data:
        fps = float(data["fps"])
        names = [str(name) for name in data["dof_names"]]
        positions = data["positions"]
        positions = positions[None] if positions.ndim == 2 else positions
        lengths = data["lengths"] if "lengths" in data.files else np.full(len(positions), positions.shape[1])
    torques = [
        run_torques(run[: int(length)], names, fps, smoothing, urdf)
        for run, length in zip(positions, lengths, strict=True)
    ]
    # counting the samples of all runs at fps times the number of runs gives the mean time per run
    result = torque_report(np.concatenate(torques), fps * len(torques), urdf)
    result["runs"] = len(torques)
    result["position_smoothing_s"] = smoothing
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--smoothing", type=float, default=0.012, help="Gaussian sigma on the positions [s].")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    args = parser.parse_args()
    print(json.dumps(report(args.trajectory, args.smoothing, args.urdf), indent=1))


if __name__ == "__main__":
    main()
