# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Record of one run: a table with one row per control step and a metadata file.

Rows are kept in memory and written when the run ends, so that logging never delays a control step.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class RunLog:
    """Preallocated table of control steps."""

    def __init__(self, directory: str | Path, max_steps: int, arm_joint_names: tuple[str, ...]):
        self.directory = Path(directory)
        pose = ("x", "y", "z", "qx", "qy", "qz", "qw")
        self.columns = [
            "time",
            "step_lateness",
            "compute_time",
            "send_time",
            "state_age",
            "target_index",
            "position_error",
            "orientation_error",
            "link_distance",
            *(f"q_{name}" for name in arm_joint_names),
            *(f"qd_{name}" for name in arm_joint_names),
            *(f"reference_{name}" for name in arm_joint_names),
            *(f"target_{name}" for name in arm_joint_names),
            *(f"action_{name}" for name in arm_joint_names),
            *(f"body_{axis}" for axis in pose),
            *(f"command_{axis}" for axis in pose),
            *(f"torque_{name}" for name in arm_joint_names),
        ]
        self._index = {name: i for i, name in enumerate(self.columns)}
        self._rows = np.full((max_steps, len(self.columns)), np.nan)
        self._num_arm_joints = len(arm_joint_names)
        self.count = 0

    def add(self, scalars: tuple[float, ...], *vectors: np.ndarray) -> None:
        """Append one row: the scalar columns in order, then the vector columns in order."""
        if self.count >= len(self._rows):
            return
        row = self._rows[self.count]
        offset = len(scalars)
        row[:offset] = scalars
        for vector in vectors:
            row[offset : offset + len(vector)] = vector
            offset += len(vector)
        self.count += 1

    def column(self, name: str) -> np.ndarray:
        """Return one column of the recorded rows."""
        return self._rows[: self.count, self._index[name]]

    def block(self, prefix: str) -> np.ndarray:
        """Return the recorded columns whose names start with a prefix."""
        ids = [i for name, i in self._index.items() if name.startswith(prefix)]
        return self._rows[: self.count, ids]

    def summary(self) -> dict:
        """Return timing and tracking figures of the run."""
        if self.count == 0:
            return {"steps": 0}

        def stats(values: np.ndarray, scale: float = 1.0) -> dict:
            values = values[np.isfinite(values)] * scale
            if values.size == 0:
                return {}
            return {
                "median": round(float(np.median(values)), 4),
                "p99": round(float(np.percentile(values, 99)), 4),
                "max": round(float(values.max()), 4),
            }

        period = np.diff(self.column("time"))
        tail = slice(-min(self.count, 100), None)
        return {
            "steps": self.count,
            "duration_s": round(float(self.column("time")[-1]), 3),
            "step_period_ms": stats(period, 1000.0),
            "step_lateness_ms": stats(self.column("step_lateness"), 1000.0),
            "compute_time_ms": stats(self.column("compute_time"), 1000.0),
            "send_time_ms": stats(self.column("send_time"), 1000.0),
            "state_age_ms": stats(self.column("state_age"), 1000.0),
            "min_link_distance_m": round(float(np.nanmin(self.column("link_distance"))), 4)
            if np.isfinite(self.column("link_distance")).any()
            else None,
            "peak_joint_speed_rad_s": round(float(np.abs(self.block("qd_")).max()), 4),
            "peak_reference_error_rad": round(float(np.nanmax(np.abs(self.block("reference_") - self.block("q_")))), 4)
            if np.isfinite(self.block("reference_")).any()
            else None,
            "final_position_error_m": round(float(self.column("position_error")[tail].mean()), 5),
            "final_orientation_error_rad": round(float(self.column("orientation_error")[tail].mean()), 5),
        }

    def write(self, metadata: dict) -> Path:
        """Write ``steps.csv`` and ``run.json`` and return the directory."""
        self.directory.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            self.directory / "steps.csv",
            self._rows[: self.count],
            delimiter=",",
            header=",".join(self.columns),
            comments="",
            fmt="%.7g",
        )
        with open(self.directory / "run.json", "w") as file:
            json.dump({**metadata, "summary": self.summary()}, file, indent=2, default=str)
            file.write("\n")
        return self.directory
