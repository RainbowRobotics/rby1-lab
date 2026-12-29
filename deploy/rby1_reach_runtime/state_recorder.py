# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Raw robot states of a run, every state the robot sends, written as ``state.npz`` next to the step log.

The step log (``steps.csv``) has one row per control step (100 Hz). This keeps what the robot reports at its
state rate (200 Hz by default) for the whole run, including the move to the start posture and the stop:
positions, velocities, torques, motor currents and temperatures of all joints, the controller's reference,
the odometry, the robot's center of mass and the battery. Rows are preallocated, so recording does not
allocate in the state callback; when the buffer is full, later states are counted but not kept.
"""

from __future__ import annotations

import contextlib
import threading
from pathlib import Path

import numpy as np

PHASES = ("idle", "posture", "dance", "stop", "countdown")
"""Phase codes stored with every state: what the runtime was doing when it arrived.

A record stores the code (the index here) with each state and this list of names beside them, so a reader takes the
names from the record. ``countdown`` (a scheduled start only: the wait from the start gate's answer to the start
time) was added last: the codes of the records made before it keep their meaning."""


def _vector(state, name: str, size: int) -> np.ndarray | None:
    value = getattr(state, name, None)
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    return array if array.size == size else None


class StateRecorder:
    """Fixed-size table of robot states, filled from the SDK's state callback thread."""

    def __init__(self, joint_names: tuple[str, ...], capacity: int):
        n = len(joint_names)
        self.joint_names = tuple(joint_names)
        self.capacity = int(capacity)
        self._lock = threading.Lock()
        self.count = 0
        self.dropped = 0
        self.phase = 0
        self.recording = False
        f32 = np.float32
        self.received = np.full(capacity, np.nan)
        self.robot_time = np.full(capacity, np.nan)
        self.phase_code = np.zeros(capacity, dtype=np.int8)
        self.joints = {
            key: np.full((capacity, n), np.nan, dtype=f32)
            for key in (
                "position",
                "velocity",
                "torque",
                "current",
                "temperature",
                "target_position",
                "target_velocity",
            )
        }
        self.odometry = np.full((capacity, 3), np.nan, dtype=f32)
        self.center_of_mass = np.full((capacity, 3), np.nan, dtype=f32)
        self.battery = np.full((capacity, 2), np.nan, dtype=f32)
        """Voltage [V] and current [A]."""

    def start(self, phase: str = "idle") -> None:
        with self._lock:
            self.recording = True
            self.phase = PHASES.index(phase)

    def set_phase(self, phase: str) -> None:
        self.phase = PHASES.index(phase)

    def stop(self) -> None:
        with self._lock:
            self.recording = False

    def resume(self) -> None:
        """Record again after :meth:`stop`, in the phase set last (e.g. after a question was answered)."""
        with self._lock:
            self.recording = True

    def add(self, state, received: float, odometry: np.ndarray | None) -> None:
        """Store one state (called from the state callback)."""
        if not self.recording:
            return
        with self._lock:
            if self.count >= self.capacity:
                self.dropped += 1
                return
            k = self.count
            n = len(self.joint_names)
            self.received[k] = received
            stamp = getattr(state, "timestamp", None)
            if stamp is not None:
                with contextlib.suppress(TypeError, ValueError):
                    self.robot_time[k] = stamp.timestamp() if hasattr(stamp, "timestamp") else float(stamp)
            self.phase_code[k] = self.phase
            for key, table in self.joints.items():
                value = _vector(state, key, n)
                if value is not None:
                    table[k] = value
            if odometry is not None:
                self.odometry[k] = odometry
            com = _vector(state, "center_of_mass", 3)
            if com is not None:
                self.center_of_mass[k] = com
            battery = getattr(state, "battery_state", None)
            if battery is not None:
                self.battery[k] = (getattr(battery, "voltage", np.nan), getattr(battery, "current", np.nan))
            self.count += 1

    def write(self, path: Path, extra: dict | None = None) -> Path:
        """Write the recorded states; ``extra`` arrays (e.g. joint limits) are stored alongside."""
        with self._lock:
            k = self.count
            arrays = {
                "joint_names": np.array(self.joint_names),
                "phases": np.array(PHASES),
                "received": self.received[:k],
                "robot_time": self.robot_time[:k],
                "phase": self.phase_code[:k],
                "odometry": self.odometry[:k],
                "center_of_mass": self.center_of_mass[:k],
                "battery": self.battery[:k],
                "dropped": np.array(self.dropped),
                **{key: table[:k] for key, table in self.joints.items()},
                **(extra or {}),
            }
        np.savez_compressed(path, **arrays)
        return path
