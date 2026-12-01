# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Zero-moment point of the dancing robot from the reaction its base takes from the ground.

The dance robot stands on a planar joint chain instead of wheels. The wrench that chain puts on the
``base`` link is what the floor would put on the wheels (minus the weight: gravity is off in the
task), so the zero-moment point follows from it without any model of how the links move.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors.joint_wrench import JointWrenchSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

    from .support_reaction_sensor import SupportReactionSensor

GRAVITY = 9.81
"""Gravitational acceleration [m/s^2]."""

SUPPORT_CARRIER_BODIES = ("base_root", "base_dummy_x", "base_dummy_y")
"""Bodies of the planar joint chain that carries ``base`` in the dance assets (``tools/assets/build_rby1_usd.py``),
1 kg each. They stand in for the floor, so the support wrench does not carry them."""


@configclass
class SupportReactionSensorCfg(JointWrenchSensorCfg):
    """Configuration of :class:`SupportReactionSensor`."""

    class_type: type[SupportReactionSensor] | str = "{DIR}.support_reaction_sensor:SupportReactionSensor"

    body_name: str = "base"
    """Link whose incoming joint wrench is the support reaction."""

    history_steps: int = 1
    """Number of physics steps the sensor keeps. With the decimation of the environment plus ``window_steps - 1``,
    a term read once per environment step sees every window that ends in that step."""

    window_steps: int = 1
    """Length of the moving average over the kept steps, at most ``history_steps``. The wrench of one physics
    step carries the solver's step-to-step ripple; an average over the whole environment step hides peaks
    that last a few tens of milliseconds."""


class StepHistory:
    """The last ``length`` samples of a per-environment signal, kept in a ring buffer and read oldest first.

    Every environment writes on the same step, so one cursor serves all of them. :meth:`clear` zeroes the samples of
    some environments: until they have written ``length`` new ones, the missing steps read as zero.
    """

    def __init__(self, num_envs: int, length: int, width: int, device: str | torch.device = "cpu"):
        if length < 1 or width < 1:
            raise ValueError(f"A step history needs a positive length and width, got {length} and {width}.")
        self._buffer = torch.zeros(num_envs, length, width, device=device)
        self._cursor = 0

    @property
    def length(self) -> int:
        """Number of samples kept."""
        return self._buffer.shape[1]

    @property
    def ordered(self) -> torch.Tensor:
        """The kept samples, oldest first, shape ``(num_envs, length, width)``. A new tensor."""
        return torch.roll(self._buffer, -self._cursor, dims=1)

    def write(self, *blocks: torch.Tensor) -> None:
        """Store one sample of every environment, replacing the oldest.

        Args:
            blocks: Parts of the sample, shape ``(num_envs, w_i)`` each, that fill its ``width`` columns in order;
                passing parts spares the caller a concatenation on every step.

        Raises:
            ValueError: The parts do not add up to ``width`` columns; the history is left as it was.
        """
        width = self._buffer.shape[-1]
        # checked before any copy: a refused sample must not leave a partial one in the oldest slot
        columns = sum(block.shape[-1] for block in blocks)
        if columns != width:
            raise ValueError(f"A sample needs {width} columns, got {columns}.")
        slot = self._buffer[:, self._cursor]
        start = 0
        for block in blocks:
            stop = start + block.shape[-1]
            slot[:, start:stop] = block
            start = stop
        self._cursor = (self._cursor + 1) % self.length

    def clear(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        """Zero the samples of these environments (all with None)."""
        if env_ids is None:
            env_ids = slice(None)
        elif not isinstance(env_ids, slice | torch.Tensor):
            # a tuple index would address one environment's sample slot instead of several environments
            env_ids = torch.as_tensor(list(env_ids), dtype=torch.long, device=self._buffer.device)
        self._buffer[env_ids] = 0.0


def sliding_means(history: torch.Tensor, window: int) -> torch.Tensor:
    """Means of every run of ``window`` consecutive samples.

    Args:
        history: Samples in time order, shape ``(N, H, D)``.
        window: Length of the runs, at most ``H``.

    Returns:
        The means, shape ``(N, H - window + 1, D)``; the last one covers the newest samples.
    """
    total = torch.cumsum(history, dim=1)
    total = torch.cat((torch.zeros_like(total[:, :1]), total), dim=1)
    return (total[:, window:] - total[:, :-window]) / window


def zero_moment_point(
    force: torch.Tensor, torque: torch.Tensor, com: torch.Tensor, mass: torch.Tensor, gravity: float = GRAVITY
) -> torch.Tensor:
    """Zero-moment point on the ground from the support wrench of a robot simulated without gravity.

    All vectors are in one frame whose z axis is vertical and whose origin is on the ground. The weight
    the simulation leaves out is added: ``F = f + M g z``, ``T = tau + c x (M g z)``; the point is
    ``(-T_y / F_z, T_x / F_z)``.

    Args:
        force: Force on the supported body [N], shape ``(..., 3)``.
        torque: Torque on it about the origin [N·m], shape ``(..., 3)``.
        com: Center of mass of everything the wrench carries [m], broadcastable to ``(..., 3)``.
        mass: Mass of that [kg], broadcastable to ``(...)``.
        gravity: Gravitational acceleration [m/s^2].

    Returns:
        The zero-moment point [m], shape ``(..., 2)``.
    """
    weight = mass * gravity
    vertical = force[..., 2] + weight
    x = (-torque[..., 1] + weight * com[..., 0]) / vertical
    y = (torque[..., 0] + weight * com[..., 1]) / vertical
    return torch.stack((x, y), dim=-1)


def support_edge_distances(point: torch.Tensor, polygon: Sequence[tuple[float, float]]) -> torch.Tensor:
    """Distances [m] of points to the edges of a convex polygon, positive on the inner side.

    Args:
        point: Points [m], shape ``(..., 2)``.
        polygon: Vertices of the polygon [m], counterclockwise.

    Returns:
        One distance per edge, shape ``(..., E)``. A point is inside when all are positive; the smallest is
        its margin to the boundary while it is inside.
    """
    start = torch.tensor(polygon, dtype=point.dtype, device=point.device)
    edge = torch.roll(start, -1, dims=0) - start
    normal = torch.stack((-edge[:, 1], edge[:, 0]), dim=1) / torch.linalg.norm(edge, dim=1, keepdim=True)
    return ((point.unsqueeze(-2) - start) * normal).sum(dim=-1)


def support_load_index(
    body_names: Sequence[str], body_name: str = "base", carriers: Sequence[str] = SUPPORT_CARRIER_BODIES
) -> int:
    """Index of the supported link in the articulation's bodies; it and every body after it are its load.

    The zero-moment point weighs the bodies from this index on, so only the ``carriers`` may come before it. That
    every body after it hangs from it is not checked: it would not hold if a carrier held another body as well.

    Args:
        body_names: Bodies of the articulation, in its order.
        body_name: The link that takes the support wrench.
        carriers: Bodies allowed before it, left out of the load.

    Raises:
        ValueError: The link is missing, or another body comes before it and would be left out of the load.
    """
    names = list(body_names)
    if body_name not in names:
        raise ValueError(f"The articulation has no body {body_name!r} to take the support wrench.")
    index = names.index(body_name)
    others = [name for name in names[:index] if name not in carriers]
    if others:
        raise ValueError(
            f"Bodies {others} come before {body_name!r} and would be left out of the supported mass;"
            f" only the carriers {tuple(carriers)} may."
        )
    return index


def _support_mass(sensor: SupportReactionSensor, asset: Articulation):
    """Mass [kg], shape ``(N,)``, and center of mass in the base frame [m], shape ``(N, 3)``, of the base's load."""
    # checked on every call: a rebuilt asset with another body order would otherwise weigh the wrong bodies silently
    base_id = support_load_index(asset.body_names, sensor.cfg.body_name)
    mass = asset.data.body_mass.torch[:, base_id:]
    total = mass.sum(dim=1)
    com_w = torch.sum(asset.data.body_com_pos_w.torch[:, base_id:] * mass.unsqueeze(-1), dim=1) / total.unsqueeze(-1)
    com_b = quat_apply_inverse(
        asset.data.body_quat_w.torch[:, base_id], com_w - asset.data.body_pos_w.torch[:, base_id]
    )
    return total, com_b


def support_zmp_windows(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg | None = None, asset_cfg: SceneEntityCfg | None = None
) -> torch.Tensor:
    """Zero-moment points of the robot [m] in the frame of its base link, one per moving window, shape ``(N, K, 2)``.

    Uses the wrenches of the windows of the scene's :class:`SupportReactionSensor`, oldest first, and the
    center of mass of the sensor's link and every link after it. The bodies before it may only be the planar
    chain that carries the base (:data:`SUPPORT_CARRIER_BODIES`, 1 kg each), which is left out; see
    :func:`support_load_index`. Every window uses the center of mass at the time of the call, which moves little
    over the steps the sensor keeps.
    """
    sensor: SupportReactionSensor = env.scene[(sensor_cfg or SceneEntityCfg("support_reaction")).name]
    asset: Articulation = env.scene[(asset_cfg or SceneEntityCfg("robot")).name]
    total, com_b = _support_mass(sensor, asset)
    wrench = sensor.window_means
    return zero_moment_point(wrench[..., :3], wrench[..., 3:], com_b.unsqueeze(1), total.unsqueeze(1))
