# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab_physx.sensors.joint_wrench.joint_wrench_sensor import JointWrenchSensor

from .support_reaction import sliding_means

if TYPE_CHECKING:
    from .support_reaction import SupportReactionSensorCfg


class SupportReactionSensor(JointWrenchSensor):
    """Joint wrench sensor that also keeps the wrench on one link over the last physics steps.

    The wrench is read on every scene update, whatever ``lazy_sensor_update`` says, because the history needs
    every physics step. A reset clears the history of the environment: steps it has not made yet count as
    zero wrench in the moving windows.
    """

    cfg: SupportReactionSensorCfg

    def __init__(self, cfg: SupportReactionSensorCfg):
        super().__init__(cfg)
        self._body_id: int = 0
        self._window: torch.Tensor | None = None
        self._cursor: int = 0

    @property
    def history(self) -> torch.Tensor:
        """Wrench on the link (force [N], torque [N·m]) of the kept steps, oldest first, shape ``(num_envs, H, 6)``."""
        return torch.roll(self._window, -self._cursor, dims=1)

    @property
    def window_means(self) -> torch.Tensor:
        """Moving averages of :attr:`history` over ``window_steps``, shape ``(num_envs, H - window_steps + 1, 6)``."""
        return sliding_means(self.history, self.cfg.window_steps)

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None) -> None:
        super().reset(env_ids, env_mask)
        if self._window is None:
            return
        if env_mask is not None:
            env_ids = wp.to_torch(env_mask).nonzero().squeeze(-1)
        elif env_ids is None:
            env_ids = slice(None)
        self._window[env_ids] = 0.0

    def update(self, dt: float, force_recompute: bool = False):
        super().update(dt, force_recompute=True)
        if self._window is None:
            return
        self._window[:, self._cursor, :3] = self._data.force.torch[:, self._body_id]
        self._window[:, self._cursor, 3:] = self._data.torque.torch[:, self._body_id]
        self._cursor = (self._cursor + 1) % self.cfg.history_steps

    def _initialize_impl(self) -> None:
        super()._initialize_impl()
        if not 1 <= self.cfg.window_steps <= self.cfg.history_steps:
            raise ValueError(f"window_steps {self.cfg.window_steps} must be within 1..{self.cfg.history_steps}.")
        self._body_id = self.body_names.index(self.cfg.body_name)
        self._window = torch.zeros(self._num_envs, self.cfg.history_steps, 6, device=self._device)
        self._cursor = 0
