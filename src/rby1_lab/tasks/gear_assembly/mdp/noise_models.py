# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation noise drawn once per episode, independently for every element of the observation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.utils import configclass
from isaaclab.utils.noise import NoiseModel, NoiseModelCfg

if TYPE_CHECKING:
    from isaaclab.utils.noise import NoiseCfg


class ResetSampledPerElementNoiseModel(NoiseModel):
    """Noise sampled at every reset, one value per observation element, held until the next reset.

    Isaac Lab's ``ResetSampledConstantNoiseModel`` draws one value per environment and adds it to all elements
    alike. This model draws each element separately, which models per-joint encoder offsets or a position error
    whose axes are independent.
    """

    def __init__(self, noise_model_cfg: NoiseModelCfg, num_envs: int, device: str):
        super().__init__(noise_model_cfg, num_envs, device)
        self._noise_cfg = noise_model_cfg.noise_cfg
        self._sampled_noise: torch.Tensor | None = None

    def _sample(self, count: int, width: int) -> torch.Tensor:
        return self._noise_cfg.func(torch.zeros((count, width), device=self._device), self._noise_cfg)

    def reset(self, env_ids: Sequence[int] | slice | None = None):
        # the element count is known only after the first observation; that call samples every environment
        if self._sampled_noise is None:
            return
        if env_ids is None:
            env_ids = slice(None)
        count = len(range(self._num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        self._sampled_noise[env_ids] = self._sample(count, self._sampled_noise.shape[1])

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        if self._sampled_noise is None:
            self._sampled_noise = self._sample(self._num_envs, data.shape[-1])
        if self._noise_cfg.operation == "add":
            return data + self._sampled_noise
        if self._noise_cfg.operation == "scale":
            return data * self._sampled_noise
        if self._noise_cfg.operation == "abs":
            return self._sampled_noise.clone()
        raise ValueError(f"Unknown operation in noise: {self._noise_cfg.operation}")


@configclass
class ResetSampledPerElementNoiseModelCfg(NoiseModelCfg):
    """Configuration of :class:`ResetSampledPerElementNoiseModel`."""

    class_type: type = ResetSampledPerElementNoiseModel

    noise_cfg: NoiseCfg = MISSING
    """Distribution the per-element noise is drawn from at every reset."""
