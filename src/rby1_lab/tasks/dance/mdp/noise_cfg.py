# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Noise models of the dance observations.

:func:`odometry_position_noise_std` is no configuration but stays beside :class:`OdometryErrorNoiseCfg`: it reads that
class and the term's ``drift_std`` to report how much position noise a group observes.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg

if TYPE_CHECKING:
    from isaaclab.managers import ObservationGroupCfg


@configclass
class OdometryErrorNoiseCfg(UniformNoiseCfg):
    """Measurement noise of the wheel odometry in :func:`~.observations.reference_base_pose_error`.

    Uniform noise in ``[n_min, n_max]`` on all four components ``(dx, dy, sin, cos)`` plus Gaussian noise of
    ``position_std`` on ``dx`` and ``dy`` (:func:`~.observations.odometry_error_noise`). The Gaussian is the one the
    term's ``drift_std`` puts on the measured position: an isotropic Gaussian stays the same Gaussian after the rotation
    into the measured base frame, so adding it to ``(dx, dy)`` gives the same distribution. As the term's noise it
    follows the group's ``enable_corruption``: the critic and the deterministic scripts observe without it.

    The noise is white, drawn anew at every decision. Odometry drift has no place in this observation: on the robot the
    reference path is laid out in the odometry frame, which the runtime resets at the start, so the policy tracks the
    odometry and its drift only moves the whole dance on the floor.
    """

    func: str = "{DIR}.observations:odometry_error_noise"

    n_min: torch.Tensor | float = -0.01
    n_max: torch.Tensor | float = 0.01

    position_std: float = 0.01
    """Standard deviation [m] of the Gaussian noise on ``dx`` and ``dy``. It is added whatever ``operation`` says."""


def odometry_position_noise_std(group_cfg: ObservationGroupCfg, term_name: str = "base_pose_error") -> float:
    """Standard deviation [m] of the Gaussian noise the group's base pose error term observes on ``dx`` and ``dy``.

    The term's ``drift_std`` applies whatever the group's ``enable_corruption`` says; the ``position_std`` of an
    :class:`OdometryErrorNoiseCfg` only while it is on. The uniform part of the noise is not included.

    Args:
        group_cfg: Observation group holding the term, e.g. the dance task's ``observations.policy``.
        term_name: Name of the :func:`~.observations.reference_base_pose_error` term in the group.

    Returns:
        The standard deviation of the two independent Gaussians combined, 0 for a noise-free observation.
    """
    term_cfg = getattr(group_cfg, term_name)
    std = float(term_cfg.params.get("drift_std", 0.0))
    if group_cfg.enable_corruption and isinstance(term_cfg.noise, OdometryErrorNoiseCfg):
        std = math.hypot(std, term_cfg.noise.position_std)
    return std
