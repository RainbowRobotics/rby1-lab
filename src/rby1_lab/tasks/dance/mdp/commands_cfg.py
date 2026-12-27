# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.managers import CommandTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .commands import MotionPhaseCommand


@configclass
class MotionPhaseCommandCfg(CommandTermCfg):
    """Configuration of the command that plays a reference motion against the episode clock.

    See :class:`MotionPhaseCommand` for more details.
    """

    class_type: type[MotionPhaseCommand] | str = "{DIR}.commands:MotionPhaseCommand"

    asset_name: str = MISSING
    """Name of the robot in the scene."""

    motion_file: str = MISSING
    """Reference motion file; see :class:`~.motion.DanceMotion` for the format."""

    robot_model: str = "m_v1.2"
    """Hardware version of the robot in the scene, a key of ``rby1_lab.assets.rby1_models.MODELS``. The motion must
    have been made for it (its metadata ``robot_model``; a motion that names none is Model M v1.2's): another
    version's joint ranges, link lengths and ratings differ, so its motion is refused."""

    joint_names: list[str] = MISSING
    """Robot joints the motion is tracked on (regular expressions); resolved in articulation order."""

    body_names: list[str] = MISSING
    """Bodies tracked as keypoints, in the base frame. They must be in the motion file."""

    reference_offsets: tuple[float, ...] = (0.0, 0.1, 0.2, 0.5)
    """Times ahead of the command time at which the reference is observed [s]."""

    resampling_time_range: tuple[float, float] = (1.0e6, 1.0e6)
    """Never resample within an episode: the reference is a function of the episode clock."""


"""Reference-state start of an episode is set by the event :func:`~.events.reset_to_reference`."""
