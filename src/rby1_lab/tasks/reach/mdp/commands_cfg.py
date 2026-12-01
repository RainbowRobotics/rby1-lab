# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.envs.mdp.commands.commands_cfg import UniformPoseCommandCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .commands import PoseBankCommand


@configclass
class PoseBankCommandCfg(UniformPoseCommandCfg):
    """Configuration for the pose command that draws targets from a bank of reachable poses.

    See :class:`PoseBankCommand` for more details.
    """

    class_type: type[PoseBankCommand] | str = "{DIR}.commands:PoseBankCommand"

    bank_path: str = MISSING
    """Path of the pose bank written by ``tools/workspace/build_reach_bank.py``."""

    sequential: bool = False
    """Whether poses are taken in the order of the file instead of at random.

    Every environment then starts at the first pose after a reset and steps through the same
    sequence, wrapping around at its end. Use it to play a fixed list of targets. Defaults to False.
    """

    frame_body_name: str | None = None
    """Body of the asset in whose frame the poses of the file are expressed.

    The poses are converted to the root frame with the pose the body has when a command is drawn;
    the command itself is in the root frame, as for every pose command. Defaults to None, for a
    file with poses in the root frame.
    """

    body_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Position of the commanded point in the frame of :attr:`body_name` [m].

    The pose command, its metrics and visualization refer to this point, e.g. the tool centre point of a
    gripper mounted on a wrist link; its orientation is the body's. Defaults to the body origin.
    """

    ranges: UniformPoseCommandCfg.Ranges | None = None
    """Unused. Targets come from the bank instead of uniform ranges."""
