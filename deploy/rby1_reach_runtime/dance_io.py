# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Robot connection for dances: torso, both arms and head by joint position, the base by SE(2) velocity.

It reuses :class:`~.robot_io.RobotIO` for power, parameters and the state stream, and adds what a dance
needs: all four joint groups, the mobility command and the odometry. Every streamed command carries the
body, head and mobility components, because the controller fixes the components of a stream with its
first command; the mobility part has a short hold time, so the base stops soon if the stream stops.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .contract import ContractError
from .dance_contract import JOINT_GROUPS, UNVERSIONED_ROBOT_REPORTS, DanceContract, hardware_version
from .kinematics import RobotKinematics
from .robot_io import RobotError, RobotIO

MOVING_LINK_PREFIXES = ("link_right_arm_", "link_left_arm_", "ee_", "link_head_")
"""Links that move in a dance; the clearance check takes only pairs with one of them (see :func:`dance_kinematics`)."""


def dance_kinematics(dynamics, robot_joint_names: Sequence[str]) -> RobotKinematics:
    """Link clearance and joint ranges of a dance from an ``rby1_sdk.dynamics`` robot model of all robot joints.

    The one link set of a dance: the runtime checks the measured posture with it (:meth:`DanceRobotIO.kinematics`)
    and ``tools/check_motion_clearance.py`` the reference motion, so both look at the same link pairs.

    The clearance is taken between an arm link and the other links with collision capsules: the torso without
    torso_3 and both arms up to link_*_arm_5, whose capsule also spans arm_6 and the gripper. The head, the base
    and torso_3 have none, so the ``link_head_`` prefix finds no pair with the Model A and M descriptions of v1.2.
    """
    return RobotKinematics(
        dynamics,
        tuple(robot_joint_names),
        "base",
        "link_right_arm_6",
        "link_torso_5",
        moving_link_prefixes=MOVING_LINK_PREFIXES,
    )


@dataclass
class DanceSnapshot:
    """One robot state."""

    position: np.ndarray
    velocity: np.ndarray
    reference: np.ndarray
    torque: np.ndarray | None
    odometry: np.ndarray | None
    """Base pose ``(x, y, yaw)`` from the wheel odometry [m, m, rad], or None if the robot does not report it."""
    received: float
    count: int
    manager_state: str
    control_state: str


class DanceRobotIO(RobotIO):
    """Connection to one robot for a dance bundle."""

    def __init__(
        self,
        sdk,
        address: str,
        contract: DanceContract,
        now: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        robot_model: str | None = None,
        robot_model_version: str | None = None,
    ):
        """
        Args:
            robot_model: Model of the robot (``"m"``, ``"a"``) if it differs from the bundle's.
            robot_model_version: Hardware version of the robot (``"v1.3"``) as the operator states it, for a robot
                that reports none (:data:`~.dance_contract.UNVERSIONED_ROBOT_REPORTS`).
        """
        self._sdk = sdk
        self._address = address
        self._contract = contract
        self._robot_model = (robot_model or contract.robot_model).upper()
        self._stated_model_version = robot_model_version
        self._robot_model_version: str | None = None
        self.reported_model_version: str | None = None
        """Hardware version the connected robot reported, as it reported it (before :meth:`connect`: None)."""
        self._now = now
        self._sleep = sleep
        self._robot = None
        self._stream = None
        self._lock = threading.Lock()
        self._snapshot = None
        self._count = 0
        self._changed_parameters: dict[str, str] = {}
        self._groups: dict[str, np.ndarray] = {}
        self.robot_joint_names: tuple[str, ...] = ()
        self.dance_ids = np.zeros(0, dtype=np.int64)
        """Robot indices of the contract's joints, in contract order."""
        self.recorder = None
        """A :class:`~.state_recorder.StateRecorder` that receives every state, if set."""

    def connect(self) -> None:
        robot = self._sdk.create_robot(self._address, self._robot_model.lower())
        if not robot.connect():
            raise RobotError(f"Could not connect to the robot at {self._address}.")
        self._robot = robot
        info = robot.get_robot_info()
        reported = str(info.robot_model_name)
        if reported.lower() != self._robot_model.lower():
            raise ContractError(
                f"The robot at {self._address} reports model '{reported}', not '{self._robot_model}'."
                " Pass the robot's model with --robot-model."
            )
        self.reported_model_version = str(getattr(info, "robot_model_version", ""))
        self._require_bundle_hardware_version()
        model = robot.model()
        self.robot_joint_names = tuple(model.robot_joint_names)
        self._groups = {name: np.array(getattr(model, f"{name}_idx")) for name in JOINT_GROUPS}
        self._groups["mobility"] = np.array(model.mobility_idx)
        missing = [name for name in self._contract.joint_names if name not in self.robot_joint_names]
        if missing:
            raise ContractError(f"The robot has no joints {missing}.")
        self.dance_ids = np.array([self.robot_joint_names.index(name) for name in self._contract.joint_names])
        commanded = np.concatenate([self._groups[name] for name in JOINT_GROUPS])
        if sorted(commanded.tolist()) != sorted(self.dance_ids.tolist()):
            raise ContractError("The contract's joints are not exactly the robot's torso, arms and head.")
        self._commanded_group = "dance"

    def _require_bundle_hardware_version(self) -> None:
        """Refuse a robot of another hardware version than the bundle's.

        A bundle made for another version would run without any other check noticing: the joints have the same
        names, but the wrist's axes, ranges and link lengths differ. The robot's own report decides; the operator's
        statement counts only where the robot reports none.
        """
        bundle = self._contract.robot_model_version
        reported, stated = self.reported_model_version, self._stated_model_version
        if stated is not None and hardware_version(stated) is None:
            raise ContractError(f"--robot-model-version '{stated}' is not a hardware version such as 'v1.2'.")
        if reported.strip() in UNVERSIONED_ROBOT_REPORTS:
            if stated is None:
                raise ContractError(
                    f"The robot at {self._address} reports no hardware version ('{reported}'), so the bundle's"
                    f" {bundle} cannot be checked against it. Look up the robot's hardware version and pass it with"
                    " --robot-model-version."
                )
            robot_version = stated
        elif hardware_version(reported) is None:
            raise ContractError(
                f"The robot at {self._address} reports the hardware version '{reported}', which is none."
            )
        elif stated is not None and hardware_version(stated) != hardware_version(reported):
            raise ContractError(
                f"The robot at {self._address} reports hardware version {reported}; --robot-model-version says"
                f" {stated}. Leave the option out for a robot that reports its version."
            )
        else:
            robot_version = reported
        if hardware_version(robot_version) != hardware_version(bundle):
            raise ContractError(
                f"The bundle is for hardware version {bundle}, the robot at {self._address} is {robot_version}: wrist"
                " axes, joint ranges and link lengths differ between versions. Use a bundle made for"
                f" {robot_version} (retargeted and trained with that version's URDF and task)."
            )
        self._robot_model_version = robot_version

    @property
    def robot_model_version(self) -> str | None:
        """Hardware version of the connected robot that the bundle was checked against: the robot's report, or the
        operator's statement for a robot that reports none. None before :meth:`connect`."""
        return self._robot_model_version

    @property
    def stated_model_version(self) -> str | None:
        """Hardware version the operator stated (``--robot-model-version``), or None."""
        return self._stated_model_version

    @property
    def groups(self) -> dict[str, np.ndarray]:
        return self._groups

    @property
    def robot_model(self) -> str:
        """Model of the connected robot (``"A"`` or ``"M"``), which may differ from the bundle's."""
        return self._robot_model

    def kinematics(self) -> RobotKinematics:
        """Link clearance and joint ranges from the robot's own model, with the link set of :func:`dance_kinematics`.

        A robot description with tools mounted can have more moving joints than the robot state (gripper
        fingers on Model A); the SDK cannot build its dynamics model from it, so those joints are fixed.
        """
        try:
            dynamics = self._robot.get_dynamics()
        except RuntimeError:
            description = self._robot.get_robot_model()
            for name, kind in re.findall(r'<joint\s+name="([^"]+)"\s+type="([^"]+)"', description):
                if kind != "fixed" and name not in self.robot_joint_names:
                    description = re.sub(
                        rf'(<joint\s+name="{re.escape(name)}"\s+type=")[^"]+(")', r"\1fixed\2", description
                    )
            robot_class = getattr(self._sdk.dynamics, f"Robot_{len(self.robot_joint_names)}")
            dynamics = robot_class(self._sdk.dynamics.load_robot_from_urdf_data(description, "base"))
        return dance_kinematics(dynamics, self.robot_joint_names)

    def start_state_updates(self, rate: float | None = None) -> None:
        self._robot.start_state_update(self._on_state, float(rate or 200.0))

    def _on_state(self, state, manager_state=None) -> None:
        odometry = None
        matrix = getattr(state, "odometry", None)
        if matrix is not None:
            m = np.asarray(matrix, dtype=np.float64)
            odometry = np.array([m[0, 2], m[1, 2], math.atan2(m[1, 0], m[0, 0])])
        snapshot = DanceSnapshot(
            position=np.array(state.position, dtype=np.float64),
            velocity=np.array(state.velocity, dtype=np.float64),
            reference=np.array(state.target_position, dtype=np.float64),
            torque=np.array(state.torque, dtype=np.float64) if hasattr(state, "torque") else None,
            odometry=odometry,
            received=self._now(),
            count=0,
            manager_state=manager_state.state.name if manager_state is not None else "Unknown",
            control_state=manager_state.control_state.name if manager_state is not None else "Unknown",
        )
        with self._lock:
            self._count += 1
            snapshot.count = self._count
            self._snapshot = snapshot
        recorder = self.recorder
        if recorder is not None:
            recorder.add(state, snapshot.received, odometry)

    def reset_odometry(self) -> None:
        """Make the current base pose the origin of the odometry."""
        if not self._robot.reset_odometry(0.0, np.zeros(2)):
            raise RobotError("The robot refused to reset its odometry.")

    """
    Commands.
    """

    def _component_command(self, joint_position: np.ndarray, se2: np.ndarray | None, minimum_time: float):
        sdk, contract = self._sdk, self._contract
        index = {name: i for i, name in enumerate(contract.joint_names)}

        def joint_position_command(group: str):
            ids = self._groups[group]
            local = [index[self.robot_joint_names[i]] for i in ids]
            return (
                sdk.JointPositionCommandBuilder()
                .set_command_header(sdk.CommandHeaderBuilder().set_control_hold_time(contract.control_hold_time))
                .set_minimum_time(minimum_time)
                .set_position(np.ascontiguousarray(joint_position[ids], dtype=np.float64))
                .set_velocity_limit(np.ascontiguousarray(contract.velocity_limit[local]))
                .set_acceleration_limit(np.ascontiguousarray(contract.acceleration_limit[local]))
            )

        body = (
            sdk.BodyComponentBasedCommandBuilder()
            .set_torso_command(joint_position_command("torso"))
            .set_right_arm_command(joint_position_command("right_arm"))
            .set_left_arm_command(joint_position_command("left_arm"))
        )
        component = (
            sdk.ComponentBasedCommandBuilder()
            .set_body_command(body)
            .set_head_command(sdk.HeadCommandBuilder(joint_position_command("head")))
        )
        if se2 is not None:
            mobility = (
                sdk.SE2VelocityCommandBuilder()
                .set_command_header(sdk.CommandHeaderBuilder().set_control_hold_time(contract.se2_hold_time))
                .set_minimum_time(contract.se2_minimum_time)
                .set_velocity(np.ascontiguousarray(se2[:2], dtype=np.float64), float(se2[2]))
                .set_acceleration_limit(
                    np.ascontiguousarray(contract.se2_acceleration_limit[:2]), float(contract.se2_acceleration_limit[2])
                )
            )
            component = component.set_mobility_command(sdk.MobilityCommandBuilder(mobility))
        return sdk.RobotCommandBuilder().set_command(component)

    def move_to_posture(self, joint_position: np.ndarray, duration: float, check=None) -> None:
        """Move torso, arms and head to a posture (robot order) and wait; the base does not move."""
        handler = self._robot.send_command(self._component_command(joint_position, None, duration), 1)
        try:
            while not handler.is_done():
                snapshot = self.snapshot()
                if check is not None and snapshot is not None:
                    check(snapshot)
                self._sleep(0.02)
        except BaseException:
            handler.cancel()
            raise
        finish_code = handler.get().finish_code
        if finish_code != self._sdk.RobotCommandFeedback.FinishCode.Ok:
            raise RobotError(f"The posture motion ended with {finish_code.name}.")

    def send_dance(self, joint_position: np.ndarray, se2: np.ndarray) -> None:
        """Stream one command: joint targets of all robot joints (robot order) and the base velocity (vx, vy, wz)."""
        self._stream.send_command(self._component_command(joint_position, se2, self._contract.minimum_time))

    def stop_base(self, joint_position: np.ndarray) -> None:
        """Send zero base velocity with the joints held, e.g. before cancelling the stream."""
        if self._stream is not None:
            self._stream.send_command(self._component_command(joint_position, np.zeros(3), self._contract.minimum_time))
