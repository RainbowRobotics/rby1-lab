# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Everything that talks to the robot through rby1-sdk.

The module does not import ``rby1_sdk``. The SDK module is passed in, so the same code runs against
the robot, against the vendor simulator, and against the fake robot of the tests.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .contract import Contract, ContractError
from .kinematics import RobotKinematics

CUTOFF_FREQUENCY_PARAMETER = "joint_position_command.cutoff_frequency"
"""Robot parameter of the low-pass filter on joint position commands [Hz]."""


class RobotError(RuntimeError):
    """Raised when the robot refuses a request or is not in the state a step needs."""


@dataclass
class RobotSnapshot:
    """One robot state as received from the state stream."""

    position: np.ndarray
    """Measured joint positions in robot order [rad]."""
    velocity: np.ndarray
    """Measured joint velocities in robot order [rad/s]."""
    reference: np.ndarray
    """Joint position reference of the controller in robot order [rad]."""
    received: float
    """Time the state arrived, on the clock given to :class:`RobotIO` [s]."""
    count: int
    """Number of states received so far."""
    manager_state: str
    """State of the control manager, e.g. ``"Enabled"`` or ``"MajorFault"``."""
    control_state: str
    """Execution state of the control manager, e.g. ``"Idle"`` or ``"Executing"``."""
    time_scale: float
    """Time scale of the control manager. Motions run slower than commanded below 1."""
    torque: np.ndarray | None = None
    """Measured joint torques in robot order [N*m], if the state carries them."""


class RobotIO:
    """Connection to one robot: state stream, parameters, posture moves and the command stream."""

    def __init__(
        self,
        sdk,
        address: str,
        contract: Contract,
        now: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        robot_model: str | None = None,
    ):
        self._sdk = sdk
        self._address = address
        self._contract = contract
        self._robot_model = robot_model or contract.robot_model
        self._now = now
        self._sleep = sleep
        self._robot = None
        self._stream = None
        self._lock = threading.Lock()
        self._snapshot: RobotSnapshot | None = None
        self._count = 0
        self._changed_parameters: dict[str, str] = {}
        self._groups: dict[str, np.ndarray] = {}

    """
    Connection.
    """

    def connect(self) -> None:
        """Connect and check that the robot is the model that was asked for and can run the bundle.

        The bundle is re-indexed to the joint order of the robot if the robot is another model
        than the one the policy was trained on; see :attr:`contract`.
        """
        robot = self._sdk.create_robot(self._address, self._robot_model.lower())
        if not robot.connect():
            raise RobotError(f"Could not connect to the robot at {self._address}.")
        self._robot = robot
        reported = str(robot.get_robot_info().robot_model_name)
        if reported.lower() != self._robot_model.lower():
            raise ContractError(
                f"The robot at {self._address} reports model '{reported}', not '{self._robot_model}'."
                " Pass the robot's model with --robot-model."
            )
        model = robot.model()
        joint_names = tuple(model.robot_joint_names)
        if joint_names != self._contract.joint_names:
            self._contract = self._contract.for_robot(self._robot_model.upper(), joint_names)
        groups = {
            "torso": np.array(model.torso_idx),
            "right_arm": np.array(model.right_arm_idx),
            "left_arm": np.array(model.left_arm_idx),
        }
        arm_ids = self._contract.arm_ids
        commanded = [name for name, ids in groups.items() if np.array_equal(ids, arm_ids)]
        if len(commanded) != 1 or commanded[0] == "torso":
            raise ContractError(f"The commanded joints {self._contract.arm_joint_names} are not one arm of the robot.")
        self._groups = groups
        self._commanded_group = commanded[0]

    @property
    def contract(self) -> Contract:
        """The bundle's contract in the joint order of the connected robot."""
        return self._contract

    @contract.setter
    def contract(self, contract: Contract) -> None:
        self._contract = contract

    def disconnect(self) -> None:
        """Stop the state stream and close the connection."""
        if self._robot is not None:
            self.stop_state_updates()
            self._robot.disconnect()
            self._robot = None

    @property
    def held_ids(self) -> np.ndarray:
        """Indices of the joints that are commanded to hold the trained posture."""
        return np.concatenate([ids for name, ids in self._groups.items() if name != self._commanded_group])

    def describe(self) -> dict:
        """Return the static information the robot reports about itself."""
        info = self._robot.get_robot_info()
        return {
            "address": self._address,
            "robot_version": info.robot_version,
            "robot_model_name": info.robot_model_name,
            "robot_model_version": info.robot_model_version,
            "sdk_version": info.sdk_version,
            "sdk_commit_id": info.sdk_commit_id,
            "degree_of_freedom": info.degree_of_freedom,
            "joints": [
                {
                    "name": joint.name,
                    "product_name": joint.product_name,
                    "firmware_version": joint.firmware_version,
                    "has_brake": joint.has_brake,
                }
                for joint in info.joint_infos
            ],
        }

    def kinematics(self) -> RobotKinematics:
        """Return forward kinematics and link clearance from the model loaded on the robot.

        A robot description with tools mounted can have more moving joints than the robot state,
        e.g. gripper fingers. The SDK cannot build its dynamics model from such a description, so
        the joints that are not part of the robot state are fixed where they are described.
        """
        contract = self._contract
        try:
            dynamics = self._robot.get_dynamics()
        except RuntimeError:
            description = self._robot.get_robot_model()
            for name, kind in re.findall(r'<joint\s+name="([^"]+)"\s+type="([^"]+)"', description):
                if kind != "fixed" and name not in contract.joint_names:
                    description = re.sub(
                        rf'(<joint\s+name="{re.escape(name)}"\s+type=")[^"]+(")', r"\1fixed\2", description
                    )
            robot_class = getattr(self._sdk.dynamics, f"Robot_{len(contract.joint_names)}")
            dynamics = robot_class(self._sdk.dynamics.load_robot_from_urdf_data(description, contract.command_frame))
        # links that move with the commanded arm, e.g. link_right_arm_3, ee_right, ee_finger_r1
        side = self._commanded_group.split("_")[0]
        moving = (f"link_{side}_arm_", f"ee_{side}", f"ee_finger_{side[0]}")
        return RobotKinematics(
            dynamics,
            contract.joint_names,
            contract.command_frame,
            contract.command_body,
            contract.policy_frame,
            moving_link_prefixes=moving,
            body_offset=contract.command_body_offset,
        )

    """
    State.
    """

    def start_state_updates(self, rate: float | None = None) -> None:
        """Start receiving robot states at a rate [Hz]. Defaults to the policy rate."""
        self._robot.start_state_update(self._on_state, float(rate or self._contract.rate))

    def stop_state_updates(self) -> None:
        """Stop receiving robot states."""
        self._robot.stop_state_update()

    def snapshot(self) -> RobotSnapshot | None:
        """Return the newest robot state, or None if none has arrived yet."""
        with self._lock:
            return self._snapshot

    def wait_for_state(self, timeout: float = 3.0) -> RobotSnapshot:
        """Return the next robot state that arrives."""
        with self._lock:
            start_count = self._count
        deadline = self._now() + timeout
        while self._now() < deadline:
            with self._lock:
                if self._count > start_count:
                    return self._snapshot
            self._sleep(0.002)
        raise RobotError(f"No robot state arrived within {timeout} s.")

    def _on_state(self, state, manager_state=None) -> None:
        # runs on a thread of the SDK: copy what is needed and return
        snapshot = RobotSnapshot(
            position=np.array(state.position, dtype=np.float64),
            velocity=np.array(state.velocity, dtype=np.float64),
            reference=np.array(state.target_position, dtype=np.float64),
            torque=np.array(state.torque, dtype=np.float64) if hasattr(state, "torque") else None,
            received=self._now(),
            count=0,
            manager_state=manager_state.state.name if manager_state is not None else "Unknown",
            control_state=manager_state.control_state.name if manager_state is not None else "Unknown",
            time_scale=float(manager_state.time_scale) if manager_state is not None else float("nan"),
        )
        with self._lock:
            self._count += 1
            snapshot.count = self._count
            self._snapshot = snapshot

    """
    Power, servo and control manager.
    """

    def control_readiness(self, power: str, servo: str) -> list[str]:
        """Return what keeps the robot from accepting motion commands. Empty when it is ready."""
        problems = []
        if not self._robot.is_power_on(power):
            problems.append(f"power is off for devices matching '{power}'")
        if not self._robot.is_servo_on(servo):
            problems.append(f"servo is off for joints matching '{servo}'")
        state = self._robot.get_control_manager_state()
        if state.state != self._sdk.ControlManagerState.State.Enabled:
            problems.append(f"the control manager is {state.state.name}, not Enabled")
        return problems

    def bring_up(self, power: str, servo: str, reset_fault: bool = False) -> None:
        """Power on, servo on and enable the control manager.

        A control manager fault is cleared only with ``reset_fault``. A fault has a cause, and the
        person at the robot decides whether it is safe to continue.
        """
        robot = self._robot
        if not robot.is_power_on(power) and not robot.power_on(power):
            raise RobotError(f"Could not power on devices matching '{power}'.")
        if not robot.is_servo_on(servo) and not robot.servo_on(servo):
            raise RobotError(f"Could not servo on joints matching '{servo}'.")
        states = self._sdk.ControlManagerState.State
        state = robot.get_control_manager_state().state
        if state in (states.MajorFault, states.MinorFault):
            if not reset_fault:
                raise RobotError(f"The control manager is in {state.name}. Find the cause, then pass --reset-fault.")
            if not robot.reset_fault_control_manager():
                raise RobotError("Could not reset the control manager fault.")
        if not robot.enable_control_manager():
            raise RobotError("Could not enable the control manager.")

    """
    Parameters.
    """

    def read_parameters(self) -> dict[str, str]:
        """Return all parameters of the robot as the strings the robot reports."""
        return {name: self._robot.get_parameter(name) for name, _ in self._robot.get_parameter_list()}

    def get_parameter(self, name: str) -> str:
        """Return one parameter of the robot."""
        return self._robot.get_parameter(name)

    def set_parameter_temporarily(self, name: str, value: str) -> None:
        """Set a parameter without storing it on the robot. :meth:`restore_parameters` undoes it."""
        if name not in self._changed_parameters:
            self._changed_parameters[name] = self._robot.get_parameter(name)
        if not self._robot.set_parameter(name, value, False):
            raise RobotError(f"The robot refused to set parameter '{name}' to {value}.")

    def restore_parameters(self) -> list[str]:
        """Set every temporarily changed parameter back. Returns the names that could not be restored."""
        failed = []
        for name, value in list(self._changed_parameters.items()):
            if self._robot.set_parameter(name, value, False):
                del self._changed_parameters[name]
            else:
                failed.append(name)
        return failed

    """
    Motion.
    """

    def move_to_posture(
        self,
        joint_position: np.ndarray,
        duration: float,
        check: Callable[[RobotSnapshot], None] | None = None,
    ) -> None:
        """Move torso and arms to a posture and wait until the motion finished.

        Args:
            joint_position: Posture of all robot joints in robot order [rad]. Only torso and arms move.
            duration: Minimum duration of the motion [s].
            check: Called with the newest robot state while the robot moves. If it raises, the
                motion is cancelled and the exception propagates.
        """
        handler = self._robot.send_command(self._body_command(joint_position, minimum_time=duration), 1)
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

    def open_stream(self) -> None:
        """Open the command stream."""
        self._stream = self._robot.create_command_stream(1)

    @property
    def commanded_group(self) -> str:
        """Body group of the commanded arm, e.g. ``"right_arm"``."""
        return self._commanded_group

    @property
    def impedance_mode(self) -> bool:
        """Whether the commanded arm is driven by the joint impedance controller."""
        return getattr(self._contract, "controller", "position") == "impedance"

    def send(self, joint_position: np.ndarray) -> np.ndarray | None:
        """Stream one command for torso and arms.

        In joint impedance mode the commanded arm gets a joint impedance command and torso and other
        arm joint position commands.

        Args:
            joint_position: Targets of all robot joints in robot order [rad]. Only torso and arms are sent.

        Returns:
            In joint impedance mode the reference the controller generated for the commanded arm, from
            the command feedback (the state's ``target_position`` is the measured position in that
            mode), in the order of the commanded joints; otherwise, or while the feedback carries no
            valid reference yet, None.
        """
        impedance = self.impedance_mode
        feedback = self._stream.send_command(
            self._body_command(joint_position, minimum_time=self._contract.minimum_time, impedance=impedance)
        )
        if not impedance:
            return None
        return impedance_reference(feedback, self._commanded_group)

    def hold_in_position(self, joint_position: np.ndarray) -> None:
        """Send one joint position command for all groups on the open stream, e.g. before cancelling it.

        Ends a joint impedance command with the arm held by the position servo where it is.
        """
        if self._stream is None:
            return
        self._stream.send_command(self._body_command(joint_position, minimum_time=self._contract.minimum_time))

    def cancel_stream(self, timeout: float = 2.0) -> bool:
        """Cancel the command stream and wait for the controller to become idle.

        Returns:
            Whether the controller reported idle within the timeout.
        """
        if self._stream is None:
            return True
        self._stream.cancel()
        self._stream = None
        idle = self._sdk.ControlManagerState.ControlState.Idle
        deadline = self._now() + timeout
        while self._now() < deadline:
            if self._robot.get_control_manager_state().control_state == idle:
                return True
            self._sleep(0.02)
        return False

    def _body_command(self, joint_position: np.ndarray, minimum_time: float, impedance: bool = False):
        # builders are consumed when the command is built, so they are made anew for every command
        sdk = self._sdk
        contract = self._contract

        def joint_impedance_command(ids: np.ndarray):
            settings = contract.impedance
            return (
                sdk.JointImpedanceControlCommandBuilder()
                .set_command_header(sdk.CommandHeaderBuilder().set_control_hold_time(contract.control_hold_time))
                .set_minimum_time(minimum_time)
                .set_position(np.ascontiguousarray(joint_position[ids], dtype=np.float64))
                .set_velocity_limit(np.full(len(ids), contract.velocity_limit))
                .set_acceleration_limit(np.full(len(ids), contract.acceleration_limit))
                .set_stiffness(np.ascontiguousarray(settings.stiffness, dtype=np.float64))
                .set_torque_limit(np.ascontiguousarray(settings.torque_limit, dtype=np.float64))
                .set_damping_ratio(float(settings.damping_ratio))
            )

        def group_command(name: str):
            ids = self._groups[name]
            if impedance and name == self._commanded_group:
                return joint_impedance_command(ids)
            return joint_position_command(ids)

        def joint_position_command(ids: np.ndarray):
            return (
                sdk.JointPositionCommandBuilder()
                .set_command_header(sdk.CommandHeaderBuilder().set_control_hold_time(contract.control_hold_time))
                .set_minimum_time(minimum_time)
                .set_position(np.ascontiguousarray(joint_position[ids], dtype=np.float64))
                .set_velocity_limit(np.full(len(ids), contract.velocity_limit))
                .set_acceleration_limit(np.full(len(ids), contract.acceleration_limit))
            )

        body = (
            sdk.BodyComponentBasedCommandBuilder()
            .set_torso_command(group_command("torso"))
            .set_right_arm_command(group_command("right_arm"))
            .set_left_arm_command(group_command("left_arm"))
        )
        return sdk.RobotCommandBuilder().set_command(sdk.ComponentBasedCommandBuilder().set_body_command(body))


def impedance_reference(feedback, group: str) -> np.ndarray | None:
    """Return the ``set_position`` of a group's joint impedance command from a stream feedback, or None.

    Follows ``RobotCommandFeedback.component_based_command.body_command.body_component_based_command
    .<group>_command.joint_impedance_control_command`` of rby1-sdk 0.10; any missing level gives None.
    """
    node = feedback
    for name in ("component_based_command", "body_command", "body_component_based_command", f"{group}_command"):
        node = getattr(node, name, None)
        if node is None:
            return None
    node = getattr(node, "joint_impedance_control_command", None)
    set_position = getattr(node, "set_position", None) if node is not None else None
    if set_position is None:
        return None
    values = np.asarray(set_position, dtype=np.float64).reshape(-1)
    # before the controller has generated a reference (first command of a stream) the field is
    # uninitialized; the same rule as for the state's reference applies
    if values.size == 0 or not np.all(np.isfinite(values)) or np.abs(values).max() >= 100.0:
        return None
    return values
