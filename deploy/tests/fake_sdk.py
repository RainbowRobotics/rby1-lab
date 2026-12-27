# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A stand-in for ``rby1_sdk`` and the robot behind it, for tests without a robot.

It offers the part of the SDK the runtime uses. The fake robot runs the controller's reference
generator (the synchronized trapezoidal generator, one per joint command of a component-based command:
torso, right arm, left arm, head; followed by a low-pass filter) and follows the filtered reference
exactly. Time is simulated: it advances only when the code under test sleeps
or sends a command, so tests are fast and repeatable.
"""

from __future__ import annotations

import enum
import math
from types import SimpleNamespace

import numpy as np

from rby1_reach_runtime.reference_model import TrapezoidalMotionGenerator

CONTROL_PERIOD = 0.002
"""Control period of the fake controller [s]."""


class FakeClock:
    """Simulated time. Sleeping advances the robots that were registered."""

    def __init__(self):
        self.time = 0.0
        self.robots = []

    def now(self) -> float:
        return self.time

    def sleep(self, duration: float) -> None:
        steps = max(1, int(round(duration / CONTROL_PERIOD)))
        for _ in range(steps):
            self.time += CONTROL_PERIOD
            for robot in self.robots:
                robot.step()


class ControlManagerState:
    class State(enum.Enum):
        Unknown = 0
        Idle = 1
        Enabled = 2
        MinorFault = 3
        MajorFault = 4

    class ControlState(enum.Enum):
        Unknown = 0
        Idle = 1
        Executing = 2
        Switching = 3

    def __init__(self, state, control_state, time_scale=1.0):
        self.state = state
        self.control_state = control_state
        self.time_scale = time_scale


class RobotCommandFeedback:
    class FinishCode(enum.Enum):
        Unknown = 0
        Ok = 1
        Canceled = 2
        Preempted = 3

    def __init__(self, finish_code):
        self.finish_code = finish_code


class _Recorder:
    """Builder that stores what was set, like the SDK builders."""

    def __init__(self):
        self.values = {}

    def __getattr__(self, name):
        if not name.startswith("set_"):
            raise AttributeError(name)

        def setter(value):
            self.values[name[4:]] = value
            return self

        return setter


class CommandHeaderBuilder(_Recorder):
    pass


class JointPositionCommandBuilder(_Recorder):
    pass


class JointImpedanceControlCommandBuilder(_Recorder):
    pass


class BodyComponentBasedCommandBuilder(_Recorder):
    pass


class ComponentBasedCommandBuilder(_Recorder):
    pass


class RobotCommandBuilder(_Recorder):
    pass


class HeadCommandBuilder(_Recorder):
    def __init__(self, joint_position_command_builder=None):
        super().__init__()
        if joint_position_command_builder is not None:
            self.values["command"] = joint_position_command_builder


class SE2VelocityCommandBuilder(_Recorder):
    def set_velocity(self, linear, angular):
        self.values["velocity"] = np.array([linear[0], linear[1], angular], dtype=np.float64)
        return self

    def set_acceleration_limit(self, linear, angular):
        self.values["acceleration_limit"] = np.array([linear[0], linear[1], angular], dtype=np.float64)
        return self


class MobilityCommandBuilder(_Recorder):
    def __init__(self, command_builder=None):
        super().__init__()
        if command_builder is not None:
            self.values["command"] = command_builder


class _JointInfo:
    def __init__(self, name):
        self.name = name
        self.product_name = "fake"
        self.firmware_version = "0"
        self.has_brake = True


class _RobotInfo:
    def __init__(self, joint_names, model_name="M", model_version="v1.2"):
        self.robot_version = "fake"
        self.robot_model_name = model_name
        self.robot_model_version = model_version
        self.sdk_version = "0.10.0"
        self.sdk_commit_id = "fake"
        self.degree_of_freedom = len(joint_names)
        self.joint_infos = [_JointInfo(name) for name in joint_names]


class _RobotState:
    def __init__(self, position, velocity, target_position, torque=None, odometry=None):
        self.position = position
        self.velocity = velocity
        self.target_position = target_position
        self.torque = torque if torque is not None else np.zeros_like(position)
        # a robot without wheel odometry sends states without the attribute, not with an empty one
        if odometry is not None:
            self.odometry = odometry


class _Model:
    robot_joint_names = [
        *("wheel_fr", "wheel_fl", "wheel_rr", "wheel_rl"),
        *(f"torso_{i}" for i in range(6)),
        *(f"right_arm_{i}" for i in range(7)),
        *(f"left_arm_{i}" for i in range(7)),
        *("head_0", "head_1"),
    ]
    mobility_idx = [0, 1, 2, 3]
    torso_idx = list(range(4, 10))
    right_arm_idx = list(range(10, 17))
    left_arm_idx = list(range(17, 24))
    head_idx = [24, 25]


class _ModelA:
    robot_joint_names = [
        *("right_wheel", "left_wheel"),
        *(f"torso_{i}" for i in range(6)),
        *(f"right_arm_{i}" for i in range(7)),
        *(f"left_arm_{i}" for i in range(7)),
        *("head_0", "head_1"),
    ]
    mobility_idx = [0, 1]
    torso_idx = list(range(2, 8))
    right_arm_idx = list(range(8, 15))
    left_arm_idx = list(range(15, 22))
    head_idx = [22, 23]


class _CommandHandler:
    def __init__(self, robot):
        self._robot = robot
        self.finish_code = None

    def is_done(self):
        return self.finish_code is not None

    def cancel(self):
        if self.finish_code is None:
            self._robot._finish_blocking(RobotCommandFeedback.FinishCode.Canceled)

    def get(self):
        return RobotCommandFeedback(self.finish_code)


class _StreamHandler:
    def __init__(self, robot):
        self._robot = robot
        self.cancelled = False

    def send_command(self, builder, timeout_ms=1000):
        self._robot._accept(builder, streamed=True)
        self._robot.clock.sleep(self._robot.send_latency)
        feedback = RobotCommandFeedback(RobotCommandFeedback.FinishCode.Unknown)
        # like rby1-sdk 0.10: a group under joint impedance control reports the reference it generated
        robot = self._robot
        groups = {}
        for group in ("torso", "right_arm", "left_arm"):
            ids = getattr(robot.model_instance, f"{group}_idx")
            impedance = None
            if robot.impedance[ids].all():
                set_position = robot.trajectory[ids].copy()
                if robot.uninitialized_feedback > 0:
                    robot.uninitialized_feedback -= 1
                    set_position[:] = robot.uninitialized_value
                impedance = SimpleNamespace(
                    set_position=set_position, error=(robot.trajectory - robot.position)[ids].copy()
                )
            groups[f"{group}_command"] = SimpleNamespace(joint_impedance_control_command=impedance)
        feedback.component_based_command = SimpleNamespace(
            body_command=SimpleNamespace(body_component_based_command=SimpleNamespace(**groups))
        )
        return feedback

    def cancel(self):
        self.cancelled = True
        self._robot._stop_motion()


class FakeRobot:
    """Robot that follows its filtered joint position reference exactly."""

    def __init__(
        self,
        clock: FakeClock,
        dynamics,
        joint_position: np.ndarray,
        model_name: str = "M",
        model_version: str = "v1.2",
    ):
        self.clock = clock
        clock.robots.append(self)
        self._dynamics = dynamics
        self.model_name = model_name
        self.model_version = model_version
        """Hardware version the robot reports; ``""`` or ``"v1.0"`` is what a core built without one reports."""
        self.model_instance = _ModelA() if model_name == "A" else _Model()
        n = len(self.model_instance.robot_joint_names)
        self.position = np.array(joint_position, dtype=np.float64)
        self.velocity = np.zeros(n)
        self.trajectory = self.position.copy()
        self.trajectory_velocity = np.zeros(n)
        self.goal = self.position.copy()
        self.velocity_limit = np.full(n, 0.5)
        self.acceleration_limit = np.full(n, 2.0)
        self.minimum_time = 1.0
        self.hold_time = 1.0
        self.time_since_command = 0.0
        self._plans = {}
        """Generator of each component's last joint command: key -> [generator, joint ids, time since the plan]."""
        # joint impedance control: per-joint flag, law and a simple rigid joint model
        self.impedance = np.zeros(n, dtype=bool)
        self.stiffness = np.zeros(n)
        self.damping_ratio = 1.0
        self.torque_limit = np.full(n, np.inf)
        self.joint_inertia = np.full(n, 0.3)
        self.torque = np.zeros(n)
        self.external_torque = np.zeros(n)
        """Test hook: torque pushing the impedance joints [N*m] (e.g. a collision)."""
        self.uninitialized_feedback = 1
        self.uninitialized_value = 5.8e300
        """Test hook: number of first impedance feedbacks with an uninitialized set position (as the robot sends)."""

        # mobility: SE(2) velocity command ramped like the controller, integrated into the odometry
        self.base_pose = np.zeros(3)
        """Pose of the base in the odometry frame (x, y, yaw)."""
        self.base_velocity = np.zeros(3)
        """Body-frame velocity the controller generates (vx, vy, wz)."""
        self.base_target = np.zeros(3)
        self.base_acceleration_limit = np.array([1.0, 1.0, 1.0])
        self.base_minimum_time = 0.1
        self.base_hold_time = 0.0
        self.time_since_base_command = math.inf
        self.base_slip = 1.0
        """Test hook: fraction of the commanded base motion that is realized (wheel slip)."""
        self.stuck_joints = np.zeros(n, dtype=bool)
        """Test hook: joints (robot order) that keep their position whatever is commanded (blocked by an obstacle)."""
        self.reported_velocity_offset = np.zeros(n)
        """Test hook: added to the velocity the published states report (robot order) [rad/s]."""
        self.report_odometry = True
        """Test hook: ``False`` publishes states without the odometry attribute, as a robot without wheel odometry."""
        self.model_error: Exception | None = None
        """Test hook: raised by :meth:`get_dynamics` and :meth:`get_robot_model`, as when the robot has no model."""

        self.parameters = {"joint_position_command.cutoff_frequency": "3", "default.acceleration_limit_scaling": "1"}
        self.stored_parameters = dict(self.parameters)
        self.powered = True
        self.servoed = True
        self.manager_state = ControlManagerState.State.Enabled
        self.control_state = ControlManagerState.ControlState.Idle
        self.connected = False
        self.send_latency = 0.004
        self.state_period = None
        self.state_callback = None
        self.state_time = 0.0
        self.freeze_state_at = math.inf
        self.fault_at = math.inf
        self.commands = []
        self.streams = []
        self._blocking = None

    """
    Test hooks.
    """

    def fault(self) -> None:
        """Put the control manager into a fault, as the robot does after a protective stop."""
        self.manager_state = ControlManagerState.State.MajorFault
        self._stop_motion()

    def publish_state(self) -> None:
        """Send the current state to the state callback now, e.g. right after :meth:`fault`.

        The periodic states come only every few control periods; a test publishes one itself when the runtime
        has to see a change before it sends its next command.
        """
        if self.state_callback is None:
            return
        # under joint impedance control the robot reports the measured position as its target
        target = np.where(self.impedance, self.position, self.trajectory)
        state = _RobotState(
            self.position.copy(),
            self.velocity + self.reported_velocity_offset,
            target,
            self.torque.copy(),
            self.odometry_matrix() if self.report_odometry else None,
        )
        self.state_callback(state, ControlManagerState(self.manager_state, self.control_state))

    """
    The part of rby1_sdk.Robot the runtime uses.
    """

    def connect(self, max_retries=5, timeout_ms=1000):
        self.connected = True
        return True

    def disconnect(self):
        self.connected = False

    def model(self):
        return self.model_instance

    def get_robot_info(self):
        return _RobotInfo(self.model_instance.robot_joint_names, self.model_name, self.model_version)

    def get_dynamics(self, urdf_model=""):
        if self.model_error is not None:
            raise self.model_error
        return self._dynamics

    def get_robot_model(self):
        # reached only after get_dynamics failed; the fake keeps no robot description to fall back on
        if self.model_error is not None:
            raise self.model_error
        raise RuntimeError("The fake robot has no robot description.")

    def start_state_update(self, callback, rate):
        self.state_callback = callback
        self.state_period = 1.0 / rate
        self.state_time = 0.0

    def stop_state_update(self):
        self.state_callback = None

    def is_power_on(self, name):
        return self.powered

    def is_servo_on(self, name):
        return self.servoed

    def power_on(self, name):
        self.powered = True
        return True

    def servo_on(self, name):
        self.servoed = True
        return True

    def get_control_manager_state(self):
        return ControlManagerState(self.manager_state, self.control_state)

    def reset_odometry(self, angle, position):
        self.base_pose = np.array([position[0], position[1], angle], dtype=np.float64)
        return True

    def reset_fault_control_manager(self):
        self.manager_state = ControlManagerState.State.Idle
        return True

    def enable_control_manager(self, unlimited_mode_enabled=False):
        if self.manager_state in (ControlManagerState.State.MajorFault, ControlManagerState.State.MinorFault):
            return False
        self.manager_state = ControlManagerState.State.Enabled
        return True

    def get_parameter_list(self):
        return [(name, 0) for name in self.parameters]

    def get_parameter(self, name):
        return self.parameters[name]

    def set_parameter(self, name, value, write_db=True):
        if name not in self.parameters:
            return False
        self.parameters[name] = value
        if write_db:
            self.stored_parameters[name] = value
        return True

    def send_command(self, builder, priority=1):
        self._accept(builder, streamed=False)
        self._blocking = _CommandHandler(self)
        return self._blocking

    def create_command_stream(self, priority=1):
        stream = _StreamHandler(self)
        self.streams.append(stream)
        return stream

    """
    Controller.
    """

    def _accept(self, builder, streamed: bool) -> None:
        if self.manager_state != ControlManagerState.State.Enabled or not (self.powered and self.servoed):
            raise RuntimeError("The fake robot does not accept commands in its current state.")
        component = builder.values["command"].values
        body = dict(component["body_command"].values)
        groups = {
            "torso_command": self.model_instance.torso_idx,
            "right_arm_command": self.model_instance.right_arm_idx,
            "left_arm_command": self.model_instance.left_arm_idx,
        }
        if "head_command" in component:
            body["head_command"] = component["head_command"].values["command"]
            groups["head_command"] = self.model_instance.head_idx
        record = {"streamed": streamed, "time": self.clock.time}
        if "mobility_command" in component:
            se2 = component["mobility_command"].values["command"].values
            self.base_target = np.array(se2["velocity"], dtype=np.float64)
            self.base_acceleration_limit = np.array(se2["acceleration_limit"], dtype=np.float64)
            self.base_minimum_time = float(se2["minimum_time"])
            self.base_hold_time = float(se2["command_header"].values["control_hold_time"])
            self.time_since_base_command = 0.0
            record["mobility_command"] = self.base_target.copy()
        for key, ids in groups.items():
            command = body[key].values
            self.goal[ids] = command["position"]
            self.velocity_limit[ids] = command["velocity_limit"]
            self.acceleration_limit[ids] = command["acceleration_limit"]
            self.minimum_time = command["minimum_time"]
            self.hold_time = command["command_header"].values["control_hold_time"]
            record[key] = np.array(command["position"], dtype=np.float64)
            record["minimum_time"] = command["minimum_time"]
            impedance = "stiffness" in command
            if impedance and not self.impedance[ids].all():
                # switching to impedance: the reference starts where the joints are
                self.trajectory[ids] = self.position[ids]
                self.trajectory_velocity[ids] = self.velocity[ids]
            self.impedance[ids] = impedance
            if impedance:
                self.stiffness[ids] = command["stiffness"]
                self.torque_limit[ids] = command["torque_limit"]
                self.damping_ratio = float(command["damping_ratio"])
                record[key + "_impedance"] = {
                    "stiffness": np.array(command["stiffness"], dtype=np.float64),
                    "torque_limit": np.array(command["torque_limit"], dtype=np.float64),
                    "damping_ratio": float(command["damping_ratio"]),
                }
            # the controller re-plans the component's generator from what it generated last
            generator = TrapezoidalMotionGenerator()
            generator.update(
                self.trajectory[ids],
                self.trajectory_velocity[ids],
                self.goal[ids],
                self.velocity_limit[ids],
                self.acceleration_limit[ids],
                float(command["minimum_time"]),
            )
            self._plans[key] = [generator, ids, 0.0]
        self.commands.append(record)
        self.time_since_command = 0.0
        self.control_state = ControlManagerState.ControlState.Executing

    def _step_impedance(self, dt: float) -> None:
        """Impedance joints: K e + D edot clipped to the torque limit, plus the external torque."""
        ids = self.impedance
        if not ids.any():
            self.torque[:] = 0.0
            return
        stiffness = self.stiffness[ids]
        inertia = self.joint_inertia[ids]
        damping = 2.0 * self.damping_ratio * np.sqrt(stiffness * inertia)
        command = stiffness * (self.trajectory[ids] - self.position[ids]) + damping * (
            self.trajectory_velocity[ids] - self.velocity[ids]
        )
        command = np.clip(command, -self.torque_limit[ids], self.torque_limit[ids])
        self.torque[:] = 0.0
        self.torque[ids] = command
        acceleration = (command + self.external_torque[ids]) / inertia
        velocity = self.velocity[ids] + acceleration * dt
        self.position[ids] += velocity * dt

    def _step_base(self, dt: float) -> None:
        """Ramp the base velocity toward the command (zero after its hold time) and integrate the odometry."""
        self.time_since_base_command += dt
        target = self.base_target if self.time_since_base_command <= self.base_hold_time else np.zeros(3)
        delta = target - self.base_velocity
        rate = np.minimum(self.base_acceleration_limit, np.abs(delta) / max(self.base_minimum_time, dt))
        self.base_velocity += np.clip(delta, -rate * dt, rate * dt)
        vx, vy, wz = self.base_velocity * self.base_slip
        yaw = self.base_pose[2]
        self.base_pose += dt * np.array(
            [math.cos(yaw) * vx - math.sin(yaw) * vy, math.sin(yaw) * vx + math.cos(yaw) * vy, wz]
        )

    def odometry_matrix(self) -> np.ndarray:
        x, y, yaw = self.base_pose
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])

    def _stop_motion(self) -> None:
        self.impedance[:] = False
        self.goal[:] = self.trajectory
        self.trajectory_velocity[:] = 0.0
        self._plans.clear()
        self.control_state = ControlManagerState.ControlState.Idle
        self._finish_blocking(RobotCommandFeedback.FinishCode.Canceled)

    def _finish_blocking(self, finish_code) -> None:
        if self._blocking is not None and self._blocking.finish_code is None:
            self._blocking.finish_code = finish_code
            self.control_state = ControlManagerState.ControlState.Idle
        self._blocking = None

    def step(self) -> None:
        """Advance the controller by one control period."""
        dt = CONTROL_PERIOD
        previous = self.position.copy()
        if self.clock.time >= self.fault_at and self.manager_state == ControlManagerState.State.Enabled:
            self.fault()
        if self.control_state == ControlManagerState.ControlState.Executing:
            for plan in self._plans.values():
                generator, ids, elapsed = plan
                plan[2] = elapsed + dt
                self.trajectory[ids], self.trajectory_velocity[ids] = generator.at_time(plan[2])
            omega = 2.0 * math.pi * float(self.parameters["joint_position_command.cutoff_frequency"]) * dt
            servo = ~self.impedance
            self.position[servo] += omega / (1.0 + omega) * (self.trajectory - self.position)[servo]
            self._step_impedance(dt)
            self.time_since_command += dt
            arrived = np.abs(self.goal - self.position).max() < 1.0e-4
            if self._blocking is not None and arrived and self.time_since_command >= self.minimum_time:
                self._finish_blocking(RobotCommandFeedback.FinishCode.Ok)
            elif self._blocking is None and self.time_since_command > self.hold_time:
                self.control_state = ControlManagerState.ControlState.Idle
        if self.control_state != ControlManagerState.ControlState.Executing and self.impedance.any():
            self._step_impedance(dt)
        if self.stuck_joints.any():
            self.position[self.stuck_joints] = previous[self.stuck_joints]
        self.velocity = (self.position - previous) / dt
        self._step_base(dt)

        if self.state_callback is not None and self.clock.time < self.freeze_state_at:
            self.state_time += dt
            if self.state_time >= self.state_period - 1.0e-9:
                self.state_time -= self.state_period
                self.publish_state()


class FakeSdk:
    """Namespace with the names the runtime looks up on the ``rby1_sdk`` module."""

    ControlManagerState = ControlManagerState
    RobotCommandFeedback = RobotCommandFeedback
    CommandHeaderBuilder = CommandHeaderBuilder
    JointPositionCommandBuilder = JointPositionCommandBuilder
    JointImpedanceControlCommandBuilder = JointImpedanceControlCommandBuilder
    BodyComponentBasedCommandBuilder = BodyComponentBasedCommandBuilder
    ComponentBasedCommandBuilder = ComponentBasedCommandBuilder
    RobotCommandBuilder = RobotCommandBuilder
    HeadCommandBuilder = HeadCommandBuilder
    MobilityCommandBuilder = MobilityCommandBuilder
    SE2VelocityCommandBuilder = SE2VelocityCommandBuilder

    def __init__(self, robot: FakeRobot):
        self.robot = robot
        self.requests = []

    def create_robot(self, address, model_name):
        self.requests.append((address, model_name))
        return self.robot
