#!/usr/bin/env python3
# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run a reach policy bundle on an RB-Y1, one stage at a time.

The stages are meant to be passed in order, each only after the record of the previous one has
been reviewed. See RUNBOOK.md for the procedure and the criteria of every stage.

.. code-block:: bash

    # 1. connect and report; sends nothing and changes nothing
    python3 run_reach.py --bundle bundles/<name> --address 192.168.30.1:50051 --mode read-only

    # 2. compute observations and actions from the live state; sends nothing
    python3 run_reach.py --bundle bundles/<name> --address 192.168.30.1:50051 --mode dry-run --duration 10

    # 3. move to the trained posture and stream it; the policy is computed but not applied
    python3 run_reach.py --bundle bundles/<name> --address 192.168.30.1:50051 --mode hold \
        --enable-motion --move-to-posture --duration 5

    # 4. replay the joint targets recorded in simulation at a quarter of their amplitude
    python3 run_reach.py --bundle bundles/<name> --address 192.168.30.1:50051 --mode replay \
        --enable-motion --replay-scale 0.25 --duration 10

    # 5. closed-loop control toward a target 3 cm above the center of the trained range
    python3 run_reach.py --bundle bundles/<name> --address 192.168.30.1:50051 --mode control \
        --enable-motion --target offset --offset 0 0 0.03 --duration 10
"""

import os

# The network is tiny: threads in the linear algebra library add jitter and no speed.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from rby1_reach_runtime.contract import ContractError, load_contract  # noqa: E402
from rby1_reach_runtime.policy import BACKENDS, load_policy  # noqa: E402
from rby1_reach_runtime.robot_io import RobotError, RobotIO  # noqa: E402
from rby1_reach_runtime.safety import SafetyConfig, SafetyViolation  # noqa: E402
from rby1_reach_runtime.session import MODES, ReachSession, RunOptions  # noqa: E402
from rby1_reach_runtime.targets import TARGET_KINDS, load_sequence, make_targets  # noqa: E402
from rby1_reach_runtime.workspace import Workspace  # noqa: E402

MAX_DURATION = 600.0
"""Longest run this tool starts [s]."""


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    defaults = SafetyConfig()
    parser = argparse.ArgumentParser(
        description="Run a reach policy bundle on an RB-Y1, one stage at a time.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--bundle", required=True, help="Directory of the policy bundle.")
    parser.add_argument("--address", required=True, help="Address of the robot, e.g. 192.168.30.1:50051.")
    parser.add_argument("--mode", choices=MODES, default="read-only", help="Stage to run.")
    parser.add_argument(
        "--robot-model",
        default=None,
        help="Model of the robot, e.g. a or m. Defaults to the model the bundle was trained on. A robot of"
        " another model can run the policy if its arm is the same; the robot's own model is used to check.",
    )
    parser.add_argument("--duration", type=float, default=5.0, help="Time the stage runs [s].")
    parser.add_argument(
        "--backend", choices=BACKENDS, default=None, help="Inference backend. Defaults to the bundle's."
    )
    parser.add_argument("--log-dir", default="runs", help="Directory the record of the run is written to.")
    parser.add_argument("--state-rate", type=float, default=200.0, help="Rate of the robot state stream [Hz].")

    motion = parser.add_argument_group("motion (modes hold, replay and control)")
    motion.add_argument("--enable-motion", action="store_true", help="Allow commands to be sent to the robot.")
    motion.add_argument(
        "--move-to-posture", action="store_true", help="First move torso and arms to the trained posture."
    )
    motion.add_argument("--posture-duration", type=float, default=8.0, help="Minimum time of that motion [s].")
    motion.add_argument(
        "--hold-current-posture",
        action="store_true",
        help="Hold torso and the other arm where they are instead of in the trained posture, so that only the"
        " commanded arm moves. Any torso posture is valid: the policy sees its target relative to the torso.",
    )
    motion.add_argument("--settle-time", type=float, default=1.0, help="Time to come to rest after a motion [s].")
    motion.add_argument("--replay-scale", type=float, default=0.25, help="Scale of the replayed joint targets.")
    motion.add_argument("--bring-up", action="store_true", help="Power on, servo on and enable the control manager.")
    motion.add_argument("--reset-fault", action="store_true", help="Let --bring-up clear a control manager fault.")
    motion.add_argument("--power", default=".*", help="Regular expression of the devices that must be powered.")
    motion.add_argument("--servo", default=".*", help="Regular expression of the joints that must be servoed.")
    motion.add_argument(
        "--keep-cutoff-frequency",
        action="store_true",
        help="Do not set the robot's command filter to the trained value.",
    )
    motion.add_argument("--yes", action="store_true", help="Skip confirmations. For the simulator only.")

    target = parser.add_argument_group("targets")
    target.add_argument("--target", choices=TARGET_KINDS, default="current", help="Target schedule.")
    target.add_argument(
        "--hold-time", type=float, default=None, help="Time each target is held [s]. Defaults to training."
    )
    target.add_argument("--offset", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z"), help="[m]")
    target.add_argument("--size", type=float, default=0.03, help="Half-width of the square [m].")
    target.add_argument(
        "--radius", type=float, default=0.05, help="Largest distance of random targets from the center [m]."
    )
    target.add_argument("--max-tilt", type=float, default=0.2, help="Largest rotation of random targets [rad].")
    target.add_argument("--count", type=int, default=4, help="Number of random targets.")
    target.add_argument("--seed", type=int, default=0, help="Seed of the random targets.")
    target.add_argument(
        "--pose",
        type=float,
        nargs=7,
        default=None,
        metavar="V",
        help="x y z qx qy qz qw in the base frame of the robot.",
    )
    target.add_argument(
        "--target-file",
        default=None,
        help="File of poses for the target kind 'sequence'. The file names the frame of its poses.",
    )

    safety = parser.add_argument_group("safety thresholds")
    safety.add_argument("--max-target-lead", type=float, default=None, help="[rad] Defaults to the trained value.")
    safety.add_argument("--max-tracking-error", type=float, default=defaults.max_tracking_error, help="[rad]")
    safety.add_argument(
        "--max-impedance-tracking-error",
        type=float,
        default=defaults.max_impedance_tracking_error,
        help="[rad] Limit of reference - position in joint impedance mode (replaces --max-tracking-error there).",
    )
    safety.add_argument("--max-joint-speed", type=float, default=defaults.max_joint_speed, help="[rad/s]")
    safety.add_argument("--min-link-distance", type=float, default=defaults.min_link_distance, help="[m]")
    safety.add_argument("--max-state-age", type=float, default=defaults.max_state_age, help="[s]")
    safety.add_argument("--max-loop-delay", type=float, default=defaults.max_loop_delay, help="[s]")
    return parser


def confirm(question: str) -> bool:
    """Ask the person at the robot. Only the full word counts."""
    return input(f"{question} Type 'yes' to continue: ").strip() == "yes"


def main(argv: list[str] | None = None, sdk=None) -> int:
    """Run one stage. Returns the process exit code."""
    args = build_parser().parse_args(argv)
    if not 0.0 < args.duration <= MAX_DURATION:
        print(f"error: --duration has to be between 0 and {MAX_DURATION:.0f} s.")
        return 2
    if args.mode in ("hold", "replay", "control") and not args.enable_motion:
        print(f"error: mode '{args.mode}' sends commands to the robot. Pass --enable-motion to allow that.")
        return 2
    if sdk is None:
        import rby1_sdk as sdk

    try:
        contract = load_contract(args.bundle)
        policy = load_policy(contract.directory, args.backend or contract.default_backend, contract.policy_files)
        workspace = Workspace(contract.path(contract.workspace_file))
    except (ContractError, OSError, ValueError) as error:
        print(f"error: {error}")
        return 1
    print(f"bundle: {contract.directory} ({contract.task}, contract {contract.sha256[:12]})")

    io = RobotIO(sdk, args.address, contract, robot_model=args.robot_model)
    session = ReachSession(
        io, contract, policy, workspace, args.log_dir, confirm=(lambda question: True) if args.yes else confirm
    )
    options = RunOptions(
        mode=args.mode,
        duration=args.duration,
        settle_time=args.settle_time,
        replay_scale=args.replay_scale,
        state_rate=args.state_rate,
        move_to_posture=args.move_to_posture,
        hold_current_posture=args.hold_current_posture,
        posture_duration=args.posture_duration,
        bring_up=args.bring_up,
        reset_fault=args.reset_fault,
        power=args.power,
        servo=args.servo,
        apply_cutoff_frequency=not args.keep_cutoff_frequency,
        safety=SafetyConfig(
            max_target_lead=args.max_target_lead,
            max_tracking_error=args.max_tracking_error,
            max_impedance_tracking_error=args.max_impedance_tracking_error,
            max_joint_speed=args.max_joint_speed,
            min_link_distance=args.min_link_distance,
            max_state_age=args.max_state_age,
            max_loop_delay=args.max_loop_delay,
        ),
    )

    def make_schedule(current_pose, center_pose, policy_frame_pose):
        sequence = None
        if args.target_file:
            sequence = load_sequence(
                args.target_file,
                contract.command_frame,
                contract.policy_frame,
                policy_frame_pose,
                body=contract.command_body,
                body_offset=contract.command_body_offset,
            )
        return make_targets(
            args.target,
            hold_time=args.hold_time or contract.command_hold_time,
            current_pose=current_pose,
            center_pose=center_pose,
            policy_frame_pose=policy_frame_pose,
            workspace=session.workspace,
            offset=args.offset,
            size=args.size,
            radius=args.radius,
            max_tilt=args.max_tilt,
            count=args.count,
            seed=args.seed,
            pose=args.pose,
            sequence=sequence,
        )

    try:
        session.open(args.state_rate)
        if args.mode == "read-only":
            report = session.read_only(args.duration, args.state_rate)
            directory = Path(args.log_dir) / time.strftime("%Y%m%d_%H%M%S_read-only")
            directory.mkdir(parents=True, exist_ok=True)
            with open(directory / "report.json", "w") as file:
                json.dump(report, file, indent=2, default=str)
                file.write("\n")
            print(f"  record: {directory}")
            return 0
        result = session.run(options, make_schedule)
        return {"completed": 0, "interrupted": 130}.get(result.outcome, 1)
    except (ContractError, RobotError, SafetyViolation, ValueError) as error:
        print(f"error: {error}")
        return 1
    finally:
        session.close()


if __name__ == "__main__":
    sys.exit(main())
