#!/usr/bin/env python3
# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run a dance bundle on an RB-Y1, one stage at a time. See RUNBOOK.md, section "Dance".

The bundles are made for Model M; a Model A shares the torso, arms and head and dances them with
``--robot-model a --no-base``. Customer runs go up to 0.9x: playback (RUNBOOK D4), then the policy up to the highest
playback speed completed (D5); 1x is the robot owner's run (example 5).

.. code-block:: bash

    # 1. connect and compute the commands from the live state; sends nothing
    python3 run_dance.py --bundle bundles/<name> --address 192.168.30.1:50051 --mode dry-run --duration 5
    # 2. move to the start posture and hold it
    python3 run_dance.py --bundle bundles/<name> --address 192.168.30.1:50051 --mode hold --enable-motion
    # 3. play the reference back at a quarter speed, base inside a 3 m x 3 m stage
    python3 run_dance.py --bundle bundles/<name> --address 192.168.30.1:50051 --mode playback --enable-motion \\
        --speed-scale 0.25 --stage-half-size 1.5 1.5
    # 4. the policy at half speed, dancing in place without the base
    python3 run_dance.py --bundle bundles/<name> --address 192.168.30.1:50051 --mode control --enable-motion \\
        --speed-scale 0.5 --no-base
    # on a Model A robot (same torso, arms and head; another base): upper body only
    python3 run_dance.py --bundle bundles/<name> --address 192.168.30.1:50051 --robot-model a --mode control \\
        --enable-motion --speed-scale 0.5 --no-base
    # 5. owner only, not in the customer procedure: the policy at 1x with the music (--audio needs speed 1).
    #    At 1x robot 1.60 stopped on [joint_speed] (crisp_v6 playback at the default 1.15, v15 even at 1.4);
    #    the robot's owner raises --joint-speed-factor per run, which loosens the only runtime check on the arm_3
    #    overshoot (RUNBOOK "관절 가속과 구동 한계").
    python3 run_dance.py --bundle bundles/<name> --address 192.168.30.1:50051 --mode control --enable-motion \\
        --audio song.mp3 --audio-song-time 31.2 --audio-latency 0.15
"""

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import ipaddress  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
import zipfile  # noqa: E402

from rby1_reach_runtime.contract import ContractError  # noqa: E402
from rby1_reach_runtime.dance_contract import check_dance_policy, load_dance_contract  # noqa: E402
from rby1_reach_runtime.dance_io import DanceRobotIO  # noqa: E402
from rby1_reach_runtime.dance_session import DANCE_MODES, DanceOptions, DanceSafetyConfig, DanceSession  # noqa: E402
from rby1_reach_runtime.policy import BACKENDS, load_policy  # noqa: E402
from rby1_reach_runtime.robot_io import RobotError  # noqa: E402
from rby1_reach_runtime.safety import SafetyViolation  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    d, s = DanceOptions(), DanceSafetyConfig()
    parser = argparse.ArgumentParser(
        description="Run a dance bundle on an RB-Y1.", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--address", required=True)
    parser.add_argument("--mode", choices=DANCE_MODES, default="dry-run")
    parser.add_argument(
        "--robot-model",
        choices=("m", "a"),
        default=None,
        help="Model of the robot, if it differs from the bundle's. Model A shares the torso, arms and head with"
        " Model M; its base cannot follow a Model M path, so playback and control need --no-base.",
    )
    parser.add_argument(
        "--robot-model-version",
        default=None,
        metavar="vX.Y",
        help="Hardware version of the robot (e.g. v1.2, v1.3), only for a robot that reports none: a core built"
        " without a version (simulator images, development builds) reports '' or v1.0. The bundle runs only on the"
        " hardware version it was made for; both this and the robot's report go into run.json.",
    )
    parser.add_argument("--backend", choices=BACKENDS, default=None)
    parser.add_argument("--log-dir", default="runs")
    parser.add_argument(
        "--no-state-record", action="store_true", help="Do not keep every robot state of the run (state.npz)."
    )
    parser.add_argument("--state-rate", type=float, default=200.0)
    parser.add_argument("--duration", type=float, default=None, help="[s] Defaults to the rest of the motion.")
    parser.add_argument(
        "--start-time",
        type=float,
        default=0.0,
        help="Time in the motion to start at [s]; the robot starts there from rest, and the base path is taken from"
        " the reference pose at that time.",
    )
    parser.add_argument(
        "--speed-scale",
        type=float,
        default=d.speed_scale,
        help="Speed of the motion in playback and control (0.05-1); the music needs 1.",
    )
    parser.add_argument("--no-base", action="store_true", help="Keep the base still: the upper body dances in place.")
    parser.add_argument(
        "--policy-ramp-time",
        type=float,
        default=d.policy_ramp_time,
        help="Control: the policy's corrections fade in over this time [s]; 0 applies them at once.",
    )
    parser.add_argument(
        "--lead-time", type=float, default=d.lead_time, help="Playback: joint targets this far ahead [s]."
    )
    parser.add_argument(
        "--base-feedback-gain", type=float, default=d.base_feedback_gain, help="Playback: odometry correction [1/s]."
    )
    motion = parser.add_argument_group("motion")
    motion.add_argument("--enable-motion", action="store_true", help="Allow commands to be sent.")
    motion.add_argument("--no-move-to-start", action="store_true", help="Do not move to the start posture first.")
    motion.add_argument("--freeze-head", action="store_true", help="Hold the head at its start posture.")
    motion.add_argument("--posture-duration", type=float, default=d.posture_duration)
    motion.add_argument("--bring-up", action="store_true")
    motion.add_argument("--reset-fault", action="store_true")
    motion.add_argument("--keep-cutoff-frequency", action="store_true")
    motion.add_argument(
        "--yes",
        action="store_true",
        help="Skip every confirmation. For the simulator only: hold, playback and control accept it only with a"
        " loopback --address (127.0.0.1, localhost, [::1]); a dry run asks nothing.",
    )
    audio = parser.add_argument_group("music")
    audio.add_argument("--audio", default=None, help="Audio file played with the motion (ffplay).")
    audio.add_argument("--audio-song-time", type=float, default=0.0, help="Song time at motion time zero [s].")
    audio.add_argument("--audio-latency", type=float, default=0.0, help="Player start to sound [s].")
    safety = parser.add_argument_group("safety thresholds")
    safety.add_argument(
        "--stage-half-size", type=float, nargs=2, default=s.stage_half_size, metavar=("X", "Y"), help="[m]"
    )
    safety.add_argument("--max-base-position-error", type=float, default=s.max_base_position_error, help="[m]")
    safety.add_argument("--max-tracking-error", type=float, default=s.max_tracking_error, help="[rad]")
    safety.add_argument("--joint-speed-factor", type=float, default=s.joint_speed_factor)
    safety.add_argument("--min-link-distance", type=float, default=s.min_link_distance, help="[m]")
    safety.add_argument("--max-state-age", type=float, default=s.max_state_age, help="[s]")
    safety.add_argument("--max-loop-delay", type=float, default=s.max_loop_delay, help="[s]")
    safety.add_argument(
        "--max-schedule-slip",
        type=float,
        default=s.max_schedule_slip,
        help="[s] Largest time the dance may fall behind its clock; by default twice --max-loop-delay, at least 0.1."
        " An infinite --max-loop-delay turns this stop off too unless it is set.",
    )
    safety.add_argument(
        "--max-start-posture-error",
        type=float,
        default=s.max_start_posture_error,
        help="[rad] Largest distance of a joint from the start posture when the stream opens.",
    )
    safety.add_argument(
        "--max-base-yaw-error",
        type=float,
        default=s.max_base_yaw_error,
        help="[rad] Largest difference between the odometry heading and the reference heading.",
    )
    safety.add_argument(
        "--allow-missing-checks",
        action="store_true",
        help="Run hold, playback or control without the robot's model (no link distance check, no joint range"
        " clamp), and playback with the base without odometry (no stage and path checks).",
    )
    return parser


def is_loopback(address: str) -> bool:
    """Whether ``address`` (``host:port``, ``[v6]:port`` or a bare host) names this machine: ``localhost`` or a
    loopback IP. Any other name counts as a robot, since a name cannot be resolved without asking the network."""
    host = address.strip()
    if host.startswith("["):
        host = host[1 : host.find("]")] if "]" in host else host[1:]
    elif host.count(":") == 1:
        host = host.rsplit(":", 1)[0]
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def confirm(question: str) -> bool:
    try:
        return input(f"{question} Type 'yes' to continue: ").strip() == "yes"
    except EOFError:
        # no one can answer (Ctrl-D, input from /dev/null, a closed terminal): nothing moves without a yes
        return False


def main(argv=None, sdk=None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode != "dry-run" and not args.enable_motion:
        print(f"error: mode '{args.mode}' sends commands to the robot. Pass --enable-motion to allow that.")
        return 2
    # --yes skips the bring-up, posture-move and base-drive questions: on a robot a person answers them.
    # Refused before the SDK import and before connecting; a dry run asks nothing, so it keeps --yes.
    if args.yes and args.mode != "dry-run" and not is_loopback(args.address):
        print(
            "error: --yes skips every confirmation and is for the simulator only (a loopback address such as"
            f" 127.0.0.1:50063). Answer the questions for the robot at {args.address}."
        )
        return 2
    if sdk is None:
        import rby1_sdk as sdk
    try:
        contract = load_dance_contract(args.bundle)
        policy = None
        if contract.policy is not None and contract.policy.files:
            backend = args.backend or contract.policy.default_backend
            # only the listed, checksummed file: load_policy falls back to a default name for an unlisted backend
            policy = load_policy(contract.directory, backend, {backend: contract.policy_file(backend)})
            check_dance_policy(contract, policy)
    except (ContractError, OSError, ValueError) as error:
        print(f"error: {error}")
        return 1
    except (KeyError, ImportError, EOFError, zipfile.BadZipFile) as error:
        # a policy file that is empty, cut short or without an array the backend reads, or a backend not installed
        print(f"error: cannot load the policy: {type(error).__name__}: {error}")
        return 1
    print(
        f"bundle: {contract.directory} ({contract.task}, hardware {contract.robot_model_version},"
        f" contract {contract.sha256[:12]})"
    )
    io = DanceRobotIO(
        sdk, args.address, contract, robot_model=args.robot_model, robot_model_version=args.robot_model_version
    )
    session = DanceSession(io, contract, policy, args.log_dir, confirm=(lambda q: True) if args.yes else confirm)
    options = DanceOptions(
        mode=args.mode,
        speed_scale=args.speed_scale,
        use_base=not args.no_base,
        policy_ramp_time=args.policy_ramp_time,
        record_states=not args.no_state_record,
        start_time=args.start_time,
        duration=args.duration,
        lead_time=args.lead_time,
        base_feedback_gain=args.base_feedback_gain,
        move_to_start=not args.no_move_to_start,
        freeze_head=args.freeze_head,
        posture_duration=args.posture_duration,
        bring_up=args.bring_up,
        reset_fault=args.reset_fault,
        apply_cutoff_frequency=not args.keep_cutoff_frequency,
        audio=args.audio,
        audio_song_time=args.audio_song_time,
        audio_latency=args.audio_latency,
        safety=DanceSafetyConfig(
            max_tracking_error=args.max_tracking_error,
            joint_speed_factor=args.joint_speed_factor,
            max_state_age=args.max_state_age,
            max_loop_delay=args.max_loop_delay,
            max_schedule_slip=args.max_schedule_slip,
            min_link_distance=args.min_link_distance,
            stage_half_size=tuple(args.stage_half_size),
            max_base_position_error=args.max_base_position_error,
            max_start_posture_error=args.max_start_posture_error,
            max_base_yaw_error=args.max_base_yaw_error,
        ),
        allow_missing_checks=args.allow_missing_checks,
    )
    try:
        session.check_options(options)
    except ValueError as error:
        # a usage error, found before connecting to the robot
        print(f"error: {error}")
        return 2
    try:
        session.open(args.state_rate)
        result = session.run(options)
        print(result.summary)
        return {"completed": 0, "interrupted": 130}.get(result.outcome, 1)
    except (ContractError, RobotError, SafetyViolation, ValueError) as error:
        print(f"error: {error}")
        return 1
    except Exception as error:  # noqa: BLE001 - e.g. the SDK's RuntimeError when the connection drops
        print(f"error: {type(error).__name__}: {error}")
        # the run's record keeps the traceback; without a record it would be lost
        if session.last_result is None:
            traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        try:
            session.close()
        except Exception as error:  # noqa: BLE001 - a lost connection must not replace the exit code
            print(f"warning: could not disconnect: {type(error).__name__}: {error}")


if __name__ == "__main__":
    sys.exit(main())
