# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The conductor of a dance show against fake agents (``show_fake_agent.py``): one, two and three robots.

Most tests run on a simulated clock that the conductor and the agents share: the test advances it, asks the
conductor for its status rounds and its time-driven rules by hand, and nothing depends on how fast the machine
is. The requests themselves are real: signed HTTP on 127.0.0.1 with ports the system picks. A few tests at the end
use real time and the conductor's threads, for what only those show (heartbeats that stop, a stop that does not
wait for a dead agent).
"""

import dataclasses
import json
import subprocess
import sys
import threading
import time
from itertools import pairwise
from pathlib import Path
from random import Random

import pytest
from show_fake_agent import KEY, FakeAgent, FakeStage, SlowDevice

from rby1_reach_runtime import show_protocol as protocol
from rby1_reach_runtime.show_conductor import (
    NOT_THE_AGENTS_ANSWER,
    NOT_THIS_CONSOLES_ROBOT,
    STOP_AUDIO_NOT_SCHEDULED,
    STOP_GO_FAILED,
    STOP_NOT_CONFIRMED,
    STOP_OPEN_AGAIN,
    STOP_ROBOT_LOST,
    STOP_ROBOT_STOPPED,
    STOPS_NOT_SENT,
    AgentClient,
    AgentError,
    ConductorError,
    ConductorTiming,
    ShowConductor,
    audio_sync,
    connect_agents,
    unsigned_refusal_text,
)
from rby1_reach_runtime.show_preset import load_venue, parse_show_preset

OTHER_KEY = bytes(range(1, 33))
DEPLOY_DIR = Path(__file__).resolve().parents[1]
FAST = ConductorTiming(request_timeout=0.3, poll_timeout=0.15, stop_timeout=0.15, stop_wait=0.6)
"""Short waits [s, real time] for the tests in which an agent does not answer."""


def without_challenge(body: dict) -> dict:
    """The body of a request that starts something, without what its console had to put in besides: the
    challenge and the stop mark."""
    assert len(body[protocol.FIELD_CHALLENGE]) == 32
    assert protocol.stop_mark(body) is not None
    envelope = (protocol.FIELD_CHALLENGE, protocol.FIELD_CONSOLE, protocol.FIELD_STOPS)
    return {key: value for key, value in body.items() if key not in envelope}


@pytest.fixture()
def stage(tmp_path):
    stages = []

    def make(agents: dict[str, dict], **options) -> FakeStage:
        stages.append(FakeStage(tmp_path, agents, **options))
        return stages[-1]

    yield make
    for made in stages:
        made.close()


# ---------------------------------------------------------------------- robot table


def test_one_robot_from_idle_to_ready(stage):
    show = stage({"solo": {}})
    conductor, agent = show.conductor, show.agents["solo"]
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_SETUP
    row = show.row("solo")
    assert row["online"] and row["state"] == "IDLE" and row["controller"] is True
    assert row["problems"] == [] and row["ready"] is False
    assert row["status"]["config"]["model_version"] == "v1.2"
    with pytest.raises(ConductorError, match="solo is IDLE, not prepared"):
        conductor.arm()

    conductor.check("solo")
    assert show.row("solo")["result"]["outcome"] == "completed"
    assert agent.state == "IDLE"

    with pytest.raises(ConductorError, match="confirmation"):
        conductor.prepare("solo")
    assert agent.received(protocol.PATH_PREPARE) == []
    conductor.prepare("solo", confirmed=True)
    assert without_challenge(agent.received(protocol.PATH_PREPARE)[0].body) == {"confirmed": True}
    row = show.row("solo")
    assert row["state"] == "READY" and row["ready"] is True
    assert row["status"]["question"]["text"] == "Start the dance?"
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_READY

    with pytest.raises(ConductorError, match="no robot 'nobody'"):
        conductor.check("nobody")


def test_the_table_names_a_mismatch_a_dry_run_agent_and_a_robot_that_dances_on(stage):
    show = stage(
        {
            "left": {"expect": {"model_version": "v1.2"}},
            "right": {"expect": {"model_version": "v1.3"}, "model_version": "v1.2"},
            "third": {
                "expect": {"model_version": "v1.3", "contract_sha256": "cd" * 32},
                "model_version": "v1.3",
                "contract_sha256": "cd" * 32,
                "enable_motion": False,
                "on_link_loss": "continue",
            },
        }
    )
    assert show.row("left")["problems"] == []
    assert show.row("third")["problems"] == []
    (problem,) = show.row("right")["problems"]
    assert "expects hardware v1.3" in problem and "reports v1.2" in problem
    assert show.row("right")["expected"] == {"model_version": "v1.3", "contract_sha256": None}

    banners = {banner["kind"]: banner for banner in show.state()["show"]["banners"]}
    assert banners["dry_run"]["robots"] == ["third"]
    assert banners["link_loss_continue"]["robots"] == ["third"]
    assert show.row("third")["status"]["config"]["mode"] == "dry-run"

    # the robot that is not the expected one is never moved, and it keeps the show from being armed
    with pytest.raises(ConductorError, match="right is not prepared.*expects hardware v1.3"):
        show.conductor.prepare("right", confirmed=True)
    assert show.agents["right"].received(protocol.PATH_PREPARE) == []
    show.conductor.prepare("left", confirmed=True)
    show.conductor.prepare("third", confirmed=True)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_SETUP
    with pytest.raises(ConductorError, match="right: the preset expects hardware v1.3"):
        show.conductor.arm()
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_ARM) == []


def test_a_wrong_bundle_and_a_wrong_agent_name_are_problems(stage):
    show = stage(
        {
            "left": {"expect": {"contract_sha256": "12" * 32}},
            # the status is not signed: somebody on the way can change the name in it
            "right": {"reported_name": "somebody-else"},
        }
    )
    assert "expects the bundle contract 121212121212" in show.row("left")["problems"][0]
    assert "calls itself 'somebody-else', not 'right'" in show.row("right")["problems"][0]
    with pytest.raises(ConductorError, match="somebody-else"):
        show.conductor.prepare("right", confirmed=True)


def test_an_agent_that_does_not_answer_and_one_with_another_key(stage):
    show = stage({"left": {}, "right": {}}, timing=FAST)
    show.agents["right"].close()
    show.run(1.0)
    row = show.row("right")
    assert not row["online"] and row["state"] is None
    assert "no answer from its agent" in row["problems"][0]
    assert show.row("left")["online"]

    stranger = show.new_conductor(OTHER_KEY)
    try:
        stranger.poll("left")
        row = next(robot for robot in stranger.state()["robots"] if robot["name"] == "left")
        assert row["problems"] == [NOT_THIS_CONSOLES_ROBOT]
    finally:
        stranger.close()


def test_a_restarted_agent_gets_a_new_session(stage):
    show = stage({"solo": {}})
    show.conductor.prepare("solo", confirmed=True)
    show.agents["solo"].restart()
    show.conductor.poll("solo")
    assert "does not know the session" in show.row("solo")["error"]
    show.conductor.poll("solo")
    row = show.row("solo")
    assert row["error"] is None and row["state"] == "IDLE" and row["controller"] is True


def test_a_second_console_watches_until_it_may_take_over(stage):
    show = stage({"solo": {}})
    first = show.conductor
    first.prepare("solo", confirmed=True)
    second = show.new_conductor()
    try:
        second.set_operator_attached(True)
        second.poll("solo")
        row = next(robot for robot in second.state()["robots"] if robot["name"] == "solo")
        assert row["controller"] is False
        assert row["problems"] == ["another console controls this robot; this one can watch and stop"]
        # the first console is alive: the second one's command does not get through
        with pytest.raises(ConductorError, match="Another console controls this robot"):
            second.cancel("solo")
        assert show.agents["solo"].state == "READY"
        # the first console has been silent for longer than the controller timeout
        show.clock.advance(protocol.CONTROLLER_TIMEOUT + 1.0)
        second.cancel("solo")
        assert show.agents["solo"].last_result["outcome"] == "declined"
    finally:
        second.close()


def test_heartbeats_are_sent_only_while_an_operator_is_attached(stage):
    show = stage({"solo": {}})
    agent = show.agents["solo"]
    show.run(1.0)
    beats = len(agent.received(protocol.PATH_HEARTBEAT))
    assert beats >= 4 and agent.received(protocol.PATH_STATUS) == []

    show.conductor.set_operator_attached(False)
    show.run(1.0)
    assert len(agent.received(protocol.PATH_HEARTBEAT)) == beats
    assert len(agent.received(protocol.PATH_STATUS)) == 4
    assert agent.heartbeat_age() == pytest.approx(1.0)
    assert show.state()["operator"] == {"attached": False}
    show.conductor.set_operator_attached(True)
    show.conductor.prepare("solo", confirmed=True)
    show.conductor.set_operator_attached(False)
    with pytest.raises(ConductorError, match="No operator is attached"):
        show.conductor.arm()


def test_prepare_is_refused_while_no_operator_is_attached(stage):
    """Without an operator no heartbeat is sent, and an agent stops a Prepare whose console is silent: the robot
    would begin its posture move and be stopped in the middle of it."""
    show = stage({"solo": {"prepare_time": 6.0}}, attach=False)
    conductor, agent = show.conductor, show.agents["solo"]
    with pytest.raises(ConductorError, match="No operator is attached, so no heartbeat would keep the Prepare of solo"):
        conductor.prepare("solo", confirmed=True)
    assert agent.received(protocol.PATH_PREPARE) == [] and agent.state == "IDLE"
    # the confirmation is asked for first, as with an operator
    with pytest.raises(ConductorError, match="confirmation"):
        conductor.prepare("solo")
    # a check sends the robot nothing and is watched by nobody: it needs no operator
    conductor.check("solo")
    assert len(agent.received(protocol.PATH_CHECK)) == 1

    conductor.set_operator_attached(True)
    conductor.poll("solo")
    conductor.prepare("solo", confirmed=True)
    assert agent.state == "PREPARING"
    # the heartbeats keep it going beyond the silence its agent accepts
    show.run(protocol.LINK_LOSS_TIMEOUT_DEFAULT + 1.0)
    assert agent.state == "PREPARING" and agent.stop_cause is None


# ---------------------------------------------------------------------- arm


def test_arm_is_refused_while_a_clock_is_not_known_well_enough(stage):
    show = stage({"left": {"network_delay": (0.002, 0.002)}, "right": {"network_delay": (0.030, 0.0)}})
    show.prepare_all()
    with pytest.raises(ConductorError, match=r"not known well enough for right \(15\.0 ms\).*accepts 10\.0 ms"):
        show.conductor.arm()
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_ARM) == []
        assert agent.state == "READY"
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_READY
    assert show.row("left")["clock"]["within_gate"] is True
    assert show.row("right")["clock"]["within_gate"] is False
    assert show.row("right")["clock"]["uncertainty"] == pytest.approx(0.015)
    banners = {banner["kind"]: banner for banner in show.state()["show"]["banners"]}
    assert banners["clock_uncertainty"]["robots"] == ["right"]

    show.agents["right"].network_delay = (0.004, 0.002)
    show.conductor.arm()
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_ARMED
    assert [agent.state for agent in show.agents.values()] == ["ARMED", "ARMED"]
    assert "clock_uncertainty" not in {banner["kind"] for banner in show.state()["show"]["banners"]}
    # the clock is measured with 16 exchanges after one that only warms the connection up
    assert len(show.agents["left"].received(protocol.PATH_TIME)) == 2 * (protocol.CLOCK_EXCHANGES + 1)


def test_an_agent_that_refuses_the_arm_leaves_no_robot_armed(stage):
    show = stage({"left": {}, "right": {}})
    show.prepare_all()
    show.agents["right"].fail[protocol.PATH_ARM] = (409, "not now")
    with pytest.raises(ConductorError, match="right: not now"):
        show.conductor.arm()
    assert show.agents["left"].received(protocol.PATH_DISARM) != []
    assert [agent.state for agent in show.agents.values()] == ["READY", "READY"]
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_READY


def test_an_arm_ends_by_disarm_by_time_and_when_the_operator_leaves(stage):
    show = stage({"left": {}, "right": {}})
    conductor = show.conductor
    show.prepare_all()

    conductor.arm()
    assert show.state()["show"]["armed_until"] == pytest.approx(show.clock.now() + protocol.ARM_LIFETIME)
    conductor.disarm()
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_READY
    assert [agent.state for agent in show.agents.values()] == ["READY", "READY"]

    conductor.arm()
    show.run(protocol.ARM_LIFETIME - 1.0)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_ARMED
    show.run(2.0)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_READY
    with pytest.raises(ConductorError, match="GO needs an armed show"):
        conductor.go()

    conductor.arm()
    conductor.set_operator_attached(False)
    conductor.tick()
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_READY
    assert [agent.state for agent in show.agents.values()] == ["READY", "READY"]
    assert any("the operator is gone" in event["text"] for event in show.state()["log"])


def test_prepare_and_check_are_refused_while_the_show_is_armed(stage):
    show = stage({"solo": {}})
    show.prepare_all()
    show.conductor.arm()
    for command in (show.conductor.check, lambda name: show.conductor.prepare(name, confirmed=True)):
        with pytest.raises(ConductorError, match="The show is ARMED: disarm or stop it first"):
            command("solo")


# ---------------------------------------------------------------------- go

CLOCKS = [
    {"clock_offset": 150.0, "network_delay": (0.004, 0.001)},
    {"clock_offset": -20.0, "network_delay": (0.001, 0.003), "model_version": "v1.3"},
    {"clock_offset": 86400.25, "network_delay": (0.0005, 0.0005), "model_version": "v1.3"},
]
START_OFFSETS = [0.0, 0.5, -0.25]


@pytest.mark.parametrize("count", [1, 2, 3])
def test_go_gives_every_robot_its_start_on_its_own_clock(stage, count):
    names = ["left", "right", "third"][:count]
    show = stage(
        {
            name: {"dance_time": 3.0, "start_offset": START_OFFSETS[index], **CLOCKS[index]}
            for index, name in enumerate(names)
        }
    )
    show.prepare_all()
    show.conductor.arm()
    show.run(2.0)
    pressed = show.clock.now()
    t0 = show.conductor.go()
    # the clock exchanges of the GO take simulated time too: T0 is counted from the moment they are done
    assert pressed + 10.0 <= t0 == pytest.approx(pressed + 10.0, abs=0.5)
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_COUNTDOWN
    assert state["show"]["t0"] == t0 and state["show"]["show_time"] == pytest.approx(-10.0)

    for index, name in enumerate(names):
        agent = show.agents[name]
        (go,) = agent.received(protocol.PATH_GO)
        info = go.body["info"]
        wanted = t0 + START_OFFSETS[index]
        # what the agent was given, read back on the console's clock with the true offset of the two clocks
        error = agent.to_console(go.body["time"]) - wanted
        inbound, outbound = agent.network_delay
        assert abs(error) <= info["clock_uncertainty_s"] + 1e-6
        assert info["clock_uncertainty_s"] == pytest.approx((inbound + outbound) / 2.0, abs=1e-6)
        assert error == pytest.approx((inbound - outbound) / 2.0, abs=1e-6)
        assert go.body["show_id"] == state["show"]["id"] == info["show_id"]
        assert info["console_t0_s"] == t0 and info["start_offset_s"] == START_OFFSETS[index]
        assert info["robot"] == name and info["show"] == "expo"
        assert agent.state == "COUNTDOWN"
        row = show.row(name)
        assert row["show"]["start_console"] == pytest.approx(wanted)
        assert row["show"]["start_agent"] == go.body["time"]

    show.run(5.0)
    # every heartbeat of the countdown repeats the GO
    for name in names:
        beat = show.agents[name].received(protocol.PATH_HEARTBEAT)[-1]
        # the repeated GO carries no challenge: the silence rule and the GO window bound it
        sent = show.agents[name].received(protocol.PATH_GO)[0].body
        # the GO as it was sent, its stop mark included: a repeated GO is as old as the GO
        assert beat.body["go"] == {key: value for key, value in sent.items() if key != protocol.FIELD_CHALLENGE}
        assert protocol.stop_mark(beat.body["go"]) == protocol.stop_mark(sent) is not None
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_COUNTDOWN
    show.run(6.0)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_RUNNING
    assert [show.agents[name].state for name in names] == ["DANCING"] * count
    assert "go" not in show.agents[names[0]].received(protocol.PATH_HEARTBEAT)[-1].body
    show.run(3.0)
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_FINISHED and state["show"]["outcome"] == "completed"
    assert all(row["show"]["outcome"] == "completed" for row in state["robots"])
    assert state["show"]["stop"] is None
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_STOP) == []


def test_a_robot_whose_go_request_was_lost_takes_the_go_from_a_heartbeat(stage):
    show = stage({"solo": {"dance_time": 1.0}})
    agent = show.agents["solo"]
    t0 = show.to_countdown()
    go = agent.received(protocol.PATH_GO)[0].body
    # put the agent back to where a lost request would have left it
    agent._enter("ARMED", agent.now())
    agent._show_id, agent._go = go["show_id"], None
    show.run(0.25)
    assert agent.state == "COUNTDOWN"
    show.run(10.0)
    assert agent.state == "DANCING"
    assert agent.to_console(agent._go["time"]) == pytest.approx(t0)


def test_go_needs_an_armed_show_whose_robots_are_all_armed(stage):
    show = stage({"left": {}, "right": {}})
    show.prepare_all()
    with pytest.raises(ConductorError, match="GO needs an armed show"):
        show.conductor.go()
    show.conductor.arm()
    # the right robot lost its arm between two status rounds
    show.agents["right"]._enter("READY", show.agents["right"].now())
    show.conductor.poll_all()
    with pytest.raises(ConductorError, match=r"GO refused: right is not armed \(READY\)"):
        show.conductor.go()
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_GO) == []


def test_go_is_refused_when_a_clock_got_uncertain_after_the_arm(stage):
    show = stage({"left": {}, "right": {}})
    show.prepare_all()
    show.conductor.arm()
    show.agents["left"].network_delay = (0.05, 0.0)
    with pytest.raises(ConductorError, match="not known well enough for left"):
        show.conductor.go()
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_ARMED
    assert show.agents["right"].received(protocol.PATH_GO) == []
    show.agents["left"].network_delay = (0.0, 0.0)
    show.conductor.go()
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_COUNTDOWN


def test_robots_must_start_their_motions_at_the_same_motion_time(stage):
    show = stage({"left": {"start_time": 0.0}, "right": {"start_time": 3.0}})
    show.prepare_all()
    (problem,) = show.state()["show"]["problems"]
    assert "different motion times (left: 0.0, right: 3.0)" in problem
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_SETUP
    with pytest.raises(ConductorError, match="different motion times"):
        show.conductor.arm()


def test_with_music_every_robot_must_run_at_speed_one(stage):
    agents = {"left": {}, "right": {"speed_scale": 0.5}}
    show = stage(agents, audio={"file": "song.wav", "song_time": 1.5})
    show.prepare_all()
    assert show.row("right")["problems"] == ["its agent runs at speed 0.5; with music the speed must be 1"]
    with pytest.raises(ConductorError, match="with music the speed must be 1"):
        show.conductor.arm()

    # the text mode plays no music: the same robots may dance
    silent = stage(agents, audio={"file": "song.wav", "song_time": 1.5}, with_audio=False)
    silent.prepare_all()
    assert silent.row("right")["problems"] == []
    silent.conductor.arm()
    silent.conductor.go()
    assert silent.state()["audio"]["enabled"] is False and silent.state()["audio"]["deadline"] is None


def test_a_failed_go_stops_every_robot(stage):
    show = stage({"left": {"dance_time": 3.0}, "right": {"dance_time": 3.0}, "third": {"dance_time": 3.0}})
    show.prepare_all()
    show.conductor.arm()
    show.agents["right"].fail[protocol.PATH_GO] = (409, "The start time is not 3 to 20 s ahead.")
    with pytest.raises(ConductorError, match=r"GO failed \(right: The start time.*Every robot was sent a stop"):
        show.conductor.go()
    for agent in show.agents.values():
        # one attempt: on a new connection and, at the same time, on the session's
        stops = agent.received(protocol.PATH_STOP)
        assert 1 <= len(stops) <= 2 and {stop.body["reason"] for stop in stops} == {STOP_GO_FAILED}
        assert agent.last_result["outcome"] == "interrupted"
    state = show.state()
    assert state["show"]["stop"]["cause"] == STOP_GO_FAILED
    assert state["show"]["stop"]["robots"]["left"]["result"] == "stopped"
    assert state["show"]["state"] == protocol.CONDUCTOR_SETUP and state["show"]["t0"] is None
    # the robots that took the GO never start
    show.run(14.0)
    for name, agent in show.agents.items():
        assert agent.state == "DONE"
        if name != "right":
            assert agent.last_result["schedule"]["step0_delay_s"] is None


def test_a_stop_that_arrives_while_the_go_is_sent_wins(stage):
    show = stage({"left": {"dance_time": 3.0}, "right": {"dance_time": 3.0}})
    conductor = show.conductor
    show.prepare_all()
    conductor.arm()
    send_go = conductor._send_go

    def send_and_stop(armed_show, messages):
        failures = send_go(armed_show, messages)
        conductor.stop_all(protocol.STOP_OPERATOR, "pressed during the GO")
        return failures

    conductor._send_go = send_and_stop
    with pytest.raises(ConductorError, match="a stop arrived while the GO was sent"):
        conductor.go()
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_SETUP and state["show"]["t0"] is None
    for agent in show.agents.values():
        assert len(agent.received(protocol.PATH_GO)) == 1 and len(agent.received(protocol.PATH_STOP)) >= 2
        assert agent.last_result["outcome"] == "interrupted"
    show.run(14.0)
    assert [agent.state for agent in show.agents.values()] == ["DONE", "DONE"]
    # no heartbeat repeated the GO after the stop
    for agent in show.agents.values():
        assert all("go" not in beat.body for beat in agent.received(protocol.PATH_HEARTBEAT))


def test_an_agent_that_does_not_answer_the_go_stops_every_robot(stage):
    show = stage({"left": {"dance_time": 3.0}, "right": {"dance_time": 3.0}}, timing=FAST)
    show.prepare_all()
    show.conductor.arm()
    estimates = show.conductor._measure_all
    # silent from the GO request on: the clock exchanges of the GO are still answered
    show.conductor._measure_all = lambda: (estimates(), show.agents["right"].go_silent())[0]
    show.agents["right"].hang_time = 1.0
    with pytest.raises(ConductorError, match="GO failed.*right: no answer; it may still be carried out within 2 s"):
        show.conductor.go()
    assert len(show.agents["left"].received(protocol.PATH_STOP)) >= 1
    assert show.agents["left"].last_result["outcome"] == "interrupted"
    assert show.state()["show"]["stop"]["robots"]["left"]["result"] == "stopped"


# ---------------------------------------------------------------------- music


def test_missing_music_confirmation_stops_every_robot_before_the_first_start(stage):
    show = stage(
        {"left": {"dance_time": 3.0, "start_offset": -1.0}, "right": {"dance_time": 3.0}},
        audio={"file": "song.wav", "song_time": 1.5},
    )
    t0 = show.to_countdown()
    audio = show.state()["audio"]
    # the left robot starts a second before T0, so the page has until three seconds before T0
    assert audio["deadline"] == pytest.approx(t0 - 1.0 - protocol.AUDIO_SCHEDULED_DEADLINE)
    assert audio["scheduled"] is False and audio["stop"] is False

    show.run(audio["deadline"] - show.clock.now() - 0.25)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_COUNTDOWN
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_STOP) == []

    show.run(0.5)
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_FINISHED and state["show"]["outcome"] == "stopped"
    assert state["show"]["stop"]["cause"] == STOP_AUDIO_NOT_SCHEDULED
    assert state["audio"]["stop"] is True
    for name, agent in show.agents.items():
        stop = agent.received(protocol.PATH_STOP)[0]
        start = agent.received(protocol.PATH_GO)[0].body["time"]
        assert stop.received < start - 1.0, f"{name} was stopped too late"
    show.run(5.0)
    for agent in show.agents.values():
        result = agent.last_result
        assert result["outcome"] == "interrupted" and result["schedule"]["step0_delay_s"] is None
    with pytest.raises(ConductorError, match="No show with this id is counting down"):
        show.conductor.audio_scheduled(state["show"]["id"], {})
    assert show.show_log()["stops"][0]["cause"] == STOP_AUDIO_NOT_SCHEDULED


def test_a_confirmed_music_start_lets_the_show_run(stage, tmp_path):
    show = stage(
        {"left": {"dance_time": 2.0, "start_time": 4.0}, "right": {"dance_time": 2.0, "start_time": 4.0}},
        audio={"file": "song.wav", "song_time": 1.5},
    )
    conductor = show.conductor
    assert {banner["kind"] for banner in show.state()["show"]["banners"]} == {"not_calibrated"}
    venue = conductor.set_venue({"output_trim": 0.120, "late_bias": 0.015, "device": "hall", "calibrated": True})
    assert venue.is_calibrated and load_venue(tmp_path / "expo.venue.json") == venue
    assert show.state()["venue"]["output_trim"] == 0.120
    assert show.state()["show"]["banners"] == []
    with pytest.raises(ConductorError, match="output_trim must be a number of seconds"):
        conductor.set_venue({"output_trim": 120})
    conductor.audio_log([{"kind": "device", "label": "hall"}])

    t0 = show.to_countdown()
    audio = show.state()["audio"]
    assert audio["target"] == pytest.approx(t0 + 0.015 - 0.120)
    # the motion starts 4 s into itself, so the song is heard from 4 s after its position at motion time 0
    assert audio["song_position"] == pytest.approx(1.5 + 4.0)
    with pytest.raises(ConductorError, match="scheduled already"):
        conductor.set_venue({"output_trim": 0.0})
    with pytest.raises(ConductorError, match="No show with this id"):
        conductor.audio_scheduled("another-show", {})

    show.run(3.0)
    show_id = show.state()["show"]["id"]
    conductor.audio_scheduled(
        show_id,
        {
            "when": 12.5,
            "scheduled_console_time": audio["target"] + 0.0004,
            "output_latency": 0.02,
            "carried_s": 0.0,
        },
    )
    assert show.state()["audio"]["scheduled"] is True
    show.run(8.0)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_RUNNING
    conductor.audio_log(
        [
            {"kind": "timestamp", "context_time": 20.0, "performance_time": 5000.0, "show_id": show_id},
            {"kind": "timestamp", "context_time": 21.0005, "performance_time": 6000.0, "show_id": show_id},
            "not an entry",
        ]
    )
    show.run(3.0)
    assert show.state()["show"]["outcome"] == "completed" and show.state()["audio"]["stop"] is False

    log = show.show_log()
    assert log["venue"]["output_trim"] == 0.120
    assert log["audio"]["scheduled"]["when"] == 12.5
    assert log["audio"]["scheduled"]["before_t0_s"] == pytest.approx(t0 - (show.clock.now() - 11.0), abs=0.5)
    assert [entry["kind"] for entry in log["audio"]["log"]] == ["device", "timestamp", "timestamp"]
    sync = log["sync"]["audio"]
    assert sync["scheduled_minus_target_s"] == pytest.approx(0.0004)
    assert sync["scheduled_minus_t0_s"] == pytest.approx(0.015 - 0.120 + 0.0004)
    assert sync["clock_drift_s"] == pytest.approx(0.0005) and sync["clock_drift_span_s"] == pytest.approx(1.0)
    # what the page said of its own timestamps, for whoever judges the venue's calibration
    assert sync["carried_s"] == 0.0 and sync["output_latency_s"] == 0.02


def test_audio_sync_without_reports():
    assert audio_sync(None, [], 10.0, 9.9) == {
        "scheduled_minus_t0_s": None,
        "scheduled_minus_target_s": None,
        "clock_drift_s": None,
        "clock_drift_span_s": None,
        "timestamp_pairs": 0,
        "carried_s": None,
        "output_latency_s": None,
    }
    # a context that does not run yet reports zeros: no pair to measure with
    assert audio_sync({}, [{"context_time": 0.0, "performance_time": 0.0}], None, None)["timestamp_pairs"] == 0


# ---------------------------------------------------------------------- a robot stops or is lost


def test_a_robot_that_stops_during_the_show_stops_the_others(stage):
    show = stage({"left": {"dance_time": 5.0, "stop_after": 1.0}, "right": {"dance_time": 5.0}})
    show.to_countdown()
    show.run(10.5)
    assert [agent.state for agent in show.agents.values()] == ["DANCING", "DANCING"]
    show.run(1.0)
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_FINISHED and state["show"]["outcome"] == "stopped"
    assert state["show"]["stop"]["cause"] == STOP_ROBOT_STOPPED
    assert "left (stopped: [tracking]" in state["show"]["stop"]["text"]
    assert show.agents["right"].state == "DONE"
    assert show.agents["right"].last_result["outcome"] == "interrupted"
    assert show.agents["right"].stop_cause == protocol.STOP_OPERATOR
    show.run(0.5)
    log = show.show_log()
    assert log["complete"] is True and log["outcome"] == "stopped"
    assert log["robots"]["left"]["outcome"] == "stopped" and "tracking" in log["robots"]["left"]["reason"]
    assert log["robots"]["right"]["result"]["outcome"] == "interrupted"
    assert log["stops"][0]["robots"]["right"]["result"] == "stopped"


def test_with_continue_the_others_dance_on(stage):
    show = stage(
        {
            "left": {"dance_time": 5.0, "stop_after": 1.0, "position": [0.0, 2.0, 0.0]},
            "right": {"dance_time": 5.0, "position": [0.0, -2.0, 0.0]},
        },
        on_robot_stop="continue",
    )
    assert show.state()["show"]["problems"] == []
    show.to_countdown()
    show.run(12.0)
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_RUNNING
    assert show.row("left")["show"]["outcome"] == "stopped"
    banners = {banner["kind"]: banner for banner in state["show"]["banners"]}
    assert banners["robot_stopped"]["robots"] == ["left"]
    assert show.agents["right"].state == "DANCING"
    show.run(4.0)
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_FINISHED and state["show"]["outcome"] == "incomplete"
    assert state["show"]["stop"] is None
    assert show.agents["right"].received(protocol.PATH_STOP) == []
    assert show.agents["right"].last_result["outcome"] == "completed"


def test_continue_is_refused_for_stages_that_overlap(stage):
    show = stage(
        {
            "left": {"stage_half_size": (1.0, 1.0), "position": [0.0, 0.75, 0.0]},
            "right": {"stage_half_size": (1.0, 1.0), "position": [0.0, -0.75, 0.0]},
        },
        on_robot_stop="continue",
    )
    show.prepare_all()
    (problem,) = show.state()["show"]["problems"]
    assert "the stages of 'left' and 'right' overlap" in problem
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_SETUP
    with pytest.raises(ConductorError, match="the stages of 'left' and 'right' overlap"):
        show.conductor.arm()
    assert show.agents["left"].received(protocol.PATH_ARM) == []


def test_a_robot_that_declines_its_start_counts_as_stopped(stage):
    show = stage({"left": {"decline_start": "start time missed"}, "right": {"dance_time": 5.0}})
    show.to_countdown()
    show.run(11.0)
    state = show.state()
    assert state["show"]["stop"]["cause"] == STOP_ROBOT_STOPPED
    assert "left (declined: start time missed)" in state["show"]["stop"]["text"]
    assert show.agents["right"].last_result["outcome"] == "interrupted"


def test_a_restarted_agent_counts_as_a_stopped_robot(stage):
    show = stage({"left": {"dance_time": 5.0}, "right": {"dance_time": 5.0}})
    show.to_countdown()
    show.run(11.0)
    show.agents["left"].restart()
    show.run(1.0)
    state = show.state()
    assert state["show"]["stop"]["cause"] == STOP_ROBOT_STOPPED
    assert "left (its agent is IDLE)" in state["show"]["stop"]["text"]
    assert show.agents["right"].last_result["outcome"] == "interrupted"


def test_a_robot_that_is_lost_during_the_show_stops_the_others(stage):
    show = stage({"left": {"dance_time": 8.0}, "right": {"dance_time": 8.0}}, timing=FAST)
    show.agents["left"].hang_time = 0.5
    show.to_countdown()
    show.run(10.5)
    show.agents["left"].go_silent()
    show.run(2.0, step=0.5)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_RUNNING
    show.run(2.0, step=0.5)
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_FINISHED
    assert state["show"]["stop"]["cause"] == STOP_ROBOT_LOST and "left" in state["show"]["stop"]["text"]
    assert show.agents["right"].last_result["outcome"] == "interrupted"
    assert state["show"]["stop"]["robots"]["right"]["result"] == "stopped"
    assert state["show"]["stop"]["robots"]["left"]["result"] in ("pending", "unconfirmed")
    assert show.row("left")["show"]["lost"] is True
    # the silent agent saw no heartbeat either, and stopped its robot by its own rule
    assert show.agents["left"].state == "DONE"
    assert show.agents["left"].stop_cause == protocol.STOP_LINK_LOSS


# ---------------------------------------------------------------------- stop


def test_stop_all_during_the_countdown_and_the_show_log(stage):
    show = stage({"left": {"dance_time": 3.0}, "right": {"dance_time": 3.0}})
    t0 = show.to_countdown()
    show.run(4.0)
    results = show.conductor.stop_all(protocol.STOP_OPERATOR, "pressed")
    assert results == {"left": "stopped", "right": "stopped"}
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_FINISHED
    assert state["show"]["stop"]["show_time"] == pytest.approx(-6.0, abs=0.3)
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_STOP)[0].body["reason"] == protocol.STOP_OPERATOR
        assert agent.state == "DONE"
    show.run(1.0)
    log = show.show_log()
    assert log["t0_console_s"] == t0 and log["outcome"] == "stopped" and log["complete"] is True
    assert log["stops"][0]["cause"] == protocol.STOP_OPERATOR and log["stops"][0]["text"] == "pressed"
    assert log["robots"]["left"]["result"]["outcome"] == "interrupted"
    assert log["sync"]["robots"]["left"]["step0_delay_s"] is None

    # the next show begins with the first prepare
    show.prepare_all()
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_READY


def test_stop_all_stops_robots_that_are_only_prepared_or_armed(stage):
    show = stage({"left": {"prepare_time": 30.0}, "right": {}})
    show.prepare_all()
    assert [agent.state for agent in show.agents.values()] == ["PREPARING", "READY"]
    assert show.conductor.stop_all() == {"left": "stopped", "right": "stopped"}
    assert [agent.state for agent in show.agents.values()] == ["DONE", "DONE"]
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_SETUP

    show.agents["left"].prepare_time = 0.0
    show.prepare_all()
    show.conductor.arm()
    show.conductor.stop_all()
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_SETUP
    assert [agent.state for agent in show.agents.values()] == ["DONE", "DONE"]


def test_a_dance_process_that_ignores_the_stop_is_reported(stage):
    show = stage({"solo": {"dance_time": 30.0}})
    show.agents["solo"].ignore_stop = True
    show.to_countdown()
    show.run(11.0)
    show.conductor.stop_all()
    show.run(0.5)
    assert show.row("solo")["state"] == "DANCING"
    assert show.row("solo")["problems"] == ["its dance process did not end after a stop"]


# ---------------------------------------------------------------------- show log


def test_show_log_of_a_show_with_two_hardware_versions(stage, tmp_path):
    show = stage(
        {
            "left": {"dance_time": 2.0, "clock_offset": 150.0, "network_delay": (0.002, 0.001)},
            "right": {"dance_time": 2.0, "clock_offset": -20.0, "model_version": "v1.3", "start_offset": 0.02},
        }
    )
    t0 = show.to_countdown()
    first = json.loads(next((tmp_path / "shows_log").glob("*_expo/show.json")).read_text())
    assert first["complete"] is False and first["t0_console_s"] == t0 and first["outcome"] is None

    show.run(11.0)
    # the right robot's clock runs away by 3 ms during the show
    show.agents["right"].clock_offset += 0.003
    show.run(2.0)
    state = show.state()
    path = Path(state["show"]["log"])
    assert path.name == "show.json" and path.parent.parent == tmp_path / "shows_log"
    assert path.parent.name.endswith("_expo") and len(path.parent.name) == len("20261228_164037_expo")
    log = json.loads(path.read_text())
    assert log["schema_version"] == 1 and log["name"] == "expo" and log["show_id"] == state["show"]["id"]
    assert log["preset"] == show.preset.raw and log["complete"] is True and log["outcome"] == "completed"
    assert log["lead_time_s"] == 10.0 and log["audio"] is None and log["stops"] == []

    left, right = log["robots"]["left"], log["robots"]["right"]
    assert left["status_at_go"]["state"] == "ARMED"
    assert left["status_at_go"]["config"]["model_version"] == "v1.2"
    assert right["status_at_go"]["config"]["model_version"] == "v1.3"
    for entry in (left, right):
        assert set(entry["clock"]) == {"arm", "go", "after", "after_delay_s"}
        assert entry["clock"]["go"]["samples"] == protocol.CLOCK_EXCHANGES
        assert entry["result"]["outcome"] == "completed" and entry["outcome"] == "completed"
        assert entry["schedule"]["show_id"] == log["show_id"]
    assert left["clock"]["go"]["offset"] == pytest.approx(150.0, abs=0.001)
    assert left["clock"]["go"]["uncertainty"] == pytest.approx(0.0015)
    assert left["start_time"]["console_s"] == t0 and right["start_time"]["console_s"] == pytest.approx(t0 + 0.02)
    assert right["start_time"]["agent_s"] == pytest.approx(t0 + 0.02 - 20.0)
    assert right["start_offset_s"] == 0.02

    sync = log["sync"]
    assert sync["audio"] is None
    assert sync["robots"]["left"] == {
        "step0_delay_s": 0.0002,
        "first_command_delay_s": 0.0011,
        "max_slip_s": pytest.approx(0.0004),
        "clock_drift_s": pytest.approx(0.0, abs=1e-9),
        "clock_uncertainty_s": pytest.approx(0.0015),
    }
    assert sync["robots"]["right"]["clock_drift_s"] == pytest.approx(0.003)
    assert any("the show is over" in event["text"] for event in log["events"])


def test_a_show_log_that_cannot_be_written_does_not_disturb_the_show(stage, tmp_path):
    show = stage({"solo": {"dance_time": 1.0}})
    (tmp_path / "shows_log").write_text("a file where the directory should be")
    show.to_countdown()
    show.run(12.0)
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_FINISHED and state["show"]["outcome"] == "completed"
    assert "could not be written" in state["show"]["log_error"]


def test_the_state_is_one_json_object(stage):
    show = stage({"left": {}, "right": {}}, audio={"file": "song.wav", "song_time": 0.0})
    state = json.loads(json.dumps(show.state(), allow_nan=False))
    assert set(state) == {"version", "time", "show", "audio", "venue", "operator", "robots", "log"}
    assert set(state["show"]) == {
        "name",
        "state",
        "problems",
        "banners",
        "lead_time",
        "max_clock_uncertainty",
        "on_robot_stop",
        "id",
        "armed_until",
        "t0",
        "show_time",
        "outcome",
        "stop",
        "log",
        "log_error",
    }
    assert set(state["audio"]) == {
        "enabled",
        "file",
        "song_time",
        "song_position",
        "target",
        "deadline",
        "scheduled",
        "stop",
    }
    assert set(state["venue"]) == {"output_trim", "late_bias", "device", "calibrated", "error"}
    assert set(state["robots"][0]) == {
        "name",
        "agent",
        "expected",
        "start_offset",
        "position",
        "online",
        "state",
        "controller",
        "ready",
        "problems",
        "error",
        "status",
        "status_age",
        "clock",
        "show",
        "result",
        "stop",
    }
    assert state["robots"][0]["stop"] is None
    version = state["version"]
    assert show.conductor.wait_change(version, 0.0) is False
    show.conductor.prepare("left", confirmed=True)
    assert show.conductor.wait_change(version, 0.0) is True


# ---------------------------------------------------------------------- the name, the challenge and the clock answers


def test_a_robot_whose_agent_has_another_name_cannot_be_commanded_or_stopped(stage):
    """Every request is signed for the robot's name in the preset: an agent started under another name refuses
    them all, the stop included, and the console says so instead of 'no answer'."""
    show = stage({"left": {}, "right": {"agent_name": "stage-right"}}, timing=FAST)
    right = show.agents["right"]
    row = show.row("right")
    assert not row["online"] and row["problems"] == [NOT_THIS_CONSOLES_ROBOT]
    assert "this console cannot command or stop this robot: name mismatch" in NOT_THIS_CONSOLES_ROBOT
    for command in (show.conductor.check, lambda name: show.conductor.prepare(name, confirmed=True)):
        with pytest.raises(ConductorError, match="right: this console cannot command or stop this robot"):
            command("right")
    assert right.received(protocol.PATH_CHECK) == [] and right.received(protocol.PATH_PREPARE) == []

    assert show.conductor.stop_all() == {"left": "stopped", "right": "unconfirmed"}
    entry = show.state()["show"]["stop"]["robots"]["right"]
    assert entry["detail"] == NOT_THIS_CONSOLES_ROBOT
    assert {request.status for request in right.received(protocol.PATH_STOP)} == {401}
    assert show.row("right")["problems"] == [STOP_NOT_CONFIRMED, NOT_THIS_CONSOLES_ROBOT]


def test_a_command_asks_for_a_new_challenge_when_the_held_one_is_old(stage):
    show = stage({"solo": {}})
    agent = show.agents["solo"]
    assert agent.received(protocol.PATH_STATUS) == []
    # no status round for longer than a challenge is accepted
    show.clock.advance(protocol.CHALLENGE_LIFETIME + 3.0)
    show.conductor.check("solo")
    # the console asked for the status first, so the agent never saw the old challenge
    assert [request.status for request in agent.received(protocol.PATH_CHECK)] == [200]
    assert len(agent.received(protocol.PATH_STATUS)) == 1
    asked = agent.requests.index(agent.received(protocol.PATH_STATUS)[0])
    assert asked < agent.requests.index(agent.received(protocol.PATH_CHECK)[0])

    # a challenge that just arrived is used as it is
    show.conductor.poll("solo")
    show.conductor.prepare("solo", confirmed=True)
    assert len(agent.received(protocol.PATH_STATUS)) == 1
    assert [request.status for request in agent.received(protocol.PATH_PREPARE)] == [200]


def test_a_command_refused_as_stale_is_sent_once_more_and_only_once(stage):
    show = stage({"solo": {"check_time": 0.0}})
    agent = show.agents["solo"]
    # a client whose clock stands still takes its challenge for new whatever its age
    client = AgentClient("127.0.0.1", agent.port, KEY, agent="solo", timeout=0.5, now=lambda: 0.0)
    try:
        client.open_session()
        show.clock.advance(protocol.CHALLENGE_LIFETIME + 1.0)
        assert client.command(protocol.PATH_CHECK, {})["name"] == "solo"
        first, second = agent.received(protocol.PATH_CHECK)
        assert (first.status, second.status) == (409, 200)
        # signed anew: a new counter and the challenge of the refusal
        assert first.headers != second.headers and first.body != second.body

        agent.stale.add(protocol.PATH_CHECK)
        with pytest.raises(AgentError) as stale:
            client.command(protocol.PATH_CHECK, {})
        assert stale.value.code == protocol.ERROR_STALE and stale.value.status == 409
        assert [request.status for request in agent.received(protocol.PATH_CHECK)[2:]] == [409, 409]
        # what calls a start off carries no challenge and is never held back by one
        agent.stale.clear()
        show.clock.advance(protocol.CHALLENGE_LIFETIME + 1.0)
        with pytest.raises(AgentError, match="Cancel needs READY or ARMED"):
            client.command(protocol.PATH_CANCEL, {})
        assert protocol.FIELD_CHALLENGE not in agent.received(protocol.PATH_CANCEL)[0].body
    finally:
        client.close()


def test_a_command_without_an_answer_may_still_be_carried_out(stage):
    show = stage({"solo": {}}, timing=FAST)
    agent = show.agents["solo"]
    agent.hold[protocol.PATH_PREPARE] = agent.hold[protocol.PATH_CHECK] = 0.5
    agent.hold[protocol.PATH_CANCEL] = 0.5
    for command in (show.conductor.check, lambda name: show.conductor.prepare(name, confirmed=True)):
        with pytest.raises(ConductorError, match=r"solo: no answer; it may still be carried out within 2 s \("):
            command("solo")
    # a command that starts nothing can do no harm later
    with pytest.raises(ConductorError, match="solo: no answer from its agent"):
        show.conductor.cancel("solo")

    # a command that never left (no session could be opened) cannot be carried out later
    agent.hold.clear()
    agent.restart()
    show.conductor.poll("solo")
    agent.hold[protocol.PATH_SESSION] = 0.5
    with pytest.raises(ConductorError, match="solo: no answer from its agent"):
        show.conductor.check("solo")
    assert agent.state == "IDLE"


def test_clock_answers_that_were_changed_on_the_way_keep_the_show_from_being_armed(stage):
    show = stage({"left": {}, "right": {}})
    show.prepare_all()
    # somebody between the console and the right robot shifts the agent's readings by half a second
    show.agents["right"].time_shift = 0.5
    with pytest.raises(ConductorError, match="right: its agent's clock could not be measured.*only 0 of the 16"):
        show.conductor.arm()
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_ARM) == []
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_READY

    show.agents["right"].time_shift = 0.0
    show.conductor.arm()
    show.agents["right"].time_shift = -0.5
    with pytest.raises(ConductorError, match="right: its agent's clock could not be measured"):
        show.conductor.go()
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_GO) == []


def test_go_uses_the_clock_measured_at_the_go_not_the_one_of_the_arm(stage):
    show = stage({"solo": {"clock_offset": 150.0, "network_delay": (0.002, 0.002)}})
    agent = show.agents["solo"]
    show.prepare_all()
    show.conductor.arm()
    # the agent's clock was set between the arm and the GO
    agent.clock_offset += 0.25
    show.conductor.poll_all()
    t0 = show.conductor.go()
    (go,) = agent.received(protocol.PATH_GO)
    assert go.body["info"]["clock_offset_s"] == pytest.approx(150.25, abs=1e-6)
    assert agent.to_console(go.body["time"]) == pytest.approx(t0, abs=1e-6)


# ---------------------------------------------------------------------- what the GO checks again


def test_go_needs_an_attached_operator(stage):
    show = stage({"solo": {}})
    show.prepare_all()
    show.conductor.arm()
    # no round of the rules yet: the arm has not been taken back
    show.conductor.set_operator_attached(False)
    with pytest.raises(ConductorError, match="No operator is attached"):
        show.conductor.go()
    assert show.agents["solo"].received(protocol.PATH_GO) == []


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"reported_name": "somebody-else"}, "right: the agent at .* calls itself 'somebody-else'"),
        ({"speed_scale": 0.5}, "right: its agent runs at speed 0.5; with music the speed must be 1"),
        ({"start_time": 3.0}, "the agents start their motions at different motion times"),
        ({"model_version": "v1.3"}, "right: the preset expects hardware v1.2"),
    ],
)
def test_go_checks_again_what_the_arm_checked(stage, change, reason):
    show = stage(
        {"left": {}, "right": {"expect": {"model_version": "v1.2"}}}, audio={"file": "song.wav", "song_time": 0.0}
    )
    show.prepare_all()
    show.conductor.arm()
    for key, value in change.items():
        setattr(show.agents["right"], key, value)
    show.conductor.poll_all()
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_ARMED
    with pytest.raises(ConductorError, match=f"GO refused: .*{reason}"):
        show.conductor.go()
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_GO) == []


def test_go_needs_a_status_that_is_not_old(stage):
    show = stage({"left": {}, "right": {}})
    show.prepare_all()
    show.conductor.arm()
    # no status round for longer than a status counts as an answer; no round of the rules either
    show.clock.advance(show.timing.status_limit(True) + 0.5)
    show.conductor.poll("left")
    with pytest.raises(ConductorError, match=r"GO refused: .*right is not armed \(no answer\)"):
        show.conductor.go()
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_GO) == []


def test_go_needs_a_status_of_after_the_arm_from_every_robot(stage):
    """The second look of a GO is at what each agent reported after it was armed for this show. A status of
    before, although it says ARMED and is not old, is of an earlier arm and says nothing about this one."""
    show = stage({"left": {}, "right": {}})
    conductor, right = show.conductor, show.agents["right"]
    show.prepare_all()
    conductor.arm()
    assert show.row("right")["state"] == "ARMED"
    # from here on the answers to this robot's heartbeats are lost; everything else gets through
    right.refuse[protocol.PATH_HEARTBEAT] = (503, "lost on the way")
    conductor.disarm()
    assert [agent.state for agent in show.agents.values()] == ["READY", "READY"]
    # the console still holds the status of the first arm, and within the time a status counts it calls the
    # robot ready by it
    assert show.row("right")["state"] == "ARMED" and show.state()["show"]["state"] == protocol.CONDUCTOR_READY
    conductor.arm()
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_ARMED
    assert [agent.state for agent in show.agents.values()] == ["ARMED", "ARMED"]
    row = show.row("right")
    assert row["online"] and row["state"] == "ARMED" and "HTTP status 503, not signed by the agent" in row["error"]
    with pytest.raises(ConductorError, match=r"GO refused: right is not armed \(no answer\)"):
        conductor.go()
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_GO) == []
    # nothing was stopped for it: the robots are still armed, and the GO passes once the robot reported
    assert [agent.state for agent in show.agents.values()] == ["ARMED", "ARMED"]
    del right.refuse[protocol.PATH_HEARTBEAT]
    conductor.poll("right")
    conductor.go()
    assert [agent.state for agent in show.agents.values()] == ["COUNTDOWN", "COUNTDOWN"]


def test_cancel_is_refused_during_the_countdown_and_the_show_and_nothing_is_sent(stage):
    """Calling a start off is for a prepared robot. Once the show counts down or runs, the operator is told to
    use STOP, and no agent is asked: what an agent would answer must not be what keeps a show in one piece."""
    show = stage({"left": {"dance_time": 5.0}, "right": {"dance_time": 5.0}})
    show.to_countdown()
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_COUNTDOWN
    with pytest.raises(ConductorError, match="The show is counting down or running: use STOP"):
        show.conductor.cancel("left")
    show.run(11.0)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_RUNNING
    with pytest.raises(ConductorError, match="The show is counting down or running: use STOP"):
        show.conductor.cancel("right")
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_CANCEL) == [] and agent.state == "DANCING"
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_RUNNING


def test_the_console_ends_an_arm_by_its_own_clock(stage):
    # the agent would stay armed for ten minutes: what ends the arm here is the console's own time limit
    show = stage({"solo": {"arm_lifetime": 600.0}}, timing=ConductorTiming(arm_lifetime=5.0))
    show.prepare_all()
    show.conductor.arm()
    show.run(4.0)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_ARMED and show.agents["solo"].state == "ARMED"
    assert show.agents["solo"].received(protocol.PATH_DISARM) == []
    show.run(2.0)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_READY
    assert any("no GO within 5 s" in event["text"] for event in show.state()["log"])
    assert show.agents["solo"].received(protocol.PATH_DISARM) != [] and show.agents["solo"].state == "READY"


def test_with_continue_a_lost_robot_is_given_up_when_its_dance_must_be_over(stage):
    show = stage(
        {
            "left": {"dance_time": 3.0, "motion_duration": 3.0, "position": [0.0, 2.0, 0.0]},
            "right": {"dance_time": 3.0, "motion_duration": 3.0, "position": [0.0, -2.0, 0.0]},
        },
        on_robot_stop="continue",
        timing=FAST,
    )
    show.agents["left"].hang_time = 0.3
    show.to_countdown()
    show.run(10.5)
    show.agents["left"].go_silent()
    # the right robot ends its dance; the left one is lost, but its dance may still run
    show.run(4.0, step=0.5)
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_RUNNING
    assert show.row("left")["show"]["lost"] is True and show.row("right")["show"]["outcome"] == "completed"
    banners = {banner["kind"]: banner for banner in state["show"]["banners"]}
    assert banners["robot_stopped"]["robots"] == ["left"]
    # by now the left robot's dance is over whatever happened: the show does not wait for it for ever
    show.run(3.0, step=0.5)
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_FINISHED and state["show"]["outcome"] == "incomplete"
    assert state["show"]["stop"] is None and show.agents["right"].received(protocol.PATH_STOP) == []


# ---------------------------------------------------------------------- arm and disarm when an answer is lost


def test_an_arm_whose_answer_is_lost_disarms_that_robot_too(stage):
    show = stage({"left": {}, "right": {}}, timing=FAST)
    show.prepare_all()
    # the right agent takes the arm, but its answer does not come back
    show.agents["right"].lost_answers[protocol.PATH_ARM] = 0.6
    with pytest.raises(ConductorError, match="right: no answer; it may still be carried out within 2 s"):
        show.conductor.arm()
    assert [len(agent.received(protocol.PATH_DISARM)) for agent in show.agents.values()] == [1, 1]
    assert [agent.state for agent in show.agents.values()] == ["READY", "READY"]
    show.agents["right"].lost_answers.clear()
    show.conductor.poll_all()
    show.conductor.arm()
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_ARMED


def test_disarm_is_accepted_in_every_state_and_sent_to_every_agent(stage):
    show = stage({"left": {}, "right": {}})
    show.conductor.disarm()
    assert [len(agent.received(protocol.PATH_DISARM)) for agent in show.agents.values()] == [1, 1]
    show.prepare_all()
    # an agent that is armed although its console is not: an Arm whose answer and whose disarm were both lost
    right = show.agents["right"]
    right._enter("ARMED", right.now())
    right._show_id = "lost"
    show.conductor.poll_all()
    # the console cannot tell: for it the robot is ready
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_READY and show.row("right")["state"] == "ARMED"
    show.conductor.disarm()
    assert right.state == "READY" and show.row("right")["state"] == "READY"
    show.conductor.arm()
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_ARMED
    show.conductor.disarm()
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_READY
    assert [agent.state for agent in show.agents.values()] == ["READY", "READY"]


# ---------------------------------------------------------------------- a stop while a command is on its way


@pytest.mark.parametrize("command", ["prepare", "check"])
@pytest.mark.parametrize("keeps_stop_marks", [True, False])
def test_a_stop_while_a_command_is_on_its_way_is_sent_again_after_it(stage, command, keeps_stop_marks):
    """The stop reaches an idle agent first and is answered; then the command arrives. The agent refuses it: its
    console made it before that stop. An agent that would not (one that keeps no stop marks) starts a process,
    and the console must not leave it at that: either way it sends the stop again when the command is back."""
    show = stage({"solo": {"prepare_time": 30.0, "check_time": 30.0}})
    conductor, agent = show.conductor, show.agents["solo"]
    agent.keeps_stop_marks = keeps_stop_marks
    path = protocol.PATH_PREPARE if command == "prepare" else protocol.PATH_CHECK
    agent.delay[path] = 1.0
    refusals = []

    def send() -> None:
        try:
            if command == "prepare":
                conductor.prepare("solo", confirmed=True)
            else:
                conductor.check("solo")
        except ConductorError as error:
            refusals.append(str(error))

    thread = threading.Thread(target=send)
    thread.start()
    wait_until(conductor._command_lock.locked)
    time.sleep(0.2)
    assert agent.state == "IDLE"
    assert conductor.stop_all() == {"solo": "stopped"}
    thread.join(5.0)
    assert not thread.is_alive()

    what = "Prepare" if command == "prepare" else "Check"
    assert refusals == [f"solo: a stop arrived while the {what} of solo was sent. Every robot was sent the stop again."]
    order = [request.path for request in agent.requests if request.path in (protocol.PATH_STOP, path)]
    assert order[0] == protocol.PATH_STOP and order[-1] == protocol.PATH_STOP
    assert order.count(path) == 1 and 0 < order.index(path) < len(order) - 1
    if keeps_stop_marks:
        # refused as made before the stop: no process was started at any time
        assert agent.received(path)[0].status == 409
        assert agent.state == "IDLE" and agent.last_result is None and agent.stop_cause is None
    else:
        # the process the command started was stopped
        assert agent.received(path)[0].status == 200
        assert agent.stop_cause == protocol.STOP_OPERATOR and agent.last_result["outcome"] == "interrupted"
        assert agent.state == ("DONE" if command == "prepare" else "IDLE")
    assert show.state()["show"]["stop"]["text"] == f"a stop arrived while the {what} of solo was sent"


def test_every_start_command_and_stop_carries_the_stop_count_of_its_console(scripted):
    """What an agent tells a command that a stop overtook by: the command carries the number of stops its console
    had asked for when the command was called, a stop the number that includes it."""
    conductor, link = scripted(DONE_STATUS)

    def marks(what: str) -> list:
        return [mark for sent, mark in link.marks if sent == what]

    def stop() -> None:
        assert conductor.stop_all() == {"solo": "stopped"}
        wait_until(lambda: conductor.state()["robots"][0]["stop"] is None)

    conductor.check("solo")
    stop()
    conductor.prepare("solo", confirmed=True)
    stop()
    conductor.check("solo")

    console = conductor._console_id
    assert protocol.stop_mark({"console": console, "stops": 0}) == protocol.StopMark(console, 0)
    assert marks(protocol.PATH_CHECK) == [protocol.StopMark(console, 0), protocol.StopMark(console, 2)]
    assert marks(protocol.PATH_PREPARE) == [protocol.StopMark(console, 1)]
    stops = marks("stop") + marks("stop_in_session")
    assert {mark.console for mark in stops} == {console}
    assert sorted({mark.stops for mark in stops}) == [1, 2]
    # what tells this console's stops from another console's
    other, _ = scripted(DONE_STATUS)
    assert other._console_id != console


def test_arm_and_go_carry_the_stop_count_of_their_console_too(scripted):
    """The Arm and the GO of a show are start commands like a Check: an agent holds them against a stop by the
    count of their call."""
    conductor, link = scripted(READY_STATUS)
    assert conductor.stop_all() == {"solo": "stopped"}
    wait_until(lambda: conductor.state()["robots"][0]["stop"] is None)
    conductor.poll("solo")
    conductor.arm()
    link.answer = {**READY_STATUS, "state": "ARMED"}
    conductor.poll("solo")
    conductor.go()
    made = protocol.StopMark(conductor._console_id, 1)
    assert [(what, mark) for what, mark in link.marks if what in (protocol.PATH_ARM, protocol.PATH_GO)] == [
        (protocol.PATH_ARM, made),
        (protocol.PATH_GO, made),
    ]


def test_a_command_that_opens_its_session_first_carries_the_stop_count_of_its_call(scripted):
    """A command of the operator may begin with a request of its own: it opens a session to take the robot over.
    A stop pressed meanwhile is a stop of after the command, although the command itself leaves after it: the
    command carries the count of its call, not that of its sending, so the agent the stop has reached refuses
    it."""
    conductor, link = scripted(DONE_STATUS)
    link.has_session = False
    opening, opened = threading.Event(), threading.Event()

    def open_session() -> dict:
        opening.set()
        assert opened.wait(5.0)
        return {}

    link.open_session = open_session
    refusals = []

    def send() -> None:
        try:
            conductor.check("solo")
        except ConductorError as error:
            refusals.append(str(error))

    thread = threading.Thread(target=send)
    thread.start()
    assert opening.wait(5.0)
    assert conductor.stop_all() == {"solo": "stopped"}
    opened.set()
    thread.join(5.0)
    assert not thread.is_alive()
    sent = [mark for what, mark in link.marks if what == protocol.PATH_CHECK]
    assert sent == [protocol.StopMark(conductor._console_id, 0)]
    assert refusals == ["solo: a stop arrived while the Check of solo was sent. Every robot was sent the stop again."]


# ---------------------------------------------------------------------- the audio log and the show log


def test_audio_entries_go_to_the_show_they_belong_to(stage):
    show = stage({"solo": {"dance_time": 1.0}}, audio={"file": "song.wav", "song_time": 0.0})
    conductor, agent = show.conductor, show.agents["solo"]

    def kinds(log: dict) -> list[str]:
        return [entry.get("label") or entry["kind"] for entry in log["audio"]["log"]]

    conductor.audio_log([{"kind": "device", "label": "before the first show"}])
    show.to_countdown()
    first = show.state()["show"]["id"]
    conductor.audio_scheduled(first, {"when": 1.0})
    show.run(12.0)
    assert show.state()["show"]["outcome"] == "completed"
    first_path = Path(show.state()["show"]["log"])

    # the song plays on after the dance: what names its show belongs to it, the rest to the next show
    conductor.audio_log([{"kind": "timestamp", "context_time": 30.0, "performance_time": 900.0, "show_id": first}])
    conductor.audio_log([{"kind": "device", "label": "between the shows"}])
    show.prepare_all()
    conductor.audio_log([{"kind": "ended", "show_id": first}, {"kind": "device", "label": "after the prepare"}])
    show.run(1.5)
    assert kinds(json.loads(first_path.read_text())) == ["before the first show", "timestamp", "ended"]

    # a GO that fails keeps the waiting entries for the next one
    conductor.arm()
    agent.fail[protocol.PATH_GO] = (409, "not now")
    with pytest.raises(ConductorError, match="GO failed"):
        conductor.go()
    agent.fail.clear()
    show.prepare_all()
    conductor.arm()
    conductor.go()
    second = show.state()["show"]["id"]
    # the console holds the second show now: a late entry of the first one's song is not the second one's
    conductor.audio_log([{"kind": "stopped", "show_id": first}, {"kind": "started", "show_id": second}])
    assert kinds(conductor.show_log()) == ["between the shows", "after the prepare", "started"]
    assert kinds(json.loads(first_path.read_text())) == ["before the first show", "timestamp", "ended"]
    # and the next show does not get them once more
    assert list(conductor._audio_events) == []


def test_audio_sync_measures_with_the_pairs_of_the_shows_own_song():
    entries = [
        {"context_time": 1.0, "performance_time": 1000.0, "show_id": "a"},
        # a test sound and another show's song run on other audio timelines
        {"context_time": 50.0, "performance_time": 1500.0},
        {"context_time": 70.0, "performance_time": 1800.0, "show_id": "b"},
        {"context_time": 2.0005, "performance_time": 2000.0, "show_id": "a"},
    ]
    row = audio_sync({"carried_s": 0.004, "output_latency": 0.021}, entries, None, None, "a")
    assert row["timestamp_pairs"] == 2 and row["clock_drift_s"] == pytest.approx(0.0005)
    assert row["carried_s"] == 0.004 and row["output_latency_s"] == 0.021
    assert audio_sync({}, entries, None, None)["timestamp_pairs"] == 4


def test_the_show_log_on_disk_follows_the_show(stage):
    """A console that is killed during the show must leave more than the log of the GO."""
    show = stage({"solo": {"dance_time": 5.0}}, audio={"file": "song.wav", "song_time": 0.0})
    show.to_countdown()
    path = Path(show.state()["show"]["log"])
    assert json.loads(path.read_text())["audio"]["scheduled"] is None
    show.run(1.0)
    show.conductor.audio_scheduled(show.state()["show"]["id"], {"when": 2.5})
    show.run(1.0)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_COUNTDOWN
    assert json.loads(path.read_text())["audio"]["scheduled"]["when"] == 2.5
    show.run(9.0)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_RUNNING
    show.conductor.stop_all(protocol.STOP_OPERATOR, "pressed")
    show.conductor.poll_all()
    show.clock.advance(1.0)
    show.conductor.tick()
    log = json.loads(path.read_text())
    assert log["stops"][0]["text"] == "pressed" and log["robots"]["solo"]["result"]["outcome"] == "interrupted"


@pytest.mark.parametrize("after_a_check", [False, True])
def test_a_stop_after_the_show_ends_the_music_too(stage, after_a_check):
    """The song may be longer than the dance: STOP ALL must end it whenever it comes."""
    show = stage({"solo": {"dance_time": 1.0}}, audio={"file": "song.wav", "song_time": 0.0})
    show.to_countdown()
    show.conductor.audio_scheduled(show.state()["show"]["id"], {"when": 1.0})
    show.run(12.0)
    state = show.state()
    assert state["show"]["outcome"] == "completed" and state["audio"]["stop"] is False
    if after_a_check:
        show.conductor.check("solo")
        assert show.state()["show"]["state"] == protocol.CONDUCTOR_SETUP
    show.conductor.stop_all(protocol.STOP_OPERATOR, "the song plays on")
    assert show.state()["audio"]["stop"] is True
    assert [stop["text"] for stop in show.conductor.show_log()["stops"]] == ["the song plays on"]


def test_a_measurement_that_fails_in_an_unforeseen_way_closes_the_show_log_once(stage):
    show = stage({"solo": {"dance_time": 1.0}})
    show.to_countdown()
    show.run(10.5)

    def broken(robot):
        raise RuntimeError("the unforeseen")

    show.conductor._measure = broken
    show.clock.advance(1.0)
    show.conductor.poll_all()
    with pytest.raises(RuntimeError, match="the unforeseen"):
        show.conductor.tick()
    # the show is closed all the same: its log is complete, and the next round does not try again
    assert show.show_log()["complete"] is True
    show.conductor.tick()


# ---------------------------------------------------------------------- real time, with the conductor's threads

REAL = ConductorTiming(
    heartbeat_period=0.05,
    status_period=0.05,
    tick_period=0.02,
    request_timeout=0.5,
    poll_timeout=0.3,
    stop_timeout=0.3,
    stop_period=0.05,
    stop_wait=0.4,
    audio_deadline=0.2,
    robot_silence_limit=1.0,
)


def wait_until(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "the awaited state did not come"
        time.sleep(0.01)


@pytest.fixture()
def live(tmp_path):
    """Agents and a started conductor on the real clock; each agent's clock is shifted against the console's."""
    made = []

    def make(agents: dict[str, dict], lead_time: float = 0.6, timing: ConductorTiming = REAL):
        fakes = {
            name: FakeAgent(KEY, name, go_window=(0.1, 20.0), pre_start_silence_limit=0.3, **options).start()
            for name, options in agents.items()
        }
        raw = {
            "schema_version": 1,
            "name": "live",
            "audio": None,
            "robots": [{"name": name, "agent": agent.address} for name, agent in fakes.items()],
        }
        preset = dataclasses.replace(parse_show_preset(raw, tmp_path / "live.json"), lead_time=lead_time)
        conductor = ShowConductor(
            preset, connect_agents(preset, KEY, timing), log_root=tmp_path / "shows_log", timing=timing
        )
        conductor.start()
        made.append((conductor, fakes))
        wait_until(lambda: all(robot["online"] for robot in conductor.state()["robots"]))
        return conductor, fakes

    yield make
    for conductor, fakes in made:
        conductor.close()
        for agent in fakes.values():
            agent.close()


def test_heartbeats_stop_when_the_operator_detaches_and_the_agent_sees_the_silence(live):
    conductor, agents = live({"solo": {}})
    agent = agents["solo"]
    wait_until(lambda: len(agent.received(protocol.PATH_STATUS)) >= 2)
    assert agent.received(protocol.PATH_HEARTBEAT) == []

    conductor.set_operator_attached(True)
    wait_until(lambda: len(agent.received(protocol.PATH_HEARTBEAT)) >= 3)
    conductor.prepare("solo", confirmed=True)
    conductor.arm()
    time.sleep(0.5)
    # the heartbeats kept the agent armed for longer than its silence limit
    assert agent.state == "ARMED" and agent.heartbeat_age() < 0.2

    conductor.set_operator_attached(False)
    time.sleep(0.1)
    beats = len(agent.received(protocol.PATH_HEARTBEAT))
    questions = len(agent.received(protocol.PATH_STATUS))
    wait_until(lambda: agent.heartbeat_age() >= 0.5)
    assert len(agent.received(protocol.PATH_HEARTBEAT)) == beats
    # the console still asks for the status, which is no heartbeat
    assert len(agent.received(protocol.PATH_STATUS)) > questions
    assert agent.state == "READY"
    wait_until(lambda: conductor.show_state() == protocol.CONDUCTOR_READY)


def test_stop_all_does_not_wait_for_a_dead_agent(live):
    timing = dataclasses.replace(REAL, stop_timeout=1.0, stop_wait=0.3)
    conductor, agents = live({"left": {}, "dead": {}, "right": {}}, timing=timing)
    conductor.set_operator_attached(True)
    for name in agents:
        conductor.prepare(name, confirmed=True)
    agents["dead"].hang_time = 3.0
    agents["dead"].go_silent()

    started = time.monotonic()
    results = conductor.stop_all()
    elapsed = time.monotonic() - started
    assert results == {"left": "stopped", "dead": "pending", "right": "stopped"}
    assert elapsed < timing.stop_wait + 0.3
    # the robots that answer were stopped at once, not after the wait for the dead one
    event = conductor.state()["show"]["stop"]
    assert event["robots"]["left"]["latency_s"] < 0.2 and event["robots"]["right"]["latency_s"] < 0.2
    assert agents["left"].state == "DONE" and agents["right"].state == "DONE"
    wait_until(lambda: conductor.state()["show"]["stop"]["robots"]["dead"]["result"] == "unconfirmed")
    assert any("dead: NO ANSWER TO THE STOP YET" in event["text"] for event in conductor.state()["log"])


def test_a_show_in_real_time_starts_two_robots_at_the_same_instant(live):
    conductor, agents = live(
        {"left": {"clock_offset": 150.0, "dance_time": 0.3}, "right": {"clock_offset": -20.0, "dance_time": 0.3}}
    )
    conductor.set_operator_attached(True)
    for name in agents:
        conductor.prepare(name, confirmed=True)
    wait_until(lambda: conductor.show_state() == protocol.CONDUCTOR_READY)
    conductor.arm()
    t0 = conductor.go()
    for agent in agents.values():
        (go,) = agent.received(protocol.PATH_GO)
        assert abs(agent.to_console(go.body["time"]) - t0) <= go.body["info"]["clock_uncertainty_s"] + 1e-4
    wait_until(lambda: conductor.show_state() == protocol.CONDUCTOR_RUNNING)
    assert time.perf_counter() >= t0
    wait_until(lambda: conductor.show_state() == protocol.CONDUCTOR_FINISHED)
    state = conductor.state()
    assert state["show"]["outcome"] == "completed"
    # the log of the countdown is replaced by the complete one once the clocks were measured again
    path = Path(state["show"]["log"])
    wait_until(lambda: json.loads(path.read_text())["complete"])
    log = json.loads(path.read_text())
    assert abs(log["sync"]["robots"]["left"]["clock_drift_s"]) < 0.005


def test_an_agent_whose_stop_hangs_gets_no_heartbeat_and_stops_by_its_own_rule(live):
    """The stop requests to one robot hang while its heartbeats would still be answered: the console must not
    keep that robot dancing with them."""
    conductor, agents = live(
        {
            "left": {"dance_time": 60.0, "link_loss_timeout": 1.0},
            "right": {"dance_time": 60.0, "link_loss_timeout": 1.0},
        }
    )
    left, right = agents["left"], agents["right"]
    conductor.set_operator_attached(True)
    for name in agents:
        conductor.prepare(name, confirmed=True)
    wait_until(lambda: conductor.show_state() == protocol.CONDUCTOR_READY)
    conductor.arm()
    conductor.go()
    wait_until(lambda: left.state == "DANCING" and right.state == "DANCING")
    time.sleep(0.3)
    assert left.heartbeat_age() < 0.5

    left.hold[protocol.PATH_STOP] = 0.35
    results = conductor.stop_all()
    assert results["right"] == "stopped" and results["left"] in ("pending", "unconfirmed")
    assert right.state == "DONE" and left.state == "DANCING"
    beats = len(left.received(protocol.PATH_HEARTBEAT))
    questions = len(left.received(protocol.PATH_STATUS))
    wait_until(lambda: conductor.state()["show"]["stop"]["robots"]["left"]["result"] == "unconfirmed")
    row = next(robot for robot in conductor.state()["robots"] if robot["name"] == "left")
    assert row["stop"]["result"] == "unconfirmed" and STOP_NOT_CONFIRMED in row["problems"]

    # the agent hears silence, although it would answer a heartbeat, and stops its robot by its link-loss rule
    wait_until(lambda: left.state == "DONE", timeout=10.0)
    assert left.stop_cause == protocol.STOP_LINK_LOSS
    # at most the one heartbeat that was on its way when the stop began
    assert len(left.received(protocol.PATH_HEARTBEAT)) <= beats + 1
    assert len(left.received(protocol.PATH_STATUS)) > questions
    # the stop was sent again and again meanwhile, and none of the requests reached the agent
    stops = left.received(protocol.PATH_STOP)
    assert len(stops) >= 4 and {stop.status for stop in stops} == {0}

    # a status without a dance process confirms the stop; then the heartbeats flow again
    wait_until(lambda: conductor.state()["show"]["stop"]["robots"]["left"]["result"] == "stopped")
    entry = conductor.state()["show"]["stop"]["robots"]["left"]
    assert entry["detail"] == "its agent reports no dance process (DONE)" and entry["latency_s"] > 0.5
    wait_until(lambda: len(left.received(protocol.PATH_HEARTBEAT)) > beats + 1)
    sent = len(left.received(protocol.PATH_STOP))
    time.sleep(0.3)
    assert len(left.received(protocol.PATH_STOP)) == sent


def test_a_stop_a_device_answers_in_the_agents_place_is_not_confirmed_and_the_robot_stops_by_link_loss(live):
    """G1: a device on the path answers ``POST /stop`` itself with 200 and lets everything else through. The
    console does not take that for the agent's answer: the stop stays unconfirmed, the robot gets no heartbeat
    and stops by its own link-loss rule; and the answers that come at once do not make the stop loop run faster
    than its period."""
    conductor, agents = live(
        {
            "left": {"dance_time": 60.0, "link_loss_timeout": 1.0},
            "right": {"dance_time": 60.0, "link_loss_timeout": 1.0},
        }
    )
    left, right = agents["left"], agents["right"]
    conductor.set_operator_attached(True)
    for name in agents:
        conductor.prepare(name, confirmed=True)
    wait_until(lambda: conductor.show_state() == protocol.CONDUCTOR_READY)
    conductor.arm()
    conductor.go()
    wait_until(lambda: left.state == "DANCING" and right.state == "DANCING")
    time.sleep(0.3)
    assert left.heartbeat_age() < 0.5

    left.forge[protocol.PATH_STOP] = (200, {"ok": True, "state": "DONE", "child": {"alive": False}})
    began = time.monotonic()
    results = conductor.stop_all()
    assert results["right"] == "stopped" and results["left"] in ("pending", "unconfirmed")
    assert right.state == "DONE" and left.state == "DANCING"
    beats = len(left.received(protocol.PATH_HEARTBEAT))
    wait_until(lambda: conductor.state()["show"]["stop"]["robots"]["left"]["result"] == "unconfirmed")
    state = conductor.state()
    row = next(robot for robot in state["robots"] if robot["name"] == "left")
    assert row["stop"]["result"] == "unconfirmed" and STOP_NOT_CONFIRMED in row["problems"]
    assert NOT_THE_AGENTS_ANSWER in row["stop"]["detail"]
    banners = {banner["kind"]: banner for banner in state["show"]["banners"]}
    assert banners["stop_unconfirmed"]["robots"] == ["left"]
    assert any(f"left: NO ANSWER TO THE STOP YET ({NOT_THE_AGENTS_ANSWER}" in event["text"] for event in state["log"])

    # the agent hears silence and stops its robot by its link-loss rule
    wait_until(lambda: left.state == "DONE", timeout=10.0)
    assert left.stop_cause == protocol.STOP_LINK_LOSS
    assert len(left.received(protocol.PATH_HEARTBEAT)) <= beats + 1
    # every stop was answered by the device within a millisecond; the loop still began one attempt per period
    # (0.05 s here; each attempt is two requests while the session's connection is free)
    stops = left.received(protocol.PATH_STOP)
    assert len(stops) >= 4 and {stop.status for stop in stops} == {200}
    assert len(stops) <= 2 * ((time.monotonic() - began) / REAL.stop_period + 2)

    # the agent's own status, in answer to the console's question, confirms the stop; the heartbeats flow again
    wait_until(lambda: conductor.state()["show"]["stop"]["robots"]["left"]["result"] == "stopped")
    entry = conductor.state()["show"]["stop"]["robots"]["left"]
    assert entry["detail"] == "its agent reports no dance process (DONE)"
    wait_until(lambda: len(left.received(protocol.PATH_HEARTBEAT)) > beats + 1)
    assert conductor.state()["show"]["banners"] == []


def test_answers_a_device_makes_up_do_not_make_the_status_round_run_faster_than_its_period(live):
    """An answer that is not taken comes back as fast as a real one; the robot's thread still waits its period
    before the next question. A device must not be able to turn the console into a source of traffic."""
    conductor, agents = live({"solo": {}})
    solo = agents["solo"]
    conductor.set_operator_attached(True)
    wait_until(lambda: len(solo.received(protocol.PATH_HEARTBEAT)) >= 2)
    solo.forge[protocol.PATH_HEARTBEAT] = (200, {"state": "IDLE"})
    solo.forge[protocol.PATH_STATUS] = (200, {"state": "IDLE"})
    solo.forge[protocol.PATH_SESSION] = (200, {"session": "0" * 32, "controller": True})
    before = len(solo.requests)
    began = time.monotonic()
    time.sleep(1.0)
    asked = len(solo.requests) - before
    elapsed = time.monotonic() - began
    assert 3 <= asked <= elapsed / REAL.heartbeat_period + 2
    row = conductor.state()["robots"][0]
    assert NOT_THE_AGENTS_ANSWER in row["error"]
    solo.forge.clear()
    wait_until(lambda: conductor.state()["robots"][0]["error"] is None)


def test_the_show_log_is_written_by_a_thread_of_its_own_during_the_show(live):
    """The rules that stop the robots must not wait for a disk."""
    timing = dataclasses.replace(REAL, log_rewrite_period=0.1)
    conductor, agents = live({"solo": {"dance_time": 3.0}}, timing=timing)
    writers: list[tuple[str, str]] = []
    write_log = conductor._write_log

    def recorded(show) -> None:
        writers.append((threading.current_thread().name, conductor.show_state()))
        write_log(show)

    conductor._write_log = recorded
    conductor.set_operator_attached(True)
    conductor.prepare("solo", confirmed=True)
    wait_until(lambda: conductor.show_state() == protocol.CONDUCTOR_READY)
    conductor.arm()
    conductor.go()
    path = Path(conductor.state()["show"]["log"])
    # new entries at moments at which the log is due at once: the rules' thread comes by five times as often as
    # the log's own thread, so it would be the one to write them if it wrote at all
    for number in range(8):
        conductor.audio_log([{"kind": "note", "label": f"during the show {number}"}])
        time.sleep(1.5 * timing.log_rewrite_period)
    wait_until(lambda: ("show-log", protocol.CONDUCTOR_COUNTDOWN) in writers or ("show-log", "RUNNING") in writers)
    assert conductor.show_state() in (protocol.CONDUCTOR_COUNTDOWN, protocol.CONDUCTOR_RUNNING)
    wait_until(lambda: conductor.show_state() == protocol.CONDUCTOR_FINISHED, timeout=10.0)
    wait_until(lambda: json.loads(path.read_text())["complete"])
    in_show = (protocol.CONDUCTOR_COUNTDOWN, protocol.CONDUCTOR_RUNNING)
    assert [name for name, state in writers if state in in_show and name == "show-tick"] == []


# ---------------------------------------------------------------------- the agent client and the imports


def test_the_agent_client_puts_the_stop_mark_into_each_of_the_two_stop_requests(stage):
    """Either stop request may be the only one that arrives (the host takes no new connection, or the session's
    connection is busy): each of them carries the mark it was given, and a stop that was given none carries
    none."""
    show = stage({"solo": {}})
    agent = show.agents["solo"]
    client = AgentClient(
        "127.0.0.1", agent.port, KEY, agent="solo", timeout=0.5, poll_timeout=0.5, stop_timeout=0.5, now=show.clock.now
    )
    mark = protocol.StopMark("0123456789abcdef0123456789abcdef", 3)
    try:
        client.open_session()
        client.stop("test", mark)
        on_new_connection = agent.received(protocol.PATH_STOP)[-1]
        assert on_new_connection.session is None and on_new_connection.body["reason"] == "test"
        assert protocol.stop_mark(on_new_connection.body) == mark
        client.stop_in_session("test", mark)
        in_session = agent.received(protocol.PATH_STOP)[-1]
        assert in_session.session is not None and in_session.body["reason"] == "test"
        assert protocol.stop_mark(in_session.body) == mark
        client.stop("test")
        client.stop_in_session("test")
        assert [protocol.stop_mark(request.body) for request in agent.received(protocol.PATH_STOP)[-2:]] == [None, None]
    finally:
        client.close()


def test_the_agent_client_reports_what_an_agent_answers(stage):
    show = stage({"solo": {}})
    agent = show.agents["solo"]
    client = AgentClient(
        "127.0.0.1", agent.port, KEY, agent="solo", timeout=0.5, poll_timeout=0.5, stop_timeout=0.5, now=show.clock.now
    )
    try:
        assert not client.has_session
        with pytest.raises(AgentError, match="no session") as unsent:
            client.status()
        assert unsent.value.sent is False
        assert client.open_session()["state"] == "IDLE" and client.has_session
        # a console that holds no challenge yet is given one with the refusal of its first session request
        assert [request.status for request in agent.received(protocol.PATH_SESSION)[-2:]] == [409, 200]
        assert client.status()["name"] == "solo"
        with pytest.raises(AgentError) as refusal:
            client.command(protocol.PATH_ARM, {"show_id": "x"})
        assert refusal.value.status == 409 and "Arm needs READY" in str(refusal.value)
        answer = client.exchange_time()
        assert client.check_time(answer) == (agent.now(), agent.now())
        # the stop on the session's connection is a new stop for the agent each time
        assert client.stop_in_session("test")["state"] == "IDLE"
        assert agent.received(protocol.PATH_STOP)[-1].session is not None
        # a stop needs no session and is not a session request
        stranger = AgentClient("127.0.0.1", agent.port, KEY, agent="solo", stop_timeout=0.5)
        assert stranger.stop("test")["state"] == "IDLE"
        assert agent.received(protocol.PATH_STOP)[-1].session is None
        stranger.close()

        agent.restart()
        with pytest.raises(AgentError) as unknown:
            client.status()
        assert unknown.value.code == protocol.ERROR_UNKNOWN_SESSION and not client.has_session
    finally:
        client.close()
    agent.close()
    with pytest.raises(AgentError) as unreachable:
        AgentClient("127.0.0.1", agent.port, KEY, agent="solo", timeout=0.5).open_session()
    assert unreachable.value.status is None


def solo_client(show, **limits) -> AgentClient:
    """A console's client of the stage's robot ``solo`` on the stage's clock, with a session."""
    limits = {"timeout": 0.5, "poll_timeout": 0.5, "stop_timeout": 0.5, **limits}
    client = AgentClient("127.0.0.1", show.agents["solo"].port, KEY, agent="solo", now=show.clock.now, **limits)
    client.open_session()
    return client


PLANTED = "0123456789abcdef0123456789abcdef"
"""A challenge a device on the network made up."""


def test_a_heartbeat_the_agent_refuses_as_stale_returns_its_status_and_brings_the_next_challenge(stage):
    """The agent's refusal of a heartbeat whose challenge ran out is signed like any answer and carries what the
    answer to a heartbeat carries: for the caller it is the agent's status, and the next heartbeat counts."""
    show = stage({"solo": {}}, attach=False)
    agent = show.agents["solo"]
    client = solo_client(show)
    try:
        questions = len(agent.received(protocol.PATH_STATUS))
        show.clock.advance(protocol.CHALLENGE_LIFETIME + 1.0)
        status = client.heartbeat({"show_id": None})
        assert status["name"] == "solo" and status["state"] == "IDLE" and status["controller"] is True
        assert [request.status for request in agent.received(protocol.PATH_HEARTBEAT)] == [409]
        refusal = json.loads(agent.sent[-1].body)
        assert refusal["error"] == "stale" and refusal["status"] == status and len(refusal["challenge"]) == 32
        # the challenge of the refusal is in use: the next heartbeat counts, and nothing was asked in between
        assert client.heartbeat({"show_id": None})["name"] == "solo"
        assert [request.status for request in agent.received(protocol.PATH_HEARTBEAT)] == [409, 200]
        assert agent.received(protocol.PATH_HEARTBEAT)[-1].body[protocol.FIELD_CHALLENGE] == refusal["challenge"]
        assert len(agent.received(protocol.PATH_STATUS)) == questions
    finally:
        client.close()


def test_a_show_goes_on_when_the_only_heartbeat_answer_in_seconds_is_the_refusal_of_a_stale_one(stage):
    """A link that delivers every heartbeat and loses answers: those to five heartbeats, then one arrives, then
    one more is lost. The console waited its time limit for each lost one, so the answer that arrives is the
    agent's refusal of a challenge that ran out meanwhile. It shows the agent alive; the show is not stopped."""
    show = stage({"solo": {"dance_time": 20.0}})
    conductor, agent, timing = show.conductor, show.agents["solo"], show.timing
    show.to_countdown()
    show.run(11.0)
    assert agent.state == "DANCING"
    fates = [True] * 5 + [False, True]
    agent.heartbeat_answers_lost = list(fates)
    before = len(agent.received(protocol.PATH_HEARTBEAT))
    for lost in fates:
        conductor.poll("solo")
        # a console waits its time limit for an answer that does not come
        show.clock.advance(timing.poll_timeout if lost else timing.heartbeat_period)
        conductor.tick()
    arrived = [request.status for request in agent.received(protocol.PATH_HEARTBEAT)[before:]]
    assert arrived[5] == 409 and arrived[6] == 200 and agent.heartbeat_answers_lost == []
    assert agent.state == "DANCING" and show.state()["show"]["state"] == protocol.CONDUCTOR_RUNNING
    assert show.row("solo")["stop"] is None
    show.run(20.0)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_FINISHED
    assert agent.last_result["outcome"] == "completed" and agent.stop_cause is None


def test_a_stale_nobody_signed_sends_nothing_again_and_its_words_reach_nobody(stage):
    """A device answers "stale, send it again" with a challenge and a status of its own. Only the agent's signed
    word sends a request a second time, gives a challenge or counts as a status; the device's answer is a
    failed request with the console's words."""
    show = stage({"solo": {}}, attach=False)
    agent = show.agents["solo"]
    client = solo_client(show)
    made_up = {"error": "stale", "message": "send it again", "challenge": PLANTED, "status": {"state": "READY"}}
    try:
        for path, send in (
            (protocol.PATH_CHECK, lambda: client.command(protocol.PATH_CHECK, {})),
            (protocol.PATH_HEARTBEAT, lambda: client.heartbeat({})),
            (protocol.PATH_SESSION, client.open_session),
        ):
            agent.forge[path] = (409, made_up)
            before = len(agent.received(path))
            with pytest.raises(AgentError) as refused:
                send()
            error = refused.value
            assert (error.status, error.code, error.verified, error.reply) == (409, None, False, None)
            assert str(error) == unsigned_refusal_text(409) and "send it again" not in str(error)
            assert len(agent.received(path)) == before + 1
            del agent.forge[path]
        # the session and the agent's own challenge are as they were: the next command is taken at once
        before = len(agent.received(protocol.PATH_CHECK))
        assert client.command(protocol.PATH_CHECK, {})["state"] in ("CHECKING", "IDLE")
        assert [request.status for request in agent.received(protocol.PATH_CHECK)[before:]] == [200]
    finally:
        client.close()


def test_the_agents_own_refusal_is_marked_as_verified_and_keeps_its_code_and_body(stage):
    show = stage({"solo": {}}, attach=False)
    client = solo_client(show)
    try:
        with pytest.raises(AgentError) as refused:
            client.command(protocol.PATH_ARM, {"show_id": "x"})
        error = refused.value
        assert error.verified and error.sent and error.status == 409 and error.code == "refused"
        assert error.reply["message"] == str(error) and "Arm needs READY" in str(error)
        unsent = error.not_sent()
        assert (unsent.sent, unsent.verified, unsent.code, unsent.reply) == (False, True, "refused", error.reply)
        assert str(unsent) == str(error) and unsent.status == 409
    finally:
        client.close()


def test_a_refused_clock_exchange_takes_neither_the_session_nor_a_challenge_from_the_console(stage):
    """No answer to a clock exchange is signed as an answer, so nothing but the two readings is read out of
    one: a device that answers it with "unknown session" and a challenge gets neither taken."""
    show = stage({"solo": {}}, attach=False)
    agent = show.agents["solo"]
    client = solo_client(show)
    try:
        agent.forge[protocol.PATH_TIME] = (409, {"error": "unknown_session", "message": "ask me", "challenge": PLANTED})
        with pytest.raises(AgentError) as refused:
            client.exchange_time()
        error = refused.value
        assert (error.status, error.code, error.verified) == (409, None, False)
        assert str(error) == unsigned_refusal_text(409)
        sessions = len(agent.received(protocol.PATH_SESSION))
        assert client.has_session and client.command(protocol.PATH_CHECK, {})["name"] == "solo"
        # taken at once: the command carried the agent's challenge and not the planted one
        assert [request.status for request in agent.received(protocol.PATH_CHECK)] == [200]
        assert len(agent.received(protocol.PATH_SESSION)) == sessions
        agent.forge.clear()
        assert client.check_time(client.exchange_time()) == (agent.now(), agent.now())
    finally:
        client.close()


@pytest.mark.parametrize("version", [0, 2])
def test_an_agent_of_another_protocol_version_is_named_as_such_and_none_of_its_answers_is_used(stage, version):
    """Version 0 is an agent from before the header existed. Its answers carry the right MAC, so they are its
    own; the console still uses none of them, and says why in words that do not depend on the agent."""
    show = stage({"solo": {}}, attach=False)
    agent = show.agents["solo"]
    client = solo_client(show)
    words = f"agent speaks protocol {version}, this console 1: update both"
    assert protocol.version_mismatch_text(version) == words
    try:
        agent.protocol_version = version
        for send in (
            client.status,
            lambda: client.heartbeat({}),
            lambda: client.command(protocol.PATH_CHECK, {}),
            lambda: client.command(protocol.PATH_ARM, {"show_id": "x"}),  # a refusal of such an agent
        ):
            with pytest.raises(AgentError) as other:
                send()
            error = other.value
            assert (str(error), error.code, error.verified, error.sent) == (words, "protocol", True, True)
        # no second try, and the session stays: the agent was not started again
        assert len(agent.received(protocol.PATH_CHECK)) == 1 and client.has_session
        # a stop is never held back by a version: whatever the agent answers to one is its answer
        assert client.stop_in_session("test")["name"] == "solo" and client.stop("test")["name"] == "solo"
        assert [request.status for request in agent.received(protocol.PATH_STOP)] == [200, 200]

        stranger = AgentClient("127.0.0.1", agent.port, KEY, agent="solo", timeout=0.5, now=show.clock.now)
        with pytest.raises(AgentError, match=words):
            stranger.open_session()
        assert not stranger.has_session
        stranger.close()

        # the robot's row says the same, and such a robot is not one a show can be armed with
        show.conductor.set_operator_attached(True)
        show.run(show.timing.status_limit(True) + 0.5)
        assert show.row("solo")["error"] == words
        # the agent does answer: the row and the log say what is wrong and not "no answer"
        assert show.row("solo")["problems"] == [words] and not show.row("solo")["online"]
        assert [event["text"] for event in show.state()["log"] if "protocol" in event["text"]] == [f"solo: {words}"]
        assert not any("no answer" in event["text"] for event in show.state()["log"])
        agent.protocol_version = None
        show.run(0.5)
        assert show.row("solo")["error"] is None and client.status()["name"] == "solo"
    finally:
        client.close()


def test_a_request_that_spent_its_time_limit_behind_another_one_of_the_client_never_left(stage):
    """The time limit of a request counts from the call. A heartbeat that waits for the session's connection
    while a command is under way fails at its own limit, and says that it was not sent."""
    show = stage({"solo": {}}, attach=False)
    agent = show.agents["solo"]
    client = solo_client(show, timeout=3.0, poll_timeout=0.2)
    agent.hold[protocol.PATH_CHECK] = 1.5
    command = threading.Thread(target=lambda: pytest.raises(AgentError, client.command, protocol.PATH_CHECK, {}))
    try:
        command.start()
        wait_until(lambda: agent.received(protocol.PATH_CHECK))
        began = time.monotonic()
        with pytest.raises(AgentError) as busy:
            client.heartbeat({})
        waited = time.monotonic() - began
        assert busy.value.sent is False and busy.value.status is None and 0.15 < waited < 1.0
        assert agent.received(protocol.PATH_HEARTBEAT) == []
    finally:
        # closing does not wait for the command either: it ends the command
        client.close()
        command.join(timeout=1.0)
    assert not command.is_alive()


class ScriptedLink:
    """An agent link without a network: it answers what the test put into it."""

    has_session = True

    def __init__(self, status):
        self.answer = status
        self.sent: list[tuple] = []
        self.stop_error: BaseException | None = None
        """What a stop raises, on either connection; None: the agent answers it, with its status."""
        self.stop_gate: threading.Event | None = None
        """A stop on either connection waits for this before it is answered or fails, however long that takes:
        a link that does not keep the time limit of a request."""
        self.command_error: Exception | None = None
        self.command_time = 0.0
        """Real time a command is on its way [s]."""
        self.stop_times: list[float] = []
        """Real time of every stop request on a new connection [s]."""
        self.stop_time = 0.0
        """Real time a stop is on its way, on either connection, before it is answered or fails [s]."""
        self.exchanges = 0
        self.bad_exchanges: range | tuple = ()
        """Numbers of the clock exchanges whose answer fails the check."""
        self.marks: list[tuple] = []
        """``(what, StopMark | None)`` of every command (its path) and stop (``"stop"``,
        ``"stop_in_session"``), in the order sent. ``sent`` holds the messages without their marks."""

    def open_session(self) -> dict:
        return {}

    def status(self) -> dict:
        self.sent.append(("status",))
        return self.answer

    def heartbeat(self, message) -> dict:
        self.sent.append(("heartbeat", dict(message)))
        return self.answer

    def command(self, path, message) -> dict:
        message = dict(message)
        self.marks.append((path, protocol.stop_mark(message)))
        for key in (protocol.FIELD_CONSOLE, protocol.FIELD_STOPS):
            message.pop(key, None)
        self.sent.append((path, message))
        time.sleep(self.command_time)
        self.sent.append(("answered", path))
        if self.command_error is not None:
            raise self.command_error
        return {}

    def exchange_time(self) -> int:
        self.exchanges += 1
        return self.exchanges

    def check_time(self, answer: int) -> tuple[float, float]:
        if answer in self.bad_exchanges:
            raise ValueError("the answer is not signed by the agent")
        return 5.0, 5.0

    def stop(self, reason, mark=None) -> dict:
        self.stop_times.append(time.monotonic())
        self.marks.append(("stop", mark))
        self.sent.append(("stop", reason))
        return self._stop_answer()

    def stop_in_session(self, reason, mark=None) -> dict:
        self.marks.append(("stop_in_session", mark))
        self.sent.append(("stop_in_session", reason))
        return self._stop_answer()

    def _stop_answer(self) -> dict:
        time.sleep(self.stop_time)
        if self.stop_gate is not None:
            self.stop_gate.wait(30.0)
        if self.stop_error is not None:
            raise self.stop_error
        return self.answer

    def close(self) -> None:
        pass

    def count(self, kind: str) -> int:
        return sum(1 for entry in list(self.sent) if entry[0] == kind)


def test_answers_of_an_agent_are_not_trusted_to_be_well_formed(tmp_path):
    """The agent's MAC says who answered, not that the answer is one the console can read: whatever arrives,
    the conductor keeps running and stops on request."""
    raw = {"schema_version": 1, "name": "odd", "robots": [{"name": "solo", "agent": "127.0.0.1:1"}]}
    preset = parse_show_preset(raw, tmp_path / "odd.json")
    link = ScriptedLink(["not", "a", "status"])
    conductor = ShowConductor(preset, {"solo": link}, now=lambda: 100.0, log_root=tmp_path / "log")
    try:
        conductor.start(by_hand=True)
        conductor.set_operator_attached(True)
        conductor.poll("solo")
        row = conductor.state()["robots"][0]
        assert not row["online"] and "status is not usable" in row["error"]

        link.answer = {"state": "FLYING"}
        conductor.poll("solo")
        assert "status is not usable" in conductor.state()["robots"][0]["error"]

        link.answer = {
            "name": 7,
            "state": "READY",
            "controller": "yes",
            "config": "none",
            "question": "what",
            "child": [1],
            "last_result": "fine",
            "enable_motion": None,
        }
        conductor.poll("solo")
        conductor.tick()
        state = json.loads(json.dumps(conductor.state(), allow_nan=False))
        assert state["robots"][0]["state"] == "READY"
        assert "calls itself 7, not 'solo'" in state["robots"][0]["problems"][0]
        assert state["show"]["state"] == protocol.CONDUCTOR_SETUP
        assert conductor.stop_all() == {"solo": "stopped"}
        # either request of the attempt may be the one that was answered first
        wait_until(lambda: ("stop", protocol.STOP_OPERATOR) in link.sent)
    finally:
        conductor.close()


READY_STATUS = {"name": "solo", "state": "READY", "controller": True, "config": {}}
DANCING_STATUS = {**READY_STATUS, "state": "DANCING", "child": {"alive": True, "pid": 4001}}
DONE_STATUS = {**READY_STATUS, "state": "DONE", "child": {"alive": False, "pid": None}}


@pytest.fixture()
def scripted(tmp_path):
    """A conductor over one :class:`ScriptedLink`, on a clock that stands still; the threads of its stops run in
    real time. ``start=False``: the conductor is made and nothing else."""
    made = []

    def make(
        status: dict = READY_STATUS, now=lambda: 100.0, start: bool = True, **timing
    ) -> tuple[ShowConductor, ScriptedLink]:
        if not made:
            # a closed conductor's stop threads end by themselves, a moment after the test that made it: a test
            # that compares the threads before and after must not find them in its first list
            deadline = time.monotonic() + 5.0
            while stop_threads() and time.monotonic() < deadline:
                time.sleep(0.01)
        raw = {"schema_version": 1, "name": "odd", "robots": [{"name": "solo", "agent": "127.0.0.1:1"}]}
        preset = parse_show_preset(raw, tmp_path / "odd.json")
        link = ScriptedLink(dict(status))
        times = {"stop_period": 0.05, "stop_timeout": 0.2, "stop_wait": 0.5, **timing}
        conductor = ShowConductor(
            preset, {"solo": link}, now=now, log_root=tmp_path / "log", timing=ConductorTiming(**times)
        )
        made.append(conductor)
        if start:
            conductor.start(by_hand=True)
            conductor.set_operator_attached(True)
            conductor.poll("solo")
        return conductor, link

    yield make
    for conductor in made:
        conductor.close()


class SetClock:
    """The console's clock of a scripted conductor, set by the test."""

    def __init__(self, time: float = 100.0):
        self.time = time

    def now(self) -> float:
        return self.time


def stop_entry(conductor: ShowConductor) -> dict:
    return conductor.state()["show"]["stop"]["robots"]["solo"]


def stop_threads(name: str = "solo") -> list[str]:
    """Names of the threads that send the stops of the robot ``name``, of every conductor that runs."""
    return sorted(thread.name for thread in threading.enumerate() if thread.name.startswith(f"show-stop-{name}"))


def stops_sent(link: ScriptedLink) -> int:
    """Stop requests on a new connection so far, once both requests of the first attempt have left: the answer
    to one of them may be there before the other one's thread has run."""
    wait_until(lambda: link.count("stop") >= 1 and link.count("stop_in_session") >= 1)
    return link.count("stop")


def sent_when_quiet(link: ScriptedLink) -> int:
    """The length of a scripted link's record when nothing was added to it for a moment; -1 while it grows."""
    count = len(link.sent)
    time.sleep(0.1)
    return count if count == len(link.sent) else -1


def test_a_stop_that_fails_at_once_is_sent_again_until_the_link_is_back(scripted):
    """A cable that is out for a moment refuses every connection within a millisecond. Attempts that were only
    counted would all be gone before it is back, and the robot would dance on with its heartbeats."""
    conductor, link = scripted(DANCING_STATUS)
    link.stop_error = AgentError("POST /stop: ConnectionRefusedError: [Errno 111] Connection refused")
    started = time.monotonic()
    assert conductor.stop_all() == {"solo": "unconfirmed"}
    time.sleep(1.0)
    outage = time.monotonic() - started
    entry = stop_entry(conductor)
    assert entry["result"] == "unconfirmed" and "Connection refused" in entry["detail"]
    assert entry["latency_s"] is None
    attempts = link.count("stop")
    # one every 0.05 s for the whole second: neither three and no more, nor a thousand within the first instant
    assert 8 <= attempts <= outage / 0.05 + 2
    assert attempts - 1 <= entry["attempts"] <= attempts + 1
    # the line does not say that the stop did not reach the agent: nobody knows that of a request without answer
    [line] = [event["text"] for event in conductor.state()["log"] if event["text"].startswith("solo: NO ANSWER")]
    assert line.startswith("solo: NO ANSWER TO THE STOP YET (POST /stop: ConnectionRefusedError")
    assert line.endswith("; it is sent again until it is confirmed, and this robot gets no heartbeat until then")
    assert not any("DID NOT REACH" in event["text"] for event in conductor.state()["log"])

    link.stop_error = None
    wait_until(lambda: stop_entry(conductor)["result"] == "stopped")
    assert any("solo: the stop is confirmed" in event["text"] for event in conductor.state()["log"])
    gaps = [later - earlier for earlier, later in pairwise(link.stop_times)]
    assert min(gaps) > 0.02
    # confirmed: nothing is sent any more
    sent = link.count("stop")
    time.sleep(0.2)
    assert link.count("stop") == sent


@pytest.mark.parametrize(
    "error",
    [
        AgentError("POST /stop: TimeoutError: timed out"),
        AgentError("the agent is busy", status=503, code="refused", verified=True),
        AgentError(unsigned_refusal_text(503), status=503),
        RuntimeError("a link that breaks in its own way"),
    ],
    ids=["no answer", "refused", "refusal nobody signed", "broken link"],
)
def test_a_stop_is_never_given_up_whatever_the_agent_answers(scripted, error):
    """The ways an attempt can end without a stopped robot; none of them ends the attempts. Only what the agent
    signed is called its refusal: a refusal nobody signed is no answer of the agent."""
    conductor, link = scripted(DANCING_STATUS)
    link.stop_error = error
    assert conductor.stop_all() == {"solo": "unconfirmed"}
    # far more than the three attempts of old, and as long as the agent does not answer
    wait_until(lambda: link.count("stop") >= 8)
    entry = stop_entry(conductor)
    assert entry["result"] == "unconfirmed" and str(error) in entry["detail"]
    # the log says what is known: no answer so far, or the agent's refusal; never that the stop did not arrive
    said = "THE STOP WAS REFUSED" if getattr(error, "verified", False) else "NO ANSWER TO THE STOP YET"
    lines = [event["text"] for event in conductor.state()["log"] if "STOP" in event["text"]]
    assert lines == ["STOP ALL (operator_stop)", lines[1]]
    assert lines[1].startswith(f"solo: {said} (") and str(error) in lines[1]
    # every attempt went out on the session's connection too
    assert link.count("stop_in_session") >= 6
    # the first answer ends them
    link.stop_error = None
    wait_until(lambda: stop_entry(conductor)["result"] == "stopped")
    assert conductor.stop_all() == {"solo": "stopped"}


def test_a_stop_answered_on_the_sessions_connection_only_is_a_stop(scripted):
    """The agent's host takes no new connection, but the session's is still open."""
    conductor, link = scripted(DANCING_STATUS)
    refused = AgentError("POST /stop: ConnectionRefusedError")

    def no_new_connection(reason, mark=None):
        link.sent.append(("stop", reason))
        raise refused

    link.stop = no_new_connection
    assert conductor.stop_all() == {"solo": "stopped"}
    assert stops_sent(link) == 1 and link.count("stop_in_session") == 1
    assert not any("NO ANSWER" in event["text"] for event in conductor.state()["log"])


def test_one_stop_loop_per_robot_however_often_stop_is_asked_for(scripted):
    # a period so long that no second attempt is due while the test runs
    conductor, link = scripted(DANCING_STATUS, stop_period=30.0)
    link.stop_error = AgentError("timed out")
    threads = stop_threads()
    assert conductor.stop_all() == {"solo": "unconfirmed"}
    assert link.count("stop") == 1
    for presses in range(2, 6):
        assert conductor.stop_all(protocol.STOP_OPERATOR, f"press {presses}") == {"solo": "unconfirmed"}
    time.sleep(0.2)
    # the first attempt and none besides: a stop that is being repeated keeps its pace whoever asks again
    assert link.count("stop") == 1 and link.count("stop_in_session") == 1 and stop_threads() == threads
    state = conductor.state()
    assert state["show"]["stop"]["text"] == "press 5" and stop_entry(conductor)["attempts"] == 1
    # the threads end with the conductor, after one last attempt that does not wait for its turn in the pace
    conductor.close()
    wait_until(lambda: stop_threads() == [] and link.count("stop") == 2)


def test_an_unconfirmed_stop_ends_the_heartbeats_and_keeps_the_show_from_being_armed(scripted):
    conductor, link = scripted(READY_STATUS)
    assert conductor.show_state() == protocol.CONDUCTOR_READY and link.count("heartbeat") == 1
    link.stop_error = AgentError("timed out")
    assert conductor.stop_all() == {"solo": "unconfirmed"}

    # the agent answers every status and still reports READY: without the mark the show would be READY again
    for _ in range(3):
        conductor.poll("solo")
    assert link.count("heartbeat") == 1 and link.count("status") == 3
    state = conductor.state()
    row = state["robots"][0]
    assert row["online"] and row["state"] == "READY" and row["ready"] is False
    assert row["problems"] == [STOP_NOT_CONFIRMED]
    assert row["stop"]["result"] == "unconfirmed" and row["stop"]["detail"] == "timed out"
    assert row["stop"]["attempts"] >= 1 and row["stop"]["since"] == 100.0
    assert state["show"]["state"] == protocol.CONDUCTOR_SETUP
    banners = {banner["kind"]: banner for banner in state["show"]["banners"]}
    assert banners["stop_unconfirmed"]["robots"] == ["solo"] and "emergency stop" in banners["stop_unconfirmed"]["text"]
    # the agent has not answered: the heartbeat that ends is what may still stop the robot
    assert banners["stop_unconfirmed"]["text"].endswith(
        "so an agent that has not answered the stop and was not started with --on-link-loss continue stops its"
        " robot by itself."
    )
    with pytest.raises(ConductorError, match="solo: its stop is not confirmed"):
        conductor.arm()
    assert link.count(protocol.PATH_ARM) == 0

    # the agent answers the stop at last: the heartbeats flow again
    link.stop_error = None
    wait_until(lambda: conductor.state()["robots"][0]["stop"] is None)
    conductor.poll("solo")
    assert link.count("heartbeat") == 2
    assert conductor.state()["show"]["banners"] == [] and conductor.show_state() == protocol.CONDUCTOR_READY


def test_a_status_without_a_dance_process_confirms_the_stop(scripted):
    conductor, link = scripted(DANCING_STATUS)
    link.stop_error = AgentError("timed out")
    conductor.stop_all()
    conductor.poll("solo")
    assert stop_entry(conductor)["result"] == "unconfirmed"
    # the agent stopped its robot by its own rule (it heard no heartbeat), or its process ended
    link.answer = {**READY_STATUS, "state": "DONE"}
    conductor.poll("solo")
    entry = stop_entry(conductor)
    assert entry["result"] == "stopped" and entry["detail"] == "its agent reports no dance process (DONE)"
    assert entry["latency_s"] == 0.0 and conductor.state()["robots"][0]["stop"] is None
    assert any("the stop is confirmed" in event["text"] for event in conductor.state()["log"])
    beats = link.count("heartbeat")
    conductor.poll("solo")
    assert link.count("heartbeat") == beats + 1


COMMANDS = {
    "Check": (protocol.PATH_CHECK, lambda conductor: conductor.check("solo")),
    "Prepare": (protocol.PATH_PREPARE, lambda conductor: conductor.prepare("solo", confirmed=True)),
}


@pytest.mark.parametrize("what", ["Check", "Prepare"])
def test_a_check_or_prepare_never_keeps_the_stop_of_an_unconfirmed_robot_waiting(scripted, what):
    """A robot whose stop is not confirmed may still dance. An operator's Check or Prepare on it is refused here,
    at once and with the reason, and the stop attempts keep their pace: none waits for a command."""
    path, command = COMMANDS[what]
    conductor, link = scripted(DANCING_STATUS)
    # every request of the stop runs into its time limit, so some are under way at every moment: the refusal
    # does not wait for them either
    link.stop_error, link.stop_time = AgentError("timed out"), 0.15
    assert conductor.stop_all() == {"solo": "unconfirmed"}
    # what a command would take on its way, if one were sent
    link.command_time = 0.4
    began = time.monotonic()
    presses = 0
    while time.monotonic() - began < 0.8:
        pressed = time.monotonic()
        with pytest.raises(ConductorError) as refusal:
            command(conductor)
        assert str(refusal.value) == f"solo: {STOP_NOT_CONFIRMED}. The {what} was not sent."
        assert time.monotonic() - pressed < 0.2
        presses += 1
        time.sleep(0.01)
    ended = time.monotonic()
    assert presses >= 3 and link.count(path) == 0
    # one attempt every 0.05 s all the while (a command on its way used to hold them for its 0.4 s)
    during = [instant for instant in link.stop_times if began <= instant <= ended]
    assert len(during) >= 6 and max(later - earlier for earlier, later in pairwise(during)) < 0.3
    row = conductor.state()["robots"][0]
    assert row["stop"]["result"] == "unconfirmed"
    # nothing of the next show began with the refused command either
    assert conductor.show_state() == protocol.CONDUCTOR_SETUP

    # once the stop is confirmed the robot takes commands again
    link.stop_error, link.stop_time = None, 0.0
    wait_until(lambda: conductor.state()["robots"][0]["stop"] is None)
    link.command_time = 0.0
    command(conductor)
    assert link.count(path) == 1


def slow_stop_in_session(link, seconds: float):
    """Make the stop on the session's connection of a scripted link take ``seconds`` before it is answered."""

    def stop_in_session(reason, mark=None) -> dict:
        link.sent.append(("stop_in_session", reason))
        time.sleep(seconds)
        link.sent.append(("stop_in_session ended",))
        return {}

    link.stop_in_session = stop_in_session


def test_a_command_waits_for_the_requests_of_a_confirmed_stop_that_are_still_under_way(scripted):
    """The agent answered the stop on the new connection; the same stop on the session's connection is still on
    its way. A Check sent now could be overtaken by it, and the stop would end the process of the Check."""
    conductor, link = scripted(READY_STATUS)
    slow_stop_in_session(link, 0.3)
    assert conductor.stop_all() == {"solo": "stopped"}
    assert conductor.state()["robots"][0]["stop"] is None
    conductor.check("solo")
    sent = [entry[0] for entry in link.sent]
    assert sent.index("stop_in_session ended") < sent.index(protocol.PATH_CHECK)
    assert sent.count(protocol.PATH_CHECK) == 1


def test_a_command_waits_for_a_stop_on_a_new_connection_that_is_still_under_way(scripted):
    """The other way round: the session's connection brought the answer, and the request on the new connection
    is slow to arrive."""
    conductor, link = scripted(READY_STATUS)

    def slow_stop(reason, mark=None) -> dict:
        link.sent.append(("stop", reason))
        time.sleep(0.3)
        link.sent.append(("stop ended",))
        return {}

    link.stop = slow_stop
    assert conductor.stop_all() == {"solo": "stopped"}
    conductor.check("solo")
    sent = [entry[0] for entry in link.sent]
    assert sent.index("stop ended") < sent.index(protocol.PATH_CHECK) and sent.count(protocol.PATH_CHECK) == 1


def test_a_command_waits_for_the_requests_of_every_stop_that_are_still_under_way(scripted):
    """Two stops, both confirmed at once on a new connection; the first one's request on the session's connection
    is still on its way. That it belongs to the stop before the last one makes it no less able to overtake a
    Check."""
    conductor, link = scripted(READY_STATUS)
    slow_stop_in_session(link, 0.3)
    assert conductor.stop_all() == {"solo": "stopped"}
    assert conductor.stop_all() == {"solo": "stopped"}
    conductor.check("solo")
    sent = [entry[0] for entry in link.sent]
    assert sent.count("stop_in_session") == 1 and sent.count(protocol.PATH_CHECK) == 1
    assert sent.index("stop_in_session ended") < sent.index(protocol.PATH_CHECK)


def test_a_stop_that_arrives_while_a_command_waits_for_the_last_one_keeps_the_command_from_being_sent(scripted):
    conductor, link = scripted(READY_STATUS)
    slow_stop_in_session(link, 0.4)
    assert conductor.stop_all() == {"solo": "stopped"}
    refusals = []

    def press_check() -> None:
        try:
            conductor.check("solo")
        except ConductorError as error:
            refusals.append(str(error))

    thread = threading.Thread(target=press_check)
    thread.start()
    wait_until(conductor._command_lock.locked)
    time.sleep(0.05)
    conductor.stop_all()
    thread.join(5.0)
    assert not thread.is_alive()
    assert refusals == ["solo: a stop arrived; the Check was not sent."]
    assert link.count(protocol.PATH_CHECK) == 0


class Turns:
    """The conductor's command lock, counting the commands that came for their turn: a test learns that a
    command waits behind another one without guessing a time."""

    def __init__(self, conductor: ShowConductor):
        self._lock = conductor._command_lock
        self.asked = 0
        conductor._command_lock = self

    def __enter__(self) -> None:
        self.asked += 1
        self._lock.acquire()

    def __exit__(self, *exc_info) -> None:
        self._lock.release()

    def acquire(self, blocking: bool = True) -> bool:
        return self._lock.acquire(blocking)

    def release(self) -> None:
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()


def pressed(command, *arguments, **keywords) -> tuple[threading.Thread, list]:
    """Call a command of the conductor on a thread of its own, as a page's request does; returns the thread and
    the list its refusal goes to."""
    refusals: list[str] = []

    def press() -> None:
        try:
            command(*arguments, **keywords)
        except ConductorError as error:
            refusals.append(str(error))

    thread = threading.Thread(target=press)
    thread.start()
    return thread, refusals


def ended(thread: threading.Thread) -> None:
    thread.join(10.0)
    assert not thread.is_alive()


@pytest.mark.parametrize("command", ["prepare", "check"])
def test_a_command_that_waited_for_its_turn_is_not_sent_after_a_stop(stage, command):
    """The Prepare of the left robot is on a slow path; the operator presses the right robot's Prepare, which
    waits for its turn, and then STOP ALL. The stop finds the right robot idle and is answered; the Prepare
    that was pressed before it must not follow it and move the robot."""
    show = stage({"left": {"prepare_time": 30.0}, "right": {"prepare_time": 30.0, "check_time": 30.0}})
    conductor, left, right = show.conductor, show.agents["left"], show.agents["right"]
    turns = Turns(conductor)
    left.delay[protocol.PATH_PREPARE] = 0.5
    first, first_refusals = pressed(conductor.prepare, "left", confirmed=True)
    wait_until(lambda: turns.asked == 1 and turns.locked())
    if command == "prepare":
        second, refusals = pressed(conductor.prepare, "right", confirmed=True)
    else:
        second, refusals = pressed(conductor.check, "right")
    wait_until(lambda: turns.asked == 2)
    assert conductor.stop_all() == {"left": "stopped", "right": "stopped"}
    ended(first)
    ended(second)

    what, path = ("Prepare", protocol.PATH_PREPARE) if command == "prepare" else ("Check", protocol.PATH_CHECK)
    assert refusals == [f"right: a stop arrived; the {what} was not sent."]
    assert right.received(path) == [] and right.state == "IDLE"
    assert show.row("right")["stop"] is None
    # the one that was on its way when the stop came is followed by the stop once more, and its agent, which
    # the stop reached first, did not carry it out
    assert first_refusals == [
        "left: a stop arrived while the Prepare of left was sent. Every robot was sent the stop again."
    ]
    assert left.received(protocol.PATH_PREPARE)[0].status == 409
    assert left.state == "IDLE" and left.last_result is None
    # a command of after the stop is the operator's new word, and is sent
    conductor.check("right")
    assert len(right.received(protocol.PATH_CHECK)) == 1


def test_an_arm_that_waited_for_its_turn_is_not_begun_after_a_stop(stage):
    show = stage({"left": {}, "right": {}})
    conductor = show.conductor
    show.prepare_all()
    turns = Turns(conductor)
    turns.acquire()
    try:
        thread, refusals = pressed(conductor.arm)
        wait_until(lambda: turns.asked == 1)
        # the stops do not reach the agents: as far as these know, the robots could be armed
        for agent in show.agents.values():
            agent.refuse[protocol.PATH_STOP] = (503, "not now")
        conductor.stop_all()
    finally:
        turns.release()
    ended(thread)
    assert refusals == ["A stop arrived; the Arm was not sent."]
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_TIME) == [] and agent.received(protocol.PATH_ARM) == []
        assert agent.state == "READY"
        del agent.refuse[protocol.PATH_STOP]
    wait_until(lambda: all(show.row(name)["stop"] is None for name in show.agents))


def test_a_go_that_waited_for_its_turn_is_not_begun_after_a_stop(stage):
    show = stage({"left": {"dance_time": 3.0}, "right": {"dance_time": 3.0}})
    conductor = show.conductor
    show.prepare_all()
    conductor.arm()
    exchanges = [len(agent.received(protocol.PATH_TIME)) for agent in show.agents.values()]
    turns = Turns(conductor)
    turns.acquire()
    try:
        thread, refusals = pressed(conductor.go)
        wait_until(lambda: turns.asked == 1)
        assert conductor.stop_all() == {"left": "stopped", "right": "stopped"}
    finally:
        turns.release()
    ended(thread)
    assert refusals == ["A stop arrived; the GO was not sent."]
    assert [len(agent.received(protocol.PATH_TIME)) for agent in show.agents.values()] == exchanges
    assert all(agent.received(protocol.PATH_GO) == [] for agent in show.agents.values())


@pytest.mark.parametrize("stop_reaches_right", [True, False])
def test_no_go_leaves_after_a_stop_that_came_while_the_clocks_were_measured(stage, stop_reaches_right):
    """GO measures every clock before it sends anything, which takes a moment in which STOP ALL can be pressed.
    A robot the stop reached would refuse the GO that followed; one the stop did not reach would take it and
    count down. Neither gets one."""
    show = stage({"left": {"dance_time": 3.0}, "right": {"dance_time": 3.0}}, timing=FAST)
    conductor, right = show.conductor, show.agents["right"]
    show.prepare_all()
    conductor.arm()
    if not stop_reaches_right:
        right.refuse[protocol.PATH_STOP] = (503, "not now")
    measure, stops = conductor._measure_all, []

    def measure_and_stop():
        estimates = measure()
        stops.append(conductor.stop_all())
        return estimates

    conductor._measure_all = measure_and_stop
    with pytest.raises(ConductorError) as refusal:
        conductor.go()
    assert str(refusal.value) == "A stop arrived; the GO was not sent."
    assert stops == [{"left": "stopped", "right": "stopped" if stop_reaches_right else "unconfirmed"}]
    assert all(agent.received(protocol.PATH_GO) == [] for agent in show.agents.values())
    assert right.state == ("DONE" if stop_reaches_right else "ARMED")
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_SETUP and state["show"]["t0"] is None
    # the stop that was pressed is the one in force: a GO that never left needs no stop of its own
    assert state["show"]["stop"]["cause"] == protocol.STOP_OPERATOR
    assert not any("STOP ALL (go_failed" in event["text"] for event in state["log"])
    right.refuse.pop(protocol.PATH_STOP, None)
    wait_until(lambda: show.row("right")["stop"] is None)
    assert right.state == "DONE" and right.received(protocol.PATH_GO) == []


def test_no_arm_leaves_after_a_stop_that_came_while_the_clocks_were_measured(stage):
    show = stage({"left": {}, "right": {}})
    conductor = show.conductor
    show.prepare_all()
    # the stops do not reach the agents: as far as these know, the robots could be armed
    for agent in show.agents.values():
        agent.refuse[protocol.PATH_STOP] = (503, "not now")
    measure = conductor._measure_all
    conductor._measure_all = lambda: (measure(), conductor.stop_all())[0]
    with pytest.raises(ConductorError) as refusal:
        conductor.arm()
    assert str(refusal.value) == "A stop arrived; the Arm was not sent."
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_ARM) == [] and agent.state == "READY"
        del agent.refuse[protocol.PATH_STOP]
    wait_until(lambda: all(show.row(name)["stop"] is None for name in show.agents))


@pytest.mark.parametrize("after", ["left", "right"])
def test_a_stop_that_comes_while_the_arms_are_sent_leaves_no_show_armed(stage, after):
    """The stop does not reach the agents (a device answers in their place), so each of them takes the Arm that
    is on its way or already there. The console must not call that an armed show: the robots that were not
    sent their Arm yet get none, and the ones that were are disarmed."""
    show = stage({"left": {}, "right": {}})
    conductor = show.conductor
    show.prepare_all()
    for agent in show.agents.values():
        agent.refuse[protocol.PATH_STOP] = (503, "not now")
    send = conductor._send_command

    def send_and_stop(robot, path, message):
        answer = send(robot, path, message)
        if path == protocol.PATH_ARM and robot.spec.name == after:
            conductor.stop_all()
        return answer

    conductor._send_command = send_and_stop
    with pytest.raises(ConductorError) as refusal:
        conductor.arm()
    if after == "left":
        assert str(refusal.value) == "A stop arrived; the Arm was not sent."
        assert show.agents["right"].received(protocol.PATH_ARM) == []
    else:
        assert str(refusal.value) == "A stop arrived while the Arm was sent: no show is armed."
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_SETUP and state["show"]["id"] is None
    assert not any(event["text"].startswith("armed") for event in state["log"])
    # every agent that took an Arm was told to give it up
    for name, agent in show.agents.items():
        armed = len(agent.received(protocol.PATH_ARM))
        assert armed == (1 if name == "left" or after == "right" else 0)
        assert len(agent.received(protocol.PATH_DISARM)) >= armed and agent.state == "READY"
        del agent.refuse[protocol.PATH_STOP]
    wait_until(lambda: all(show.row(name)["stop"] is None for name in show.agents))


def test_a_stop_is_not_opened_again_while_a_command_of_the_operator_is_on_its_way(scripted):
    """The watch over an answered stop would open the stop again at the very moment a Check travels to the robot.
    A stop sent then could arrive after the Check and end its process; the answer to the Check decides instead."""
    clock = SetClock()
    conductor, link = scripted(DANCING_STATUS, now=clock.now)
    assert conductor.stop_all() == {"solo": "stopped"}
    stops = stops_sent(link)
    clock.time += conductor.timing.stop_contradiction + 1.0
    link.command_time = 0.4
    thread = threading.Thread(target=conductor.check, args=("solo",))
    thread.start()
    wait_until(lambda: link.count(protocol.PATH_CHECK) == 1)
    # the robot still reports the dance process its agent said it had stopped fifteen seconds ago
    conductor.poll("solo")
    conductor.poll("solo")
    assert conductor.state()["robots"][0]["stop"] is None
    thread.join(5.0)
    assert not thread.is_alive() and link.count("stop") == stops
    # the agent took the Check: whatever process it reports from now on is that one's
    link.answer = {**DANCING_STATUS, "state": "CHECKING"}
    for _ in range(8):
        clock.time += 0.25
        conductor.poll("solo")
    time.sleep(0.15)
    assert conductor.state()["robots"][0]["stop"] is None and link.count("stop") == stops
    assert conductor._robot("solo").commanded is False


def test_a_measurement_needs_half_of_its_exchanges_to_be_the_agents_own(scripted):
    conductor, link = scripted(READY_STATUS)
    # the first exchange only warms the connection up; of the sixteen after it, nine fail the check
    link.bad_exchanges = range(2, 11)
    with pytest.raises(ConductorError, match=r"solo: its agent's clock could not be measured \(only 7 of the 16"):
        conductor.arm()
    assert link.count(protocol.PATH_ARM) == 0 and link.exchanges == 17
    # with eight valid ones (show_protocol.CLOCK_MIN_VALID) the measurement stands
    assert protocol.CLOCK_MIN_VALID == 8
    link.bad_exchanges = range(19, 27)
    conductor.arm()
    assert conductor.state()["robots"][0]["clock"]["samples"] == 8
    assert conductor.show_state() == protocol.CONDUCTOR_ARMED


def test_answers_no_agent_sends_do_not_end_a_thread_of_the_console(scripted):
    conductor, link = scripted(READY_STATUS)
    deep: list = []
    for _ in range(100_000):
        deep = [deep]
    for odd in (
        {**READY_STATUS, "config": {"motion_duration_s": 10**400}},
        {**READY_STATUS, "log": deep},
        {**READY_STATUS, "child": {"pid": object()}},
    ):
        link.answer = odd
        conductor.poll("solo")
        row = conductor.state()["robots"][0]
        assert "status is not usable" in row["error"], odd.keys()
        json.dumps(conductor.state(), allow_nan=False)
    # a number that is not finite is not kept as one
    link.answer = {**READY_STATUS, "time": float("inf"), "config": {"start_time": float("nan")}}
    conductor.poll("solo")
    status = conductor.state()["robots"][0]["status"]
    assert status["time"] is None and status["config"]["start_time"] is None

    # clock answers: whatever reading them raises, the measurement fails and the command is refused
    link.answer = dict(READY_STATUS)
    conductor.poll("solo")
    for failure in (RecursionError("too deep"), OverflowError("too large"), TypeError("a list"), KeyError("t_send")):

        def exchange(failure=failure):
            raise failure

        link.exchange_time = exchange
        with pytest.raises(ConductorError, match="solo: its agent's clock could not be measured"):
            conductor.arm()
    assert link.count(protocol.PATH_ARM) == 0


# ---------------------------------------------------------------------- the threads of a stop


class ThreadLimit:
    """A process that cannot start every thread it asks for: the start of a thread whose name ``refuses``
    accepts fails the way it does at the limit of a process's threads or memory."""

    def __init__(self):
        self.refuses = lambda name: False
        self.failed: list[str] = []

    def refuse_all_of_the_console(self) -> None:
        """From now on no thread starts, except those the servers of the fake agents and devices start to serve
        a connection: it is the operator PC that is at its limit here, not the robots' PCs."""
        self.refuses = lambda name: not threading.current_thread().name.startswith("show-http-")


@pytest.fixture()
def thread_limit(monkeypatch):
    limit = ThreadLimit()
    start = threading.Thread.start

    def start_or_fail(thread):
        if limit.refuses(thread.name):
            limit.failed.append(thread.name)
            raise RuntimeError("can't start new thread")
        return start(thread)

    monkeypatch.setattr(threading.Thread, "start", start_or_fail)
    return limit


def test_every_thread_a_stop_needs_is_there_when_the_conductor_has_started(scripted):
    """Per robot: the thread that begins the attempts, one for the session's connection, and for new connections
    as many as attempts can be under way at once, plus one."""
    assert ConductorTiming().stop_workers == 5
    assert ConductorTiming(stop_timeout=1.0, stop_period=0.3).stop_workers == 5
    assert ConductorTiming(stop_timeout=0.15, stop_period=0.25).stop_workers == 2
    wait_until(lambda: stop_threads() == [])
    conductor, link = scripted(DANCING_STATUS, start=False)
    assert stop_threads() == []
    conductor.start(by_hand=True)
    # the scripted timing: a time limit of 0.2 s and an attempt every 0.05 s
    assert stop_threads() == [
        "show-stop-solo",
        "show-stop-solo-1",
        "show-stop-solo-2",
        "show-stop-solo-3",
        "show-stop-solo-4",
        "show-stop-solo-5",
        "show-stop-solo-s",
    ]
    with pytest.raises(RuntimeError, match="started already"):
        conductor.start()
    conductor.close()
    wait_until(lambda: stop_threads() == [])


def console_threads() -> list[str]:
    """Names of the conductor threads of the robot ``solo`` that run."""
    names = ("show-stop-solo", "show-robot-solo", "show-tick", "show-log")
    return sorted(thread.name for thread in threading.enumerate() if thread.name.startswith(names))


@pytest.mark.parametrize(
    "refused", ["show-stop-solo", "show-stop-solo-3", "show-stop-solo-s", "show-robot-solo", "show-tick", "show-log"]
)
def test_a_conductor_that_cannot_start_one_of_its_threads_does_not_start(scripted, thread_limit, refused):
    """A console that came up without one of the threads of its stops would find out at the stop. It does not
    come up: the start fails with the reason, and what was started is ended again."""
    wait_until(lambda: console_threads() == [])
    conductor, link = scripted(DANCING_STATUS, start=False)
    thread_limit.refuses = lambda name: name == refused
    with pytest.raises(ConductorError) as failure:
        conductor.start()
    text = str(failure.value)
    assert text.startswith(
        f"The console cannot start: its thread {refused!r} could not be started (RuntimeError: can't start new thread)."
    )
    assert "start the console again" in text and thread_limit.failed == [refused]
    wait_until(lambda: console_threads() == [])
    # what is left is a conductor that has ended: it commands nothing and does not pretend to stop anything
    thread_limit.refuses = lambda name: False
    conductor.set_operator_attached(True)
    conductor.poll("solo")
    with pytest.raises(ConductorError, match="no threads to send a stop with"):
        conductor.check("solo")
    assert conductor.stop_all() == {"solo": "unconfirmed"} and stop_entry(conductor)["detail"] == STOPS_NOT_SENT
    assert link.count("stop") == 0 and link.count(protocol.PATH_CHECK) == 0


def test_a_stop_asked_of_a_conductor_without_its_threads_is_not_confirmed_and_says_that_nothing_is_sent(scripted):
    """Before the start and after the end nobody is there to send a stop. No robot is commanded by such a
    conductor, and a stop asked of it is answered at once with what it is: not sent."""
    conductor, link = scripted(READY_STATUS, start=False)
    conductor.set_operator_attached(True)
    conductor.poll("solo")
    assert conductor.show_state() == protocol.CONDUCTOR_READY
    for command in (
        lambda: conductor.check("solo"),
        lambda: conductor.prepare("solo", confirmed=True),
        conductor.arm,
    ):
        with pytest.raises(ConductorError, match="This console has no threads to send a stop with"):
            command()
    assert [entry[0] for entry in link.sent] == ["heartbeat"] and link.exchanges == 0
    began = time.monotonic()
    assert conductor.stop_all() == {"solo": "unconfirmed"}
    assert time.monotonic() - began < 0.3 and link.count("stop") == 0
    assert stop_entry(conductor) == {
        "result": "unconfirmed",
        "detail": STOPS_NOT_SENT,
        "latency_s": None,
        "attempts": 0,
    }
    assert f"NO STOP WAS SENT: {STOPS_NOT_SENT}" in [event["text"] for event in conductor.state()["log"]]
    assert "emergency stop" in STOPS_NOT_SENT

    # the same after the end
    ended, link = scripted(DANCING_STATUS)
    ended.close()
    assert ended.stop_all() == {"solo": "unconfirmed"} and stop_entry(ended)["detail"] == STOPS_NOT_SENT
    time.sleep(0.1)
    assert link.count("stop") == 0
    # and no GO leaves a conductor that ended while its show was armed
    armed, link = scripted(READY_STATUS)
    armed.arm()
    link.answer = {**READY_STATUS, "state": "ARMED"}
    armed.poll("solo")
    armed.close()
    with pytest.raises(ConductorError, match="This console has no threads to send a stop with"):
        armed.go()
    assert link.count(protocol.PATH_GO) == 0


def test_a_stop_a_second_stop_and_the_repetition_start_no_thread(stage, thread_limit):
    """The operator PC cannot start a single thread any more, from the moment the console is up. STOP ALL must
    reach every robot all the same, without one robot's dead link holding up another, and the stop of the
    robot that does not answer must be sent again and again: by the threads that were made at the start."""
    show = stage(
        {name: {"dance_time": 60.0, "on_link_loss": protocol.ON_LINK_LOSS_CONTINUE} for name in "abc"}, timing=FAST
    )
    conductor, b = show.conductor, show.agents["b"]
    show.to_countdown()
    show.run(11.0)
    assert [agent.state for agent in show.agents.values()] == ["DANCING"] * 3
    # the stop of b meets a device that answers in the agent's place, so that only what the console does counts
    b.refuse[protocol.PATH_STOP] = (503, "not now")
    thread_limit.refuse_all_of_the_console()

    pressed = time.monotonic()
    assert conductor.stop_all() == {"a": "stopped", "b": "unconfirmed", "c": "stopped"}
    assert time.monotonic() - pressed < FAST.stop_wait
    assert [agent.state for agent in show.agents.values()] == ["DONE", "DANCING", "DONE"]
    state = show.state()
    row = show.row("b")
    assert row["stop"]["result"] == "unconfirmed" and STOP_NOT_CONFIRMED in row["problems"]
    # what the device said is not shown as the agent's word, and not as a refusal of the agent
    assert row["stop"]["detail"] == unsigned_refusal_text(503)
    assert any(
        event["text"].startswith("b: NO ANSWER TO THE STOP YET (HTTP status 503, not signed by the agent")
        for event in state["log"]
    )
    assert not any("REFUSED" in event["text"] or "not now" in event["text"] for event in state["log"])
    banners = {banner["kind"]: banner for banner in state["show"]["banners"]}
    assert banners["stop_unconfirmed"]["robots"] == ["b"]
    with pytest.raises(ConductorError, match="b: its stop is not confirmed"):
        conductor.arm()

    # the repetition, with nobody pressing anything: an attempt every period (0.25 s here), two requests each
    sent = len(b.received(protocol.PATH_STOP))
    wait_until(lambda: len(b.received(protocol.PATH_STOP)) >= sent + 6)
    assert b.state == "DANCING"
    # a second STOP ALL
    assert conductor.stop_all() == {"a": "stopped", "b": "unconfirmed", "c": "stopped"}
    assert show.state()["show"]["stop"]["robots"]["b"]["attempts"] >= 4
    # the device gives way: the next attempt is the agent's to answer
    del b.refuse[protocol.PATH_STOP]
    wait_until(lambda: show.row("b")["stop"] is None)
    assert b.state == "DONE" and b.stop_cause == protocol.STOP_OPERATOR
    assert show.state()["show"]["stop"]["robots"]["b"]["result"] == "stopped"
    assert any("b: the stop is confirmed" in event["text"] for event in show.state()["log"])
    # not one thread was asked for in all of this
    assert thread_limit.failed == []


def test_an_attempt_without_an_answer_by_its_time_limit_has_failed_whatever_its_requests_do(scripted):
    """Requests that do not end: a link that does not keep the time limit of a request, as a connection on which
    an answer arrives one byte at a time once did. The attempt is over at its time limit all the same (the row
    is unconfirmed, the banner is up, the log says so), a further STOP ALL waits for nothing, and when every
    thread of the robot is caught in such a request the row says that too instead of counting attempts nobody
    sends."""
    conductor, link = scripted(DANCING_STATUS, stop_wait=0.05)
    gate = link.stop_gate = threading.Event()
    link.stop_error = AgentError("the connection was closed")
    try:
        pressed = time.monotonic()
        assert conductor.stop_all() == {"solo": "pending"}
        wait_until(lambda: stop_entry(conductor)["result"] == "unconfirmed", timeout=3.0)
        # at the time limit of the first attempt (0.2 s), although none of its requests has ended
        assert 0.2 <= time.monotonic() - pressed < 1.0
        state = conductor.state()
        assert stop_entry(conductor)["detail"].startswith("no answer within 0.2 s")
        assert state["robots"][0]["problems"] == [STOP_NOT_CONFIRMED]
        assert [banner["kind"] for banner in state["show"]["banners"]] == ["stop_unconfirmed"]
        assert [event["text"] for event in state["log"] if "NO ANSWER" in event["text"]] == [
            "solo: NO ANSWER TO THE STOP YET (no answer within 0.2 s); it is sent again until it is confirmed, and"
            " this robot gets no heartbeat until then"
        ]
        # a further STOP ALL neither waits for the requests under way nor for its own
        pressed = time.monotonic()
        assert conductor.stop_all() == {"solo": "unconfirmed"}
        assert time.monotonic() - pressed < 0.15
        # the five threads for a new connection and the one for the session's are all caught by now
        wait_until(lambda: "no further stop can be sent for now" in stop_entry(conductor)["detail"])
        assert stop_entry(conductor)["detail"] == (
            "no answer within 0.2 s; no further stop can be sent for now: every request sent so far is still under"
            " way, the oldest beyond its time limit of 0.2 s"
        )
        assert link.count("stop") == 5 and link.count("stop_in_session") == 1
        # from here on nothing changes, and nothing is announced to the pages as if it did
        version, attempts = conductor.state()["version"], stop_entry(conductor)["attempts"]
        time.sleep(0.4)
        assert conductor.state()["version"] == version and stop_entry(conductor)["attempts"] == attempts
        assert link.count("stop") == 5
    finally:
        gate.set()
    # the requests end at last, unanswered: the threads are free again and the stop goes out at its pace
    wait_until(lambda: link.count("stop") >= 9)
    assert stop_entry(conductor)["detail"] == "the connection was closed"
    link.stop_error = None
    wait_until(lambda: stop_entry(conductor)["result"] == "stopped")


def within_the_pace(link: ScriptedLink, first: float, period: float, before: int = 0) -> bool:
    """Whether no more stops left on a new connection (after the first ``before``) than one at ``first`` and one
    every ``period`` since: a bound that a slow machine cannot break, because it only makes attempts late."""
    return link.count("stop") - before <= 1 + int((time.monotonic() - first) / period)


def test_a_burst_of_stops_begins_one_attempt_and_the_next_ones_keep_their_pace(scripted):
    """An operator whose robot does not stop presses STOP ALL again and again. Each press used to begin an
    attempt of its own: six of them took every thread of the robot, and the next attempt could begin only when
    the first request ran out of time, a whole time limit later instead of one period. The first press begins
    the first attempt at once; the others change nothing."""
    period = 0.4
    conductor, link = scripted(DANCING_STATUS, stop_period=period, stop_timeout=1.6, stop_wait=0.01)
    assert conductor.timing.stop_workers == 5
    gate = link.stop_gate = threading.Event()
    link.stop_error = AgentError("the connection was closed")
    try:
        first = time.monotonic()
        assert [conductor.stop_all() for _ in range(6)] == [{"solo": "pending"}] * 6
        assert stops_sent(link) >= 1 and link.stop_times[0] - first < period
        assert within_the_pace(link, first, period), link.stop_times
        # the attempts go on at their pace, with threads to spare, and a press in between adds none
        for expected in (2, 3, 4):
            wait_until(lambda expected=expected: link.count("stop") >= expected)
            assert within_the_pace(link, first, period), link.stop_times
            conductor.stop_all()
            conductor.stop_all()
            assert within_the_pace(link, first, period), link.stop_times
        assert link.count("stop_in_session") == 1
    finally:
        link.stop_error = None
        gate.set()
    # the requests are answered at last: the stop is confirmed, and no request is on the books any more
    wait_until(lambda: conductor.state()["robots"][0]["stop"] is None)
    assert stop_entry(conductor)["result"] == "stopped"
    crew = conductor._stop_crews["solo"]
    wait_until(lambda: (crew.free, crew.session_free, crew.under_way) == (5, True, []))
    # a stop that is asked for after that is a new one, and its first attempt begins at once
    stops = link.count("stop")
    pressed = time.monotonic()
    conductor.stop_all()
    wait_until(lambda: link.count("stop") == stops + 1)
    assert link.stop_times[-1] - pressed < period
    wait_until(lambda: stop_entry(conductor)["result"] == "stopped")


def test_a_stop_that_was_opened_again_keeps_its_pace_too_and_the_stop_after_it_begins_at_once(scripted):
    clock = SetClock()
    period = 0.4
    conductor, link = scripted(DANCING_STATUS, now=clock.now, stop_period=period)
    assert conductor.stop_all() == {"solo": "stopped"}
    for _ in range(57):
        clock.time += 0.25
        conductor.poll("solo")
    assert conductor.state()["robots"][0]["problems"] == [STOP_OPEN_AGAIN]
    # the first attempt of the stop that was opened again begins at once, and six presses add none
    wait_until(lambda: link.count("stop") == 2)
    first = link.stop_times[1]
    assert [conductor.stop_all() for _ in range(6)] == [{"solo": "unconfirmed"}] * 6
    assert within_the_pace(link, first, period, before=1), link.stop_times
    wait_until(lambda: link.count("stop") >= 4)
    assert within_the_pace(link, first, period, before=1), link.stop_times

    link.answer = dict(DONE_STATUS)
    clock.time += 0.25
    conductor.poll("solo")
    assert conductor.state()["robots"][0]["stop"] is None
    time.sleep(0.1)
    stops = link.count("stop")
    pressed = time.monotonic()
    assert conductor.stop_all() == {"solo": "stopped"}
    wait_until(lambda: link.count("stop") == stops + 1)
    assert link.stop_times[-1] - pressed < period


def test_threads_that_are_busy_with_young_requests_are_not_said_to_be_beyond_their_time_limit(scripted):
    """Stops that are confirmed (by a status without a dance process) and asked for again in quick succession,
    over a link whose requests hang: soon every thread of the robot holds a request, none of them old. That is
    the stop being sent, not a link that does not keep its time limits, and the row must not say otherwise.
    Once the oldest request is beyond its limit, it says so."""
    limit = 1.5
    conductor, link = scripted(DONE_STATUS, stop_period=0.5, stop_timeout=limit, stop_wait=0.01)
    crew = conductor._stop_crews["solo"]
    gate = link.stop_gate = threading.Event()
    link.stop_error = AgentError("the connection was closed")
    try:
        first = time.monotonic()
        while crew.free > 0 or crew.session_free:
            assert time.monotonic() - first < 10.0
            sent = link.count("stop")
            conductor.stop_all()
            wait_until(lambda sent=sent: link.count("stop") > sent)
            conductor.poll("solo")
            assert conductor.state()["robots"][0]["stop"] is None
        # every thread holds a request now; one more stop finds none
        sent = link.count("stop")
        assert sent >= conductor.timing.stop_workers and link.count("stop_in_session") == 1
        conductor.stop_all()
        seen = ""
        while "beyond its time limit" not in seen:
            assert time.monotonic() - first < 10.0
            time.sleep(0.02)
            sampled = time.monotonic()
            seen = stop_entry(conductor)["detail"]
            # nothing is said before a request is as old as that
            assert not seen or sampled - first >= limit, seen
        assert seen == (
            "no further stop can be sent for now: every request sent so far is still under way, the oldest beyond"
            f" its time limit of {limit:g} s"
        )
        assert stop_entry(conductor)["result"] == "unconfirmed" and stop_entry(conductor)["attempts"] == 0
        assert link.count("stop") == sent
    finally:
        link.stop_error = None
        gate.set()
    wait_until(lambda: stop_entry(conductor)["result"] == "stopped")


def test_the_oldest_request_under_way_decides_whether_the_threads_are_held_beyond_their_time_limit(scripted):
    """Requests of several ages hold every thread of a robot: one that is beyond its time limit is what keeps
    the next attempt from a thread, however young the others are. The books are set by hand, so that the ages
    are exact."""
    conductor, link = scripted(DANCING_STATUS, stop_period=30.0, stop_timeout=1.0)
    link.stop_error = AgentError("timed out")
    assert conductor.stop_all() == {"solo": "unconfirmed"}
    robot, crew = conductor._robots["solo"], conductor._stop_crews["solo"]
    books = (conductor.timing.stop_workers, True, [])
    wait_until(lambda: (crew.free, crew.session_free, crew.under_way) == books)
    with conductor._lock:
        loop = conductor._stop_loop_of("solo")
        crew.free, crew.session_free = 0, False
        crew.under_way[:] = [10.0, 10.9]
        try:
            conductor._begin_stop_attempt(robot, crew, loop, 10.95)
            young = stop_entry(conductor)["detail"]
            conductor._begin_stop_attempt(robot, crew, loop, 11.0)
            old = stop_entry(conductor)["detail"]
        finally:
            crew.free, crew.session_free = books[:2]
            crew.under_way.clear()
    assert young == "timed out"
    assert old == (
        "timed out; no further stop can be sent for now: every request sent so far is still under way, the oldest"
        " beyond its time limit of 1 s"
    )
    assert stop_entry(conductor)["attempts"] == 1


class NoText(Exception):
    """An error that cannot say what it is."""

    def __str__(self) -> str:
        raise RuntimeError("no text")


@pytest.mark.parametrize(
    ("error", "shown"),
    [(NoText(), "NoText"), (SystemExit(3), "SystemExit: 3"), (KeyboardInterrupt(), "KeyboardInterrupt")],
    ids=["an error without a text", "SystemExit", "KeyboardInterrupt"],
)
def test_the_books_of_a_stop_request_are_kept_whatever_the_link_raises(scripted, error, shown):
    """A request that ended in a way nobody foresaw is still a request that ended: its thread is free for the
    next one and its attempt has failed. Kept open in the books, a handful of such requests would be the last
    ones this robot is ever sent, with a row that says "pending"."""
    conductor, link = scripted(DANCING_STATUS)
    threads = stop_threads()
    link.stop_error = error
    assert conductor.stop_all() == {"solo": "unconfirmed"}
    assert stop_entry(conductor)["detail"] == shown
    time.sleep(0.6)
    first = link.count("stop")
    time.sleep(0.6)
    second = link.count("stop")
    # one every 0.05 s all the while, far beyond the number of threads the robot has
    assert first >= 7 and second >= first + 4
    assert stop_entry(conductor)["result"] == "unconfirmed" and stop_threads() == threads
    assert [banner["kind"] for banner in conductor.state()["show"]["banners"]] == ["stop_unconfirmed"]
    # and the stop is confirmed as ever
    link.stop_error = None
    wait_until(lambda: stop_entry(conductor)["result"] == "stopped")


def test_nothing_a_round_of_a_stop_raises_ends_its_thread(scripted):
    """No thread could take the place of the one that repeats a robot's stop. Whatever a round raises, also
    what is no ``Exception`` and also while the log fails, the next round follows at the loop's pace."""
    conductor, link = scripted(DANCING_STATUS)
    link.stop_error = AgentError("timed out")
    begin, note = conductor._begin_stop_attempt, conductor._note
    rounds = []
    breaks = {2: ValueError("round 2 broke"), 3: ValueError("round 3 broke"), 4: SystemExit(4), 5: KeyboardInterrupt()}

    def begin_or_break(*arguments) -> None:
        rounds.append(time.monotonic())
        if len(rounds) in breaks:
            raise breaks[len(rounds)]
        begin(*arguments)

    def note_or_break(text: str) -> None:
        if "round 3 broke" in text:
            raise OSError("the log broke too")
        note(text)

    conductor._begin_stop_attempt, conductor._note = begin_or_break, note_or_break
    threads = stop_threads()
    assert conductor.stop_all() == {"solo": "unconfirmed"}
    wait_until(lambda: len(rounds) >= 9)
    assert stop_threads() == threads and link.count("stop") >= 4
    # the rounds that broke kept the pace too: no round follows the one before it at once
    assert min(later - earlier for earlier, later in pairwise(rounds[:9])) > 0.02
    log = [event["text"] for event in conductor.state()["log"]]
    assert "internal error in the stop of solo: ValueError: round 2 broke" in log
    assert "internal error in the stop of solo: SystemExit: 4" in log
    assert "internal error in the stop of solo: KeyboardInterrupt" in log
    assert not any("round 3 broke" in line for line in log)
    # and the stop is confirmed as ever
    link.stop_error = None
    wait_until(lambda: stop_entry(conductor)["result"] == "stopped")


def test_nothing_ends_a_thread_that_sends_stop_requests(scripted):
    """The same for the threads that send: one that ended would be one request less in every attempt to come."""
    conductor, link = scripted(DANCING_STATUS)
    request, calls = conductor._stop_request, []

    def request_or_break(*arguments) -> None:
        calls.append(arguments)
        if len(calls) <= 2:
            # both requests of the first attempt, before anything is noted
            raise SystemExit(len(calls))
        request(*arguments)

    conductor._stop_request = request_or_break
    threads = stop_threads()
    conductor.stop_all()
    wait_until(lambda: stop_entry(conductor)["result"] == "stopped")
    assert len(calls) >= 3 and stop_threads() == threads


def test_closing_sends_an_open_stop_once_more_and_waits_for_none_of_its_requests(scripted):
    conductor, link = scripted(DANCING_STATUS, stop_period=30.0)
    gate = link.stop_gate = threading.Event()
    link.stop_error = AgentError("the connection was closed")
    try:
        assert conductor.stop_all() == {"solo": "unconfirmed"}
        assert link.count("stop") == 1 and link.count("stop_in_session") == 1
        began = time.monotonic()
        conductor.close()
        # both requests of the first attempt still hang, and so will the one that leaves now
        assert time.monotonic() - began < 0.5
        wait_until(lambda: link.count("stop") == 2)
    finally:
        gate.set()
    wait_until(lambda: stop_threads() == [])
    assert link.count("stop") == 2


# ---------------------------------------------------------------------- a GO that does not reach every robot


def test_a_go_whose_thread_cannot_be_started_is_a_failed_go_and_every_robot_is_stopped(stage, thread_limit):
    """The GOs leave from a thread each. When one of them cannot be started, the robots whose GO left hold a
    start time: none of them may start alone, and the operator must be told in the console's own way."""
    names = ("left", "right", "third")
    show = stage({name: {"dance_time": 30.0} for name in names}, timing=FAST)
    conductor = show.conductor
    show.prepare_all()
    conductor.arm()
    show.run(0.5)
    thread_limit.refuses = lambda name: name == "show-go-right"
    with pytest.raises(ConductorError) as failure:
        conductor.go()
    assert str(failure.value) == (
        "GO failed (right: its GO was not sent, because this console could not start a thread for it"
        " (RuntimeError: can't start new thread)). Every robot was sent a stop."
    )
    assert thread_limit.failed == ["show-go-right"]
    # the first robot's GO was on its way already; no further one was sent after the failure
    assert [len(show.agents[name].received(protocol.PATH_GO)) for name in names] == [1, 0, 0]
    state = show.state()
    assert state["show"]["stop"]["cause"] == STOP_GO_FAILED and state["show"]["t0"] is None
    assert state["show"]["state"] == protocol.CONDUCTOR_SETUP
    for agent in show.agents.values():
        stops = agent.received(protocol.PATH_STOP)
        assert stops and {stop.body["reason"] for stop in stops} == {STOP_GO_FAILED}
        assert agent.state == "DONE" and agent.last_result["outcome"] == "interrupted"
    # the robot that had its start time never starts
    thread_limit.refuses = lambda name: False
    show.run(14.0)
    assert [agent.state for agent in show.agents.values()] == ["DONE"] * 3
    assert show.agents["left"].last_result["schedule"]["step0_delay_s"] is None


def test_a_go_without_an_answer_by_its_time_limit_is_a_failed_go_whatever_its_request_does(scripted):
    """A link that does not keep the time limit of a command: the GO of one robot hangs. The others' start
    times run meanwhile, so the console does not wait for the request: at the limit the GO has failed."""
    conductor, link = scripted(READY_STATUS, request_timeout=0.2, poll_timeout=0.1)
    assert conductor.timing.go_timeout == pytest.approx(0.3)
    conductor.arm()
    link.answer = {**READY_STATUS, "state": "ARMED"}
    conductor.poll("solo")
    command, gate = link.command, threading.Event()

    def command_or_hang(path, message) -> dict:
        if path != protocol.PATH_GO:
            return command(path, message)
        link.sent.append((path, dict(message)))
        gate.wait(30.0)
        return {}

    link.command = command_or_hang
    armed_show = conductor._show
    try:
        began = time.monotonic()
        with pytest.raises(ConductorError) as failure:
            conductor.go()
        assert 0.3 <= time.monotonic() - began < 1.5
        assert str(failure.value) == (
            "GO failed (solo: no answer; it may still be carried out within 2 s (its GO was not answered within"
            " 0.3 s)). Every robot was sent a stop."
        )
        assert link.count(protocol.PATH_GO) == 1
        wait_until(lambda: ("stop", STOP_GO_FAILED) in link.sent)
        state = conductor.state()
        assert state["show"]["stop"]["cause"] == STOP_GO_FAILED and state["show"]["t0"] is None
        assert state["show"]["state"] == protocol.CONDUCTOR_SETUP
        # the stop is answered, and nothing moves in the robot's row any more
        wait_until(lambda: stop_entry(conductor)["result"] == "stopped" and len(link.sent) == sent_when_quiet(link))
        before = conductor.state()
        assert [thread.name for thread in threading.enumerate() if thread.name == "show-go-solo"] == ["show-go-solo"]
    finally:
        gate.set()
    # the answer that comes after all is the answer to a GO that had failed: it counts for nothing
    wait_until(lambda: not any(thread.name == "show-go-solo" for thread in threading.enumerate()))
    assert armed_show.robots["solo"].go_order is None and armed_show.t0 is None
    after = conductor.state()
    assert after["robots"] == before["robots"] and after["version"] == before["version"]
    assert after["show"] == before["show"] and after["show"]["state"] == protocol.CONDUCTOR_SETUP


def test_whatever_fails_in_the_console_while_the_go_is_sent_every_robot_is_stopped(stage):
    """After the first GO may have left, nothing but the console's own refusal leaves ``go()``: an error nobody
    foresaw stops the robots like a GO that failed."""
    show = stage({"left": {"dance_time": 3.0}, "right": {"dance_time": 3.0}})
    conductor = show.conductor
    show.prepare_all()
    conductor.arm()
    send_go = conductor._send_go

    def send_and_break(armed_show, messages):
        send_go(armed_show, messages)
        raise RuntimeError("broke after the GOs left")

    conductor._send_go = send_and_break
    with pytest.raises(ConductorError) as failure:
        conductor.go()
    assert str(failure.value) == (
        "GO failed (this console failed while it sent the GO (RuntimeError: broke after the GOs left)). Every robot"
        " was sent a stop."
    )
    for agent in show.agents.values():
        assert len(agent.received(protocol.PATH_GO)) == 1
        assert {stop.body["reason"] for stop in agent.received(protocol.PATH_STOP)} == {STOP_GO_FAILED}
        assert agent.state == "DONE" and agent.last_result["outcome"] == "interrupted"
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_SETUP


@pytest.fixture()
def behind_devices(tmp_path):
    """Fake agents, each behind a :class:`SlowDevice`, and a started conductor on the real clock."""
    made = []

    def make(agents: dict[str, dict], timing: ConductorTiming = REAL, lead_time: float = 3.0):
        fakes = {
            name: FakeAgent(KEY, name, go_window=(0.1, 20.0), **options).start() for name, options in agents.items()
        }
        devices = {name: SlowDevice(agent.port) for name, agent in fakes.items()}
        raw = {
            "schema_version": 1,
            "name": "slow",
            "audio": None,
            "robots": [{"name": name, "agent": device.address} for name, device in devices.items()],
        }
        preset = dataclasses.replace(parse_show_preset(raw, tmp_path / "slow.json"), lead_time=lead_time)
        conductor = ShowConductor(
            preset, connect_agents(preset, KEY, timing), log_root=tmp_path / "shows_log", timing=timing
        )
        made.append((conductor, fakes, devices))
        conductor.start()
        wait_until(lambda: all(robot["online"] for robot in conductor.state()["robots"]))
        conductor.set_operator_attached(True)
        for name in fakes:
            conductor.prepare(name, confirmed=True)
        wait_until(lambda: conductor.show_state() == protocol.CONDUCTOR_READY)
        return conductor, fakes, devices

    yield make
    for conductor, fakes, devices in made:
        conductor.close()
        for served in (*devices.values(), *fakes.values()):
            served.close()


def test_a_go_answered_one_byte_at_a_time_fails_at_its_time_limit_and_no_robot_starts_alone(behind_devices):
    """A device accepts the GO of one robot and answers a byte now and then, for ever. The request ends at its
    time limit like one without an answer; the robot that took its GO is stopped before its start."""
    conductor, agents, devices = behind_devices({"left": {"dance_time": 30.0}, "right": {"dance_time": 30.0}})
    conductor.arm()
    devices["left"].trickle.add(protocol.PATH_GO)
    began = time.monotonic()
    with pytest.raises(ConductorError, match=r"GO failed \(left: no answer; it may still be carried out within 2 s"):
        conductor.go()
    # the clock measurement, then the limit of the request (0.5 s); never the device's patience
    assert time.monotonic() - began < REAL.go_timeout + 1.5
    assert agents["left"].received(protocol.PATH_GO) == [] and len(agents["right"].received(protocol.PATH_GO)) == 1
    wait_until(lambda: agents["right"].state == "DONE" and agents["left"].state == "DONE")
    for agent in agents.values():
        assert {stop.body["reason"] for stop in agent.received(protocol.PATH_STOP)} == {STOP_GO_FAILED}
    assert agents["right"].last_result["outcome"] == "interrupted"
    assert agents["right"].last_result["schedule"]["step0_delay_s"] is None
    state = conductor.state()
    assert state["show"]["stop"]["cause"] == STOP_GO_FAILED and state["show"]["t0"] is None


def test_closing_the_conductor_waits_for_no_request_that_is_under_way(behind_devices):
    """A GO that hangs (its time limit here is 20 s) while the console ends: closing ends the request instead
    of waiting for it, and the GO it belonged to fails."""
    timing = dataclasses.replace(REAL, request_timeout=20.0)
    conductor, agents, devices = behind_devices({"solo": {"dance_time": 30.0}}, timing=timing)
    conductor.arm()
    devices["solo"].trickle.add(protocol.PATH_GO)
    failures = []

    def press_go() -> None:
        try:
            conductor.go()
        except ConductorError as error:
            failures.append(str(error))

    thread = threading.Thread(target=press_go)
    thread.start()
    wait_until(lambda: devices["solo"].requests(protocol.PATH_GO))
    time.sleep(0.1)
    began = time.monotonic()
    conductor.close()
    assert time.monotonic() - began < 1.5
    thread.join(3.0)
    assert not thread.is_alive() and len(failures) == 1 and failures[0].startswith("GO failed (solo: no answer")


def test_closing_the_conductor_ends_a_status_round_that_is_under_way(behind_devices):
    """The same for a heartbeat that hangs: the thread of that robot's status rounds ends with the request, and
    closing does not spend its patience on it."""
    timing = dataclasses.replace(REAL, poll_timeout=20.0)
    conductor, agents, devices = behind_devices({"solo": {}}, timing=timing)
    device = devices["solo"]
    device.trickle.add(protocol.PATH_HEARTBEAT)
    caught = time.monotonic()
    wait_until(lambda: any(at > caught for at in device.requests(protocol.PATH_HEARTBEAT)))
    time.sleep(0.1)
    began = time.monotonic()
    conductor.close()
    assert time.monotonic() - began < 1.5
    assert not [thread for thread in threading.enumerate() if thread.name == "show-robot-solo"]


def test_stops_answered_one_byte_at_a_time_fail_at_their_time_limit_and_the_next_one_gets_through(behind_devices):
    """A device keeps every stop of a dancing robot from its agent and answers each a byte now and then; the
    robot was told to dance on without the console. Every attempt is over at its time limit, the attempts
    keep their pace however many of them hang, and when the path is whole again the next attempt is the
    agent's to answer."""
    options = {"dance_time": 60.0, "on_link_loss": protocol.ON_LINK_LOSS_CONTINUE}
    conductor, agents, devices = behind_devices({"solo": options}, lead_time=0.6)
    solo, device = agents["solo"], devices["solo"]
    conductor.arm()
    conductor.go()
    wait_until(lambda: solo.state == "DANCING")

    def row() -> dict:
        return conductor.state()["robots"][0]

    device.trickle.add(protocol.PATH_STOP)
    pressed = time.monotonic()
    assert conductor.stop_all() in ({"solo": "pending"}, {"solo": "unconfirmed"})
    wait_until(lambda: row()["stop"] is not None and row()["stop"]["result"] == "unconfirmed", timeout=3.0)
    # at the time limit of a stop (0.3 s), not when the device lets go
    assert time.monotonic() - pressed < REAL.stop_timeout + 1.0
    state = conductor.state()
    assert [banner["kind"] for banner in state["show"]["banners"] if banner["kind"] == "stop_unconfirmed"]
    assert any("solo: NO ANSWER TO THE STOP YET" in event["text"] for event in state["log"])
    # the attempts go on at their pace (0.05 s) while each of them runs into its limit
    time.sleep(1.0)
    late = [at for at in device.requests(protocol.PATH_STOP) if at - pressed > 0.6]
    assert len(late) >= 4 and solo.state == "DANCING" and solo.received(protocol.PATH_STOP) == []
    # a further STOP ALL neither hangs nor is lost
    again = time.monotonic()
    assert conductor.stop_all() == {"solo": "unconfirmed"}
    assert time.monotonic() - again < 0.25

    healed = time.monotonic()
    device.trickle.clear()
    wait_until(lambda: solo.state == "DONE", timeout=3.0)
    # within a period or so, not after the requests that hung
    assert time.monotonic() - healed < 1.0
    assert solo.stop_cause == protocol.STOP_OPERATOR
    wait_until(lambda: row()["stop"] is None)
    assert conductor.state()["show"]["stop"]["robots"]["solo"]["result"] == "stopped"


# ---------------------------------------------------------------------- a stop the agent answered, held to its status


def test_a_stop_the_agent_answered_is_opened_again_when_its_status_keeps_showing_the_same_dance_process(scripted):
    """Defence in depth behind the signed answers: the agent said "stopped" and its own status goes on showing
    the dance process its answer showed, beyond the time after which an agent kills a process that ignores its
    stop. Whatever the reason, the console must not show that stop as confirmed nor keep the robot dancing with
    heartbeats."""
    clock = SetClock()
    conductor, link = scripted(DANCING_STATUS, now=clock.now)
    assert conductor.timing.stop_contradiction == protocol.STOP_KILL_AFTER + 2.0 == 14.0
    assert conductor.stop_all() == {"solo": "stopped"}
    stops = stops_sent(link)

    # up to the limit the status may lag behind: a dance process takes its time to end
    for _ in range(56):
        clock.time += 0.25
        conductor.poll("solo")
    assert clock.time == 114.0 and link.count("heartbeat") == 57 and link.count("status") == 0
    row = conductor.state()["robots"][0]
    assert row["stop"] is None and row["problems"] == []
    assert conductor.state()["show"]["banners"] == [] and link.count("stop") == stops

    clock.time += 0.25
    began = time.monotonic()
    conductor.poll("solo")
    state = conductor.state()
    row = state["robots"][0]
    detail = "its agent answered the stop 14 s ago and still reports the same dance process (DANCING)"
    assert row["stop"]["result"] == "unconfirmed" and row["stop"]["detail"] == detail
    # not the text of a stop nobody answered: here an answer closes nothing
    assert row["stop"]["since"] == 100.0 and row["problems"] == [STOP_OPEN_AGAIN]
    assert STOP_OPEN_AGAIN.startswith("its stop is open again: its agent answered the stop but still reports")
    assert stop_entry(conductor)["result"] == "unconfirmed" and stop_entry(conductor)["latency_s"] is None
    banners = {banner["kind"]: banner for banner in state["show"]["banners"]}
    assert banners["stop_unconfirmed"]["robots"] == ["solo"]
    assert [event["text"] for event in state["log"] if "OPEN AGAIN" in event["text"]] == [
        f"solo: THE STOP IS OPEN AGAIN: {detail}; it is sent again until a status shows that process gone, and this"
        " robot gets no heartbeat until then"
    ]
    with pytest.raises(ConductorError, match="solo: its stop is open again"):
        conductor.arm()
    with pytest.raises(ConductorError, match=r"solo: its stop is open again.*\. The Check was not sent\."):
        conductor.check("solo")

    # the stop is sent again, at the pace of the loop, and the robot hears no heartbeat: its link-loss rule acts
    wait_until(lambda: link.count("stop") >= stops + 3)
    for _ in range(4):
        clock.time += 0.25
        conductor.poll("solo")
    assert link.count("heartbeat") == 58 and link.count("status") == 4
    # the agent answers every one of these stops, as it answered the first: that answer is what was contradicted
    assert conductor.state()["robots"][0]["stop"]["result"] == "unconfirmed"
    assert conductor.state()["robots"][0]["stop"]["detail"] == detail
    # one attempt per period (0.05 s here), however promptly each is answered
    assert link.count("stop") - stops <= (time.monotonic() - began) / 0.05 + 2

    # only a status without that dance process ends it
    link.answer = dict(DONE_STATUS)
    clock.time += 0.25
    conductor.poll("solo")
    entry = stop_entry(conductor)
    assert entry["result"] == "stopped" and entry["detail"] == "its agent reports no dance process (DONE)"
    assert conductor.state()["robots"][0]["stop"] is None and conductor.state()["show"]["banners"] == []
    conductor.poll("solo")
    assert link.count("heartbeat") == 59
    stops = link.count("stop")
    time.sleep(0.2)
    assert link.count("stop") <= stops + 1


def test_a_stop_that_is_opened_again_long_after_its_answer_is_sent_at_once(scripted):
    """The stop was answered and the robot's stop thread has nothing to do: it sleeps until it is woken. The
    status that opens the stop again must wake it, or no stop leaves until somebody presses STOP ALL."""
    clock = SetClock()
    conductor, link = scripted(DANCING_STATUS, now=clock.now)
    assert conductor.stop_all() == {"solo": "stopped"}
    # real time: many stop periods (0.05 s here), so the thread is past every wait that ends by itself
    time.sleep(0.5)
    stops = stops_sent(link)
    clock.time += 15.0
    conductor.poll("solo")
    assert conductor.state()["robots"][0]["problems"] == [STOP_OPEN_AGAIN]
    wait_until(lambda: stops_sent(link) >= stops + 2, timeout=2.0)
    # the console's own words (text mode, the state a program reads) promise no robot that stops by itself here
    (banner,) = conductor.state()["show"]["banners"]
    assert banner["kind"] == "stop_unconfirmed" and banner["robots"] == ["solo"]
    assert banner["text"].endswith(
        " Do not wait for that with solo: the agent answered the stop and still reported the dance process."
    )


def test_the_banner_of_open_stops_tells_the_reopened_ones_from_the_unanswered_ones(tmp_path):
    """One agent has not answered its stop, the other answered and still shows the dance process: only for the
    second is waiting for the heartbeat rule pointless, and the console says so of that robot alone."""
    clock = SetClock()
    raw = {
        "schema_version": 1,
        "name": "two",
        "robots": [{"name": "left", "agent": "127.0.0.1:1"}, {"name": "right", "agent": "127.0.0.1:2"}],
    }
    preset = parse_show_preset(raw, tmp_path / "two.json")
    links = {name: ScriptedLink({**DANCING_STATUS, "name": name}) for name in ("left", "right")}
    timing = ConductorTiming(stop_period=0.05, stop_timeout=0.2, stop_wait=0.5)
    conductor = ShowConductor(preset, links, now=clock.now, log_root=tmp_path / "log", timing=timing)
    try:
        conductor.start(by_hand=True)
        conductor.set_operator_attached(True)
        conductor.poll_all()
        links["left"].stop_error = AgentError("timed out")
        assert conductor.stop_all() == {"left": "unconfirmed", "right": "stopped"}
        clock.time += 15.0
        conductor.poll("right")
        wait_until(lambda: STOP_OPEN_AGAIN in conductor.state()["robots"][1]["problems"])
        state = conductor.state()
        (banner,) = [banner for banner in state["show"]["banners"] if banner["kind"] == "stop_unconfirmed"]
        assert banner["robots"] == ["left", "right"]
        assert banner["text"].startswith("THE STOP IS NOT CONFIRMED for left, right:")
        assert banner["text"].endswith(
            " Do not wait for that with right: the agent answered the stop and still reported the dance process."
        )
        assert state["robots"][0]["problems"][0] == STOP_NOT_CONFIRMED
    finally:
        conductor.close()


def test_a_stop_that_was_opened_again_ends_when_the_robot_shows_another_dance_process(scripted):
    """The process that outlived its stop is gone at last and the robot runs another one: started after it, by
    whoever controls the robot now. The stop of the first one has nothing left to end."""
    clock = SetClock()
    conductor, link = scripted(DANCING_STATUS, now=clock.now)
    assert conductor.stop_all() == {"solo": "stopped"}
    clock.time += 15.0
    conductor.poll("solo")
    assert conductor.state()["robots"][0]["problems"] == [STOP_OPEN_AGAIN]
    link.answer = {**DANCING_STATUS, "state": "PREPARING", "child": {"alive": True, "pid": 4002}}
    clock.time += 0.25
    conductor.poll("solo")
    entry = stop_entry(conductor)
    assert entry["result"] == "stopped" and entry["detail"] == "its agent reports another dance process (PREPARING)"
    assert conductor.state()["robots"][0]["stop"] is None
    # and nothing is held against that one
    for _ in range(80):
        clock.time += 0.25
        conductor.poll("solo")
    assert conductor.state()["robots"][0]["stop"] is None


def test_a_status_without_the_dance_process_bears_the_answered_stop_out_for_good(scripted):
    """The stop was answered and the next status shows no dance process: there is nothing left to watch. A dance
    process the robot shows later is a new one, not one that outlived the stop, even with the same number."""
    clock = SetClock()
    conductor, link = scripted(DANCING_STATUS, now=clock.now)
    assert conductor.stop_all() == {"solo": "stopped"}
    stops = stops_sent(link)
    clock.time += 1.0
    link.answer = dict(DONE_STATUS)
    conductor.poll("solo")
    link.answer = dict(DANCING_STATUS)
    for _ in range(80):
        clock.time += 0.25
        conductor.poll("solo")
    assert conductor.state()["robots"][0]["stop"] is None
    assert link.count("status") == 0 and link.count("stop") == stops


@pytest.mark.parametrize(
    "later",
    [
        # another process: started after the stop
        {**DANCING_STATUS, "child": {"alive": True, "pid": 4002}},
        # the same process, in a status that says this console does not control the robot any more: an agent
        # changes its controller only while it has no dance process, so the one of the stop has ended
        {**DANCING_STATUS, "controller": False},
    ],
    ids=["another process", "another controller"],
)
def test_only_the_dance_process_the_answer_showed_can_contradict_the_answer(scripted, later):
    clock = SetClock()
    conductor, link = scripted(DANCING_STATUS, now=clock.now)
    assert conductor.stop_all() == {"solo": "stopped"}
    stops = stops_sent(link)
    clock.time += 1.0
    link.answer = dict(later)
    conductor.poll("solo")
    # from here on even the first process's number contradicts nothing: the watch is over
    link.answer = dict(DANCING_STATUS)
    for _ in range(80):
        clock.time += 0.25
        conductor.poll("solo")
    row = conductor.state()["robots"][0]
    assert row["stop"] is None and conductor.state()["show"]["banners"] == []
    time.sleep(0.15)
    assert link.count("stop") == stops and link.count("status") == 0


def test_a_stop_answered_by_a_robot_without_a_dance_process_is_never_held_against_what_it_does_later(scripted):
    """The stop found the robot idle, so its answer said nothing of a process that ends. A dance process the
    robot shows afterwards was started after the stop."""
    clock = SetClock()
    conductor, link = scripted(READY_STATUS, now=clock.now)
    assert conductor.stop_all() == {"solo": "stopped"}
    stops = stops_sent(link)
    link.answer = dict(DANCING_STATUS)
    for _ in range(80):
        clock.time += 0.25
        conductor.poll("solo")
    assert conductor.state()["robots"][0]["stop"] is None and conductor.state()["show"]["banners"] == []
    time.sleep(0.15)
    assert link.count("stop") == stops and link.count("status") == 0 and link.count("heartbeat") == 81


def test_the_stop_of_one_console_is_not_held_against_the_show_another_console_runs_afterwards(stage, tmp_path):
    """Two consoles with the same key. B stops the idle robot, as an operator does before leaving. A then runs
    a show with it. B goes on watching: what it sees is a dance process long after its stop was answered, and
    it must not take that for its stop having failed and send stops into A's show."""
    show = stage({"solo": {"dance_time": 60.0}})
    agent = show.agents["solo"]
    b = show.new_conductor(log_root=tmp_path / "log_b")
    b.poll_all()
    assert b.state()["robots"][0]["controller"] is True
    assert b.stop_all() == {"solo": "stopped"}
    wait_until(lambda: len(agent.received(protocol.PATH_STOP)) == 2)
    assert agent.state == "IDLE"

    # A takes the robot and starts its show
    show.conductor.poll_all()
    show.to_countdown()
    stops = len(agent.received(protocol.PATH_STOP))
    for _ in range(4 * 30):
        show.clock.advance(0.25)
        show.conductor.poll_all()
        show.conductor.tick()
        b.poll_all()
        b.tick()
    time.sleep(0.2)
    assert agent.state == "DANCING" and len(agent.received(protocol.PATH_STOP)) == stops
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_RUNNING
    row = b.state()["robots"][0]
    assert row["stop"] is None and row["state"] == "DANCING" and row["controller"] is False
    assert b.state()["show"]["banners"] == []
    assert not any("OPEN AGAIN" in event["text"] for event in b.state()["log"])


@pytest.mark.parametrize(
    ("command_error", "reopened"),
    [
        (None, False),
        # no answer: the agent may have taken it, so a process may follow
        (AgentError("timed out"), False),
        # an answer nobody signed is no more than that
        (AgentError(unsigned_refusal_text(409), status=409), False),
        # refused by the agent itself: nothing started, and the process the robot still shows is the one that
        # was to stop
        (
            AgentError("The agent is DANCING; Prepare needs IDLE or DONE.", status=409, code="refused", verified=True),
            True,
        ),
    ],
    ids=["accepted", "no answer", "an unsigned refusal", "refused by the agent"],
)
def test_a_new_prepare_ends_the_watch_over_the_answered_stop_unless_the_agent_refused_it(
    scripted, command_error, reopened
):
    clock = SetClock()
    conductor, link = scripted(DANCING_STATUS, now=clock.now)
    assert conductor.stop_all() == {"solo": "stopped"}
    stops = stops_sent(link)
    clock.time += 1.0
    link.command_error = command_error
    if command_error is None:
        conductor.prepare("solo", confirmed=True)
    else:
        with pytest.raises(ConductorError):
            conductor.prepare("solo", confirmed=True)
    # whatever runs there now has the number of the process that was stopped
    link.answer = {**DANCING_STATUS, "state": "DANCING" if reopened else "PREPARING"}
    for _ in range(80):
        clock.time += 0.25
        conductor.poll("solo")
    assert (conductor.state()["robots"][0]["stop"] is not None) is reopened
    if reopened:
        wait_until(lambda: link.count("stop") >= stops + 2)
    else:
        time.sleep(0.15)
        assert link.count("stop") == stops


def test_an_older_status_does_not_contradict_a_stop_that_was_answered_after_it_was_asked(scripted):
    """A status that was asked for before the stop was answered says nothing about the time after it."""
    clock = SetClock()
    conductor, link = scripted(DANCING_STATUS, now=clock.now)
    assert conductor.stop_all() == {"solo": "stopped"}
    robot = conductor._robot("solo")
    with conductor._lock:
        loop = conductor._stop_loops["solo"]
        assert loop.watched == 4001
        conductor._hold_stop_answer_to_the_status(robot, DANCING_STATUS, loop.answered_order - 1, clock.time + 60.0)
        assert conductor._stop_loop_of("solo") is None
        conductor._hold_stop_answer_to_the_status(robot, DANCING_STATUS, loop.answered_order + 1, clock.time + 14.0)
        assert conductor._stop_loop_of("solo") is None
        conductor._hold_stop_answer_to_the_status(robot, DANCING_STATUS, loop.answered_order + 1, clock.time + 14.01)
        assert conductor._stop_loop_of("solo") is not None
    wait_until(lambda: link.count("stop") >= 2)


def test_a_stop_that_is_opened_again_starts_no_thread_either(scripted, thread_limit):
    clock = SetClock()
    conductor, link = scripted(DANCING_STATUS, now=clock.now)
    assert conductor.stop_all() == {"solo": "stopped"}
    stops = stops_sent(link)
    thread_limit.refuses = lambda name: True
    clock.time += 15.0
    conductor.poll("solo")
    assert conductor.state()["robots"][0]["problems"] == [STOP_OPEN_AGAIN]
    wait_until(lambda: link.count("stop") >= stops + 3)
    assert thread_limit.failed == []


# ---------------------------------------------------------------------- a console that did not run for a while


def run_show(show, seconds: float, step: float = 0.25) -> None:
    for _ in range(round(seconds / step)):
        show.clock.advance(step)
        show.conductor.poll_all()
        show.conductor.tick()


DANCES_ON = {"dance_time": 3600.0, "on_link_loss": protocol.ON_LINK_LOSS_CONTINUE}
"""A robot that dances on whatever its console does: what stops the show in these tests is the console's rule."""


def lost_after(show, round_of_the_console, limit: float = 60.0) -> float:
    """Repeat ``round_of_the_console`` until the show is stopped; returns the time from now to that stop on
    the console's clock [s]."""
    began = show.clock.now()
    while show.state()["show"]["stop"] is None:
        assert show.clock.now() - began < limit, "the show was not stopped"
        round_of_the_console()
    return show.state()["show"]["stop"]["time"] - began


def test_the_silence_of_a_console_that_did_not_run_makes_no_robot_a_lost_one(stage):
    """The operator PC is suspended for half a minute during the show (a closed lid, a stopped process). When
    it runs again, the robots have not been heard for longer than the silence limit, and a status round that
    was under way when it stopped has failed. None of that is a robot that does not answer: nothing was asked
    in all that time. A show whose robots dance on without the console must not be stopped for it."""
    show = stage({"left": dict(DANCES_ON), "right": dict(DANCES_ON)})
    conductor, right = show.conductor, show.agents["right"]
    assert conductor.timing.robot_silence_limit == 3.0 and conductor.timing.silence_step_limit == 0.5
    show.to_countdown()
    run_show(show, 12.0)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_RUNNING

    # the round that was under way: asked before the pause, failed
    right.refuse[protocol.PATH_HEARTBEAT] = (503, "lost with the connection")
    conductor.poll("right")
    del right.refuse[protocol.PATH_HEARTBEAT]
    assert show.row("right")["error"] is not None
    # no status round and no round of the rules for 30 s
    show.clock.advance(30.0)
    conductor.tick()
    conductor.tick()
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_RUNNING and state["show"]["stop"] is None
    assert not any("no answer for" in event["text"] for event in state["log"])
    for agent in show.agents.values():
        assert agent.state == "DANCING" and agent.received(protocol.PATH_STOP) == []
    # the rounds that follow are answered: the show goes on
    run_show(show, 5.0)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_RUNNING and right.state == "DANCING"
    assert [show.row(name)["show"]["lost"] for name in ("left", "right")] == [False, False]


def test_one_pause_of_three_seconds_leaves_a_healthy_show_running(stage):
    """A pause as long as the silence limit itself, and after it the rules run for a while before the first
    status round returns (the threads of a console that wakes up run in any order): the pause counts as one
    step of silence, the rounds after it as what they are, and the answer ends the count."""
    show = stage({"left": dict(DANCES_ON), "right": dict(DANCES_ON)})
    conductor = show.conductor
    show.to_countdown()
    run_show(show, 12.0)
    show.clock.advance(3.0)
    for _ in range(10):
        conductor.tick()
        show.clock.advance(0.05)
    assert conductor._robots["right"].silence == pytest.approx(0.5 + 9 * 0.05)
    assert show.state()["show"]["stop"] is None
    run_show(show, 5.0)
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_RUNNING and state["show"]["stop"] is None
    assert [show.row(name)["show"]["lost"] for name in ("left", "right")] == [False, False]
    assert [agent.state for agent in show.agents.values()] == ["DANCING", "DANCING"]
    assert conductor._robots["right"].silence == 0.0


def test_a_clock_that_goes_back_adds_nothing_to_the_silence_of_a_robot(scripted):
    """The console counts with a clock that does not go back; one that did all the same (a clock a test or an
    embedding program hands in) is a round of no time, not one as long as the step back."""
    clock = SetClock()
    conductor, _ = scripted(READY_STATUS, now=clock.now)
    robot = conductor._robots["solo"]
    conductor.tick()
    clock.time += 0.2
    conductor.tick()
    assert robot.silence == pytest.approx(0.2)
    clock.time -= 5.0
    conductor.tick()
    assert robot.silence == pytest.approx(0.2)
    clock.time += 0.1
    conductor.tick()
    assert robot.silence == pytest.approx(0.3)


def test_a_robot_that_went_away_during_a_pause_of_the_console_is_lost_by_the_silence_that_follows(stage):
    """The pause itself proves nothing, and neither does the first question that fails after it: the robot is
    lost when the console has been awake for the silence limit without hearing it, the pause counted as one
    step."""
    show = stage({"left": dict(DANCES_ON), "right": dict(DANCES_ON)}, timing=FAST)
    conductor, right = show.conductor, show.agents["right"]
    right.hang_time = 0.3
    show.to_countdown()
    run_show(show, 12.0)
    show.clock.advance(30.0)
    conductor.tick()
    right.go_silent()
    waited = lost_after(show, lambda: run_show(show, 0.25))
    # 0.5 s for the pause, and ten rounds of 0.25 s are still no more than the limit
    assert waited == pytest.approx(2.75)
    stop = show.state()["show"]["stop"]
    assert stop["cause"] == STOP_ROBOT_LOST and stop["text"] == "right does not answer"
    assert show.agents["left"].state == "DONE" and show.row("right")["show"]["lost"] is True


def test_a_robot_that_is_gone_is_called_lost_in_time_by_a_console_that_ran_all_the_while(stage):
    """A console that is awake counts every moment: a robot that is really gone is lost within the silence
    limit and one round."""
    show = stage({"left": {"dance_time": 120.0}, "right": {"dance_time": 120.0}}, timing=FAST)
    conductor, right = show.conductor, show.agents["right"]
    right.hang_time = 0.3
    show.to_countdown()
    run_show(show, 12.0)
    right.go_silent()
    waited = lost_after(show, lambda: run_show(show, 0.25))
    assert conductor.timing.robot_silence_limit < waited <= conductor.timing.robot_silence_limit + 0.25
    assert show.state()["show"]["stop"]["cause"] == STOP_ROBOT_LOST


def test_a_robot_nobody_asks_any_more_is_lost_by_its_silence(stage):
    """Status rounds that neither arrive nor fail (a thread of the console that is caught somewhere) leave the
    robot as unheard as rounds that fail: with the rules running in time, the silence is enough."""
    show = stage({"left": {"dance_time": 120.0}, "right": {"dance_time": 120.0}})
    conductor = show.conductor
    show.to_countdown()
    run_show(show, 12.0)
    for _ in range(6):
        show.clock.advance(0.5)
        conductor.poll("left")
        conductor.tick()
    assert show.state()["show"]["stop"] is None
    show.clock.advance(0.5)
    conductor.poll("left")
    conductor.tick()
    stop = show.state()["show"]["stop"]
    assert stop["cause"] == STOP_ROBOT_LOST and stop["text"] == "right does not answer"


def test_a_status_round_that_neither_returns_nor_fails_is_silence_also_after_an_old_pause(stage):
    """A pause of the console long ago, harmless then; much later the status rounds of one robot are caught
    (a name lookup that hangs outside every time limit) and never fail. No failed question is needed to call
    the robot lost, so nothing an old pause left behind can stand in the way."""
    show = stage({"left": dict(DANCES_ON), "right": dict(DANCES_ON)})
    conductor = show.conductor
    show.to_countdown()
    run_show(show, 12.0)
    show.clock.advance(2.0)
    conductor.tick()
    run_show(show, 20.0)
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_RUNNING

    def only_left_is_asked() -> None:
        show.clock.advance(0.5)
        conductor.poll("left")
        conductor.tick()

    assert lost_after(show, only_left_is_asked) == pytest.approx(3.5)
    stop = show.state()["show"]["stop"]
    assert stop["cause"] == STOP_ROBOT_LOST and stop["text"] == "right does not answer"


def test_a_console_that_stalls_again_and_again_still_finds_a_robot_that_is_gone(stage):
    """The console runs for a moment (two rounds of the rules 50 ms apart, a status round to each robot) and
    is stalled for 1.6 s, over and over, while one robot is gone. Each stall counts as one step of silence
    (0.5 s) and the moment between as what it is, so the robot is lost after six stalls, about 10 s; never
    later than ``robot_silence_limit / silence_step_limit + 1`` = 7 stalls, whatever is between them."""
    show = stage({"left": dict(DANCES_ON), "right": dict(DANCES_ON)}, timing=FAST)
    conductor, right = show.conductor, show.agents["right"]
    right.hang_time = 0.3
    show.to_countdown()
    run_show(show, 12.0)
    right.go_silent()

    def awake_for_a_moment_then_stalled() -> None:
        conductor.tick()
        show.clock.advance(0.05)
        conductor.tick()
        conductor.poll_all()
        show.clock.advance(1.6)

    waited = lost_after(show, awake_for_a_moment_then_stalled)
    # in the first round after the sixth stall
    assert waited == pytest.approx(6 * 1.65) and waited <= (3.0 / 0.5 + 1) * 1.65
    stop = show.state()["show"]["stop"]
    assert stop["cause"] == STOP_ROBOT_LOST and stop["text"] == "right does not answer"
    left = show.agents["left"]
    assert left.state == "DONE" and {stop.body["reason"] for stop in left.received(protocol.PATH_STOP)} == {
        STOP_ROBOT_LOST
    }


def test_a_console_whose_every_round_is_late_still_calls_a_silent_robot_lost(stage):
    """A PC so slow that the rules run every 2 s, with a status round between two of them: each round counts
    as one step, and the seventh passes the limit."""
    show = stage({"left": dict(DANCES_ON), "right": dict(DANCES_ON)}, timing=FAST)
    conductor, right = show.conductor, show.agents["right"]
    right.hang_time = 0.3
    show.to_countdown()
    run_show(show, 12.0)
    right.go_silent()

    def a_late_round() -> None:
        show.clock.advance(2.0)
        conductor.tick()
        conductor.poll_all()

    assert lost_after(show, a_late_round) == pytest.approx(7 * 2.0)
    assert show.state()["show"]["stop"]["cause"] == STOP_ROBOT_LOST


def test_a_robot_that_answers_every_status_round_is_never_lost_whatever_the_pauses_of_the_console(stage):
    """Pauses of every length, one after the other, with the rules running up to five times between two status
    rounds: as long as every status round is answered, the silence never comes near the limit."""
    long_dance = {**DANCES_ON, "dance_time": 1e6}
    show = stage({"left": dict(long_dance), "right": dict(long_dance)})
    conductor = show.conductor
    show.to_countdown()
    run_show(show, 12.0)
    random = Random(20261229)
    longest = 0.0
    for _ in range(300):
        rounds = random.randint(1, 5)
        stalled = random.randrange(rounds)
        for number in range(rounds):
            show.clock.advance(random.choice((0.6, 1.6, 3.0, 30.0, 300.0)) if number == stalled else 0.05)
            conductor.tick()
            longest = max(longest, *(robot.silence for robot in conductor._robots.values()))
        conductor.poll_all()
    conductor.tick()
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_RUNNING and state["show"]["stop"] is None
    assert not any("no answer for" in event["text"] for event in state["log"])
    assert [show.row(name)["show"]["lost"] for name in ("left", "right")] == [False, False]
    assert [agent.state for agent in show.agents.values()] == ["DANCING", "DANCING"]
    # one stall and four rounds of 50 ms at the most
    assert 0.5 <= longest <= 0.5 + 4 * 0.05 + 1e-9


def test_a_pause_of_the_console_does_not_end_an_arm_as_a_robot_that_does_not_answer(stage):
    """The same counting holds for an armed show. After a pause the agents have disarmed themselves (they
    heard no heartbeat), and that is what the console finds and says when it asks; it does not call a robot
    silent that it did not ask."""
    show = stage({"left": {}, "right": {}})
    conductor = show.conductor
    show.prepare_all()
    conductor.arm()
    run_show(show, 2.0)
    show.clock.advance(5.0)
    conductor.tick()
    assert show.state()["show"]["state"] == protocol.CONDUCTOR_ARMED
    run_show(show, 0.25)
    state = show.state()
    assert state["show"]["state"] == protocol.CONDUCTOR_READY
    assert [event["text"] for event in state["log"] if event["text"].startswith("no longer armed")] == [
        "no longer armed: left left the armed state (READY)"
    ]


def test_an_armed_robot_that_does_not_answer_a_console_that_is_awake_ends_the_arm(stage):
    show = stage({"left": {}, "right": {}}, timing=FAST)
    conductor, right = show.conductor, show.agents["right"]
    right.hang_time = 0.3
    show.prepare_all()
    conductor.arm()
    run_show(show, 2.0)
    right.go_silent()
    began = show.clock.now()
    while show.state()["show"]["state"] == protocol.CONDUCTOR_ARMED:
        assert show.clock.now() - began < 10.0
        run_show(show, 0.25)
    assert show.clock.now() - began == pytest.approx(conductor.timing.robot_silence_limit + 0.25)
    assert any(event["text"] == "no longer armed: right does not answer" for event in show.state()["log"])


def test_an_answer_that_a_later_one_overtook_still_ends_the_silence_of_its_robot(scripted):
    """Two status rounds that overlap (a command asks again right away): the answer to the earlier one arrives
    last and changes nothing in the row, and it is an answer all the same: the robot is there."""
    conductor, link = scripted(READY_STATUS)
    robot = conductor._robots["solo"]
    asked, gate = threading.Event(), threading.Event()
    plain = link.heartbeat

    def held(message):
        asked.set()
        assert gate.wait(5.0)
        return plain(message)

    link.heartbeat = held
    early = threading.Thread(target=conductor.poll, args=("solo",), daemon=True)
    early.start()
    assert asked.wait(5.0)
    link.heartbeat = plain
    conductor.poll("solo")
    conductor.tick()
    order = robot.status_order
    assert (robot.answered, robot.silence) == (False, 0.0)
    gate.set()
    early.join(5.0)
    assert not early.is_alive()
    assert robot.answered and robot.status_order == order


# ---------------------------------------------------------------------- answers only the agent signed


def test_an_answer_the_agent_did_not_sign_is_no_answer(stage):
    """A device on the path answers the status in the agent's place, with a body like the agent's own. The
    console takes nothing from it: the row shows no answer and says why."""
    show = stage({"solo": {}})
    agent = show.agents["solo"]
    made_up = json.loads(agent.sent[-1].body)
    assert made_up["state"] == "IDLE" and show.row("solo")["online"]
    for path in (protocol.PATH_HEARTBEAT, protocol.PATH_STATUS):
        agent.forge[path] = (200, {**made_up, "state": "READY"})
    show.run(show.timing.status_limit(True) + 0.5)
    row = show.row("solo")
    assert not row["online"] and row["state"] is None and NOT_THE_AGENTS_ANSWER in row["error"]
    assert any(NOT_THE_AGENTS_ANSWER in problem for problem in row["problems"])
    with pytest.raises(ConductorError):
        show.conductor.arm()
    agent.forge.clear()
    show.run(0.5)
    assert show.row("solo")["online"] and show.row("solo")["state"] == "IDLE" and show.row("solo")["error"] is None


def test_an_agent_that_signs_no_answer_is_shown_as_not_answering_with_the_reason(stage):
    """An agent of the version before answers were signed: every answer is a 200 without the MAC. The console
    neither commands it nor takes its word; the operator reads why."""
    show = stage({"solo": {}})
    agent = show.agents["solo"]
    agent.unsigned = True
    show.run(show.timing.status_limit(True) + 0.5)
    row = show.row("solo")
    assert not row["online"] and NOT_THE_AGENTS_ANSWER in row["error"]
    assert "from before agents signed their answers" in row["error"]
    with pytest.raises(ConductorError, match="no answer from its agent"):
        show.conductor.prepare("solo", confirmed=True)
    # a stop is still sent, and the agent still follows it; the console cannot know and says so
    assert show.conductor.stop_all() in ({"solo": "pending"}, {"solo": "unconfirmed"})
    wait_until(lambda: len(agent.received(protocol.PATH_STOP)) >= 2)
    assert {stop.status for stop in agent.received(protocol.PATH_STOP)} == {200}
    assert show.row("solo")["stop"]["result"] in ("pending", "unconfirmed")
    agent.unsigned = False
    wait_until(lambda: show.conductor.state()["robots"][0]["stop"] is None)


@pytest.mark.parametrize("device", ["forge", "replay"])
def test_a_status_a_device_made_up_or_recorded_does_not_pass_the_gos_second_look(stage, device):
    """Before a GO the console looks at every robot once more. A device that keeps one robot's ARMED status
    coming, made up or recorded with the agent's MACs, while the robot is no longer armed, must not get the
    others started."""
    show = stage({"left": {}, "right": {}})
    show.prepare_all()
    show.conductor.arm()
    show.conductor.poll_all()
    right = show.agents["right"]
    armed = [answer for answer in right.sent if answer.path == protocol.PATH_HEARTBEAT and answer.status == 200][-1]
    assert json.loads(armed.body)["state"] == "ARMED"
    if device == "forge":
        right.forge[protocol.PATH_HEARTBEAT] = (200, json.loads(armed.body))
    else:
        right.replay[protocol.PATH_HEARTBEAT] = armed
    right.restart()  # the robot is idle now; nothing of that reaches the console
    # no round of the rules: this is about what the GO itself checks
    show.clock.advance(show.timing.status_limit(True) + 0.5)
    show.conductor.poll_all()
    assert NOT_THE_AGENTS_ANSWER in show.row("right")["error"]
    with pytest.raises(ConductorError, match=r"GO refused: .*right is not armed \(no answer\)"):
        show.conductor.go()
    for agent in show.agents.values():
        assert agent.received(protocol.PATH_GO) == []


@pytest.mark.parametrize("device", ["forge", "replay"])
def test_a_status_a_device_made_up_or_recorded_does_not_confirm_a_stop(stage, device):
    """The stop does not arrive, and the device shows the console "no dance process": made up, or the agent's
    own status of before the dance with its MAC. The stop stays unconfirmed until the agent itself says so in
    answer to the question the console asked."""
    show = stage({"solo": {"dance_time": 600.0, "on_link_loss": "continue"}}, timing=FAST, attach=False)
    agent = show.agents["solo"]
    idle = [answer for answer in agent.sent if answer.path == protocol.PATH_STATUS and answer.status == 200][-1]
    assert json.loads(idle.body)["state"] == "IDLE" and set(idle.headers) == {"X-Show-Answer-Mac", "X-Show-Protocol"}
    show.conductor.set_operator_attached(True)
    show.to_countdown()
    show.run(11.0)
    assert agent.state == "DANCING"

    agent.hold[protocol.PATH_STOP] = 0.05
    if device == "forge":
        agent.forge[protocol.PATH_STATUS] = (200, json.loads(idle.body))
    else:
        agent.replay[protocol.PATH_STATUS] = idle
    assert show.conductor.stop_all() in ({"solo": "pending"}, {"solo": "unconfirmed"})
    for _ in range(8):
        show.clock.advance(0.25)
        show.conductor.poll("solo")
    row = show.row("solo")
    assert row["stop"]["result"] in ("pending", "unconfirmed") and STOP_NOT_CONFIRMED in row["problems"]
    assert NOT_THE_AGENTS_ANSWER in row["error"] and agent.state == "DANCING"
    assert len(agent.received(protocol.PATH_STATUS)) >= 8

    # the device gives way: the agent's own status still shows the dance, so nothing is confirmed by it either
    agent.forge.clear()
    agent.replay.clear()
    show.clock.advance(0.25)
    show.conductor.poll("solo")
    assert show.row("solo")["state"] == "DANCING" and show.row("solo")["stop"] is not None
    del agent.hold[protocol.PATH_STOP]
    wait_until(lambda: show.conductor.state()["robots"][0]["stop"] is None)
    assert agent.state == "DONE"


def test_a_refusal_nobody_signed_takes_neither_session_nor_challenge_from_the_console(stage):
    """A device answers heartbeats with "unknown session" and a challenge of its own. Taken at its word, the
    console would drop its session and sign the next request with the device's text. It is a failure of that
    one request and nothing more."""
    show = stage({"solo": {}})
    agent = show.agents["solo"]
    show.run(1.0)
    sessions = len(agent.received(protocol.PATH_SESSION))
    planted = "0123456789abcdef0123456789abcdef"
    agent.forge[protocol.PATH_HEARTBEAT] = (409, {"error": "unknown_session", "challenge": planted})
    show.run(0.75)
    row = show.row("solo")
    assert row["error"] is not None and NOT_THE_AGENTS_ANSWER not in row["error"]
    agent.forge[protocol.PATH_HEARTBEAT] = (409, {"error": "stale", "message": "x", "challenge": planted})
    show.run(0.75)
    agent.forge.clear()
    show.run(0.5)
    assert len(agent.received(protocol.PATH_SESSION)) == sessions
    beats = agent.received(protocol.PATH_HEARTBEAT)
    assert [beat.status for beat in beats[-2:]] == [200, 200]
    assert all(beat.body.get("challenge") != planted for beat in beats)


def test_what_a_device_answers_to_a_command_in_the_agents_place_is_no_refusal_of_the_agent(stage):
    """A device answers the Check with a status of its own and a sentence. The agent's refusal would mean "not
    carried out"; of this answer nobody knows who gave it, so the operator reads what is known: no answer of
    the agent, and none of the device's words."""
    show = stage({"solo": {}})
    conductor, agent = show.conductor, show.agents["solo"]
    agent.refuse[protocol.PATH_CHECK] = (503, "the robot is busy, try again later")
    with pytest.raises(ConductorError) as said:
        conductor.check("solo")
    assert str(said.value) == (
        f"solo: no answer; it may still be carried out within 2 s ({unsigned_refusal_text(503)})."
    )
    assert "busy" not in str(said.value)
    del agent.refuse[protocol.PATH_CHECK]
    # the agent's own refusal is its word, and the command was not carried out
    agent.fail[protocol.PATH_CHECK] = (409, "The robot's brakes are on.")
    with pytest.raises(ConductorError) as said:
        conductor.check("solo")
    assert str(said.value) == "solo: The robot's brakes are on."
    # a command without a challenge cannot be carried out later
    show.prepare_all()
    conductor.arm()
    agent.refuse[protocol.PATH_DISARM] = (502, "bad gateway")
    with pytest.raises(ConductorError) as said:
        conductor._send_command(conductor._robot("solo"), protocol.PATH_DISARM, {})
    assert str(said.value) == f"solo: no answer from its agent ({unsigned_refusal_text(502)})."


def test_the_stop_log_calls_only_the_agents_own_refusal_a_refusal(scripted):
    conductor, link = scripted(DANCING_STATUS)
    link.stop_error = AgentError(unsigned_refusal_text(403), status=403)
    assert conductor.stop_all() == {"solo": "unconfirmed"}
    log = [event["text"] for event in conductor.state()["log"]]
    assert (
        f"solo: NO ANSWER TO THE STOP YET ({unsigned_refusal_text(403)}); it is sent again until it is confirmed,"
        " and this robot gets no heartbeat until then"
    ) in log
    assert not any("REFUSED" in line for line in log)


# ---------------------------------------------------------------------- the heartbeats' challenge chain


def test_a_heartbeat_carries_the_newest_challenge_and_nothing_is_asked_for_it(stage):
    show = stage({"solo": {}})
    agent = show.agents["solo"]
    show.run(5.0)
    beats = agent.received(protocol.PATH_HEARTBEAT)
    assert len(beats) == 21 and {beat.status for beat in beats} == {200}
    assert agent.received(protocol.PATH_STATUS) == []
    given = [json.loads(answer.body)["challenge"] for answer in agent.sent]
    carried = [beat.body["challenge"] for beat in beats]
    assert all(len(challenge) == 32 for challenge in carried) and len(set(carried)) >= 9
    # each one is the challenge of the newest answer before it
    answers = [answer for answer in agent.sent if answer.path in (protocol.PATH_HEARTBEAT, protocol.PATH_SESSION)]
    assert carried == [json.loads(answer.body)["challenge"] for answer in answers[-22:-1]]
    assert set(carried) <= set(given)
    assert agent.heartbeat_age() == 0.0


def test_a_heartbeat_with_an_old_challenge_is_one_refused_request_and_the_next_one_counts(stage):
    """The console heard nothing for three seconds (here: it sent nothing). Its next heartbeat carries the
    challenge it has, the agent calls it stale, and that refusal is all it takes: no status question in
    between, no second request in the same round, no new session. The refusal is the agent's signed answer
    and carries its status, so the robot's row shows an agent that answers."""
    show = stage({"solo": {}})
    agent = show.agents["solo"]
    show.run(1.0)
    show.clock.advance(3.0)
    before = len(agent.requests)
    show.conductor.poll("solo")
    assert [(request.path, request.status) for request in agent.requests[before:]] == [("/heartbeat", 409)]
    row = show.row("solo")
    assert row["error"] is None and row["online"] and row["state"] == "IDLE" and row["status_age"] == 0.0
    # the agent dates it: a sign of life up to the moment its challenge ran out, a second ago
    assert agent.heartbeat_age() == pytest.approx(1.0, abs=0.26)
    show.clock.advance(0.25)
    show.conductor.poll("solo")
    assert [(request.path, request.status) for request in agent.requests[before:]] == [
        ("/heartbeat", 409),
        ("/heartbeat", 200),
    ]
    assert agent.heartbeat_age() == 0.0 and show.row("solo")["error"] is None and show.row("solo")["online"]


def test_the_chain_starts_again_with_the_session_of_an_agent_that_was_started_again(stage):
    show = stage({"solo": {}})
    agent = show.agents["solo"]
    show.run(1.0)
    agent.restart()
    before = len(agent.requests)
    show.run(0.75)
    seen = [(request.path, request.status) for request in agent.requests[before:]]
    # the old session is unknown; the new one is asked for with the challenge the refusal of the first try gave
    assert seen[0] == ("/heartbeat", 409) and seen[-1] == ("/heartbeat", 200)
    assert ("/session", 200) in seen and ("/status", 200) not in seen
    assert agent.heartbeat_age() == 0.0


def test_the_conductor_needs_a_link_for_every_robot(stage):
    show = stage({"left": {}, "right": {}})
    with pytest.raises(ValueError, match=r"no agent link for the robots \['right'\]"):
        ShowConductor(show.preset, {"left": None})


def test_the_console_needs_the_standard_library_only():
    """The operator PC has Python and nothing else: neither NumPy nor the robot SDK may be needed."""
    code = (
        "import sys\n"
        # what the start of this Python loads by itself (a sitecustomize of the installation) is not the console's
        "at_start = set(sys.modules)\n"
        f"sys.path.insert(0, {str(DEPLOY_DIR)!r})\n"
        "sys.modules['numpy'] = None\n"
        "sys.modules['rby1_sdk'] = None\n"
        "import show_console\n"
        "import rby1_reach_runtime.show_conductor\n"
        "stdlib = set(sys.stdlib_module_names) | {'show_console', 'rby1_reach_runtime'}\n"
        "loaded = {name for name, module in sys.modules.items() if module and name not in at_start}\n"
        "foreign = sorted({name.split('.')[0] for name in loaded} - stdlib)\n"
        "foreign = [name for name in foreign if not name.startswith('_')]\n"
        "print(foreign)\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"
