# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The show's wire protocol: the key file, the signature of a request, sessions, counters, the controller rule.

An agent follows a request only when it is signed with the shared key for this robot, is new and, where it can
make the robot move, was signed a moment ago; these tests pin what "signed", "for this robot", "new" and "a moment
ago" mean, who is the controller, that a stop gets through where other requests do not, that a heartbeat counts
only while its console hears the agent, that an answer is the agent's own answer to the request it was given
to (of a clock exchange and of every signed request, a status question included), and that the two sides tell
each other which version of the protocol they speak.
"""

import hashlib
import hmac
import json
import math
import os
import random
import subprocess
import sys
import threading
from contextlib import nullcontext
from pathlib import Path

import pytest

from rby1_reach_runtime import show_protocol as protocol
from rby1_reach_runtime.show_protocol import (
    BadMacError,
    ChallengeCache,
    ChallengeIssuer,
    KeyFileError,
    MalformedAnswerError,
    MalformedRequestError,
    NoSessionError,
    NotControllerError,
    ProtocolError,
    ProtocolVersionError,
    ReplayError,
    RequestSigner,
    RequestVerifier,
    StaleChallengeError,
    TimeMacError,
    UnknownSessionError,
)

DEPLOY_DIR = Path(__file__).resolve().parents[1]
KEY = bytes(range(32))
OTHER_KEY = bytes(range(1, 33))
AGENT = "left"
"""Name of the robot whose agent the tests play, and for which their console signs."""
OTHER_AGENT = "right"


class ManualClock:
    """A clock the test sets."""

    def __init__(self, time: float = 1000.0):
        self.time = time

    def now(self) -> float:
        return self.time


def open_session(verifier: RequestVerifier, signer: RequestSigner, *, agent_idle: bool = True):
    """Open a session as a console does: the signed request, then the agent's answer."""
    headers, body = signer.session_request(verifier.challenge())
    verified = verifier.open_session("POST", protocol.PATH_SESSION, headers, body, agent_idle=agent_idle)
    signer.adopt({protocol.FIELD_SESSION: verified.session, protocol.FIELD_CONTROLLER: verified.controller})
    return verified


def heartbeat(verifier: RequestVerifier, signer: RequestSigner, challenge: str | None = None):
    """A heartbeat as a console sends it: with the newest challenge it holds, by default the agent's newest."""
    body = protocol.encode_body({protocol.FIELD_CHALLENGE: challenge or verifier.challenge()})
    return verifier.verify("POST", protocol.PATH_HEARTBEAT, signer.headers("POST", protocol.PATH_HEARTBEAT, body), body)


def command_body(verifier: RequestVerifier, message: dict | None = None) -> bytes:
    """Body of a start command as a console sends it: the message with the agent's newest challenge."""
    return protocol.encode_body({**(message or {}), protocol.FIELD_CHALLENGE: verifier.challenge()})


@pytest.fixture()
def clock():
    return ManualClock()


@pytest.fixture()
def verifier(clock):
    return RequestVerifier(KEY, now=clock.now, agent=AGENT)


@pytest.fixture()
def signer(verifier):
    signer = RequestSigner(KEY, agent=AGENT)
    open_session(verifier, signer)
    return signer


def test_the_constants_are_those_of_the_design():
    assert (protocol.AGENT_PORT, protocol.CONSOLE_PORT) == (8770, 8760)
    assert protocol.HEARTBEAT_PERIOD == 0.25
    assert protocol.CONTROLLER_TIMEOUT == 5.0
    assert protocol.PRE_START_SILENCE_LIMIT == 1.0
    assert protocol.LINK_LOSS_TIMEOUT_DEFAULT == 2.0
    assert protocol.ARM_LIFETIME == 60.0
    assert protocol.READY_TIMEOUT_DEFAULT == 300.0
    assert (protocol.LEAD_TIME_MIN, protocol.LEAD_TIME_DEFAULT, protocol.LEAD_TIME_MAX) == (5.0, 10.0, 15.0)
    assert (protocol.GO_WINDOW_MIN, protocol.GO_WINDOW_MAX) == (3.0, 20.0)
    assert protocol.MAX_CLOCK_UNCERTAINTY_DEFAULT == 0.010
    assert (protocol.CLOCK_EXCHANGES, protocol.CLOCK_MIN_VALID) == (16, 8)
    assert (protocol.CHALLENGE_PERIOD, protocol.CHALLENGE_LIFETIME, protocol.CHALLENGE_REFRESH) == (0.25, 2.0, 1.0)
    assert protocol.CHALLENGE_PATHS == ("/session", "/check", "/prepare", "/arm", "/go")
    assert (protocol.HEADER_ANSWER_MAC, protocol.HEADER_PROTOCOL) == ("X-Show-Answer-Mac", "X-Show-Protocol")
    assert protocol.PROTOCOL_VERSION == 1
    assert (protocol.FIELD_CHALLENGE, protocol.FIELD_MAC, protocol.QUERY_TIME_NONCE) == ("challenge", "mac", "n")
    assert (protocol.FIELD_STATUS, protocol.FIELD_PROTOCOL) == ("status", "protocol")
    assert (protocol.ERROR_STALE, protocol.ERROR_PROTOCOL) == ("stale", "protocol")
    assert ProtocolVersionError.status == 426
    assert (protocol.STOP_REPORT_AFTER, protocol.STOP_KILL_AFTER) == (8.0, 12.0)
    assert protocol.AGENT_STATES == (
        "IDLE",
        "CHECKING",
        "PREPARING",
        "READY",
        "ARMED",
        "COUNTDOWN",
        "DANCING",
        "DONE",
    )
    assert protocol.AGENT_FREE_STATES == ("IDLE", "DONE")
    assert protocol.CONDUCTOR_STATES == ("SETUP", "READY", "ARMED", "COUNTDOWN", "RUNNING", "FINISHED")
    assert protocol.STOP_CAUSES == ("operator_stop", "link_loss", "disarm_timeout", "agent_exit")
    assert (protocol.HEADER_MAC, protocol.HEADER_SESSION, protocol.HEADER_COUNTER) == (
        "X-Show-Mac",
        "X-Show-Session",
        "X-Show-Counter",
    )


def test_the_show_modules_need_the_standard_library_only():
    """The console runs on an operator PC that has neither NumPy nor the robot SDK."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); before = set(sys.modules);"
        "import rby1_reach_runtime.show_protocol, rby1_reach_runtime.show_clock;"
        "import rby1_reach_runtime.show_http, rby1_reach_runtime.show_preset;"
        "loaded = {name.partition('.')[0] for name in set(sys.modules) - before};"
        "print(sorted(loaded - set(sys.stdlib_module_names) - {'rby1_reach_runtime'}))"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(DEPLOY_DIR)], capture_output=True, text=True, timeout=60, check=True
    )
    assert result.stdout.strip() == "[]"


# --- key file -------------------------------------------------------------------------------------------------------


def test_a_written_key_file_holds_32_random_bytes_and_loads(tmp_path):
    path = protocol.write_key_file(tmp_path / "show.key")
    text = path.read_text()
    assert len(text.strip()) == 64
    key = protocol.load_key(path)
    assert key == bytes.fromhex(text.strip()) and len(key) == 32
    assert protocol.load_key(protocol.write_key_file(tmp_path / "other.key")) != key
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600


def test_an_existing_key_file_is_never_replaced(tmp_path):
    path = protocol.write_key_file(tmp_path / "show.key")
    before = path.read_text()
    with pytest.raises(KeyFileError, match="exists already"):
        protocol.write_key_file(path)
    assert path.read_text() == before


@pytest.mark.parametrize(
    "text",
    [
        "",
        "00" * 31,  # short
        "0123456789abcdef" * 4 + "00",  # long
        "0123456789abcdef" * 3 + "0123456789abcdeg",  # not hexadecimal
        "0123456789abcdef" * 3 + "0123456789abcde ",  # a space inside the digits shortens the key
        "ab" * 32,  # one byte repeated: a placeholder, not a random key
        "0x" + "0123456789abcdef" * 4,
    ],
)
def test_a_short_or_malformed_key_is_refused_and_the_refusal_names_the_file(tmp_path, text):
    path = tmp_path / "show.key"
    path.write_text(text)
    with pytest.raises(KeyFileError, match="show.key"):
        protocol.load_key(path)


def test_a_key_file_may_end_with_a_newline_and_use_capitals(tmp_path):
    path = tmp_path / "show.key"
    path.write_text(KEY.hex().upper() + "\r\n")
    assert protocol.load_key(path) == KEY


def test_a_missing_key_file_is_a_key_file_error(tmp_path):
    with pytest.raises(KeyFileError, match="cannot be read"):
        protocol.load_key(tmp_path / "none.key")


def test_signer_and_verifier_refuse_a_key_of_another_length():
    with pytest.raises(ValueError):
        RequestSigner(b"short", agent=AGENT)
    with pytest.raises(ValueError):
        RequestVerifier(b"short", agent=AGENT)


# --- canonical string and MAC ---------------------------------------------------------------------------------------


def test_the_mac_is_hmac_sha256_over_method_path_agent_session_counter_body_digest_and_version():
    body = b'{"show_id":"a"}'
    canonical = protocol.canonical_string("post", "/arm", AGENT, "abc", 7, body)
    assert canonical == "\n".join(["POST", "/arm", "left", "abc", "7", hashlib.sha256(body).hexdigest(), "1"])
    assert (
        protocol.sign(KEY, "POST", "/arm", AGENT, "abc", 7, body)
        == hmac.new(KEY, canonical.encode(), hashlib.sha256).hexdigest()
    )
    assert protocol.body_digest(b"") == hashlib.sha256(b"").hexdigest()
    # the version is the one the request states, whoever signs: another one is another text and another MAC
    for version in (0, 2, 123456789):
        other = protocol.canonical_string("POST", "/arm", AGENT, "abc", 7, body, version=version)
        assert other == canonical[: -len("1")] + str(version)
        assert (
            protocol.sign(KEY, "POST", "/arm", AGENT, "abc", 7, body, version=version)
            == hmac.new(KEY, other.encode(), hashlib.sha256).hexdigest()
        )


def test_a_session_request_uses_the_session_dash_and_the_counter_zero():
    signer = RequestSigner(KEY, agent=AGENT)
    headers, body = signer.session_request()
    assert headers[protocol.HEADER_SESSION] == "-" and headers[protocol.HEADER_COUNTER] == "0"
    assert set(json.loads(body)) == {"console_nonce"}
    assert headers[protocol.HEADER_MAC] == protocol.sign(KEY, "POST", "/session", AGENT, "-", 0, body)
    headers, body = signer.session_request("c" * 32)
    assert json.loads(body)["challenge"] == "c" * 32 and set(json.loads(body)) == {"console_nonce", "challenge"}
    assert headers[protocol.HEADER_MAC] == protocol.sign(KEY, "POST", "/session", AGENT, "-", 0, body)


def test_a_signed_request_is_verified_and_the_counter_grows_by_one(verifier, signer):
    body = command_body(verifier, {"show_id": "s1"})
    first = signer.headers("POST", protocol.PATH_ARM, body)
    second = signer.headers("GET", protocol.PATH_STATUS)
    assert (first[protocol.HEADER_COUNTER], second[protocol.HEADER_COUNTER]) == ("1", "2")
    verified = verifier.verify("POST", protocol.PATH_ARM, first, body)
    assert (verified.session, verified.controller, verified.counter) == (signer.session, True, 1)
    assert verifier.verify("GET", protocol.PATH_STATUS, second).counter == 2


def test_header_names_are_matched_whatever_their_case(verifier, signer):
    headers = {name.lower(): value for name, value in signer.headers("GET", protocol.PATH_STATUS).items()}
    assert verifier.verify("GET", protocol.PATH_STATUS, headers).counter == 1


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(body=r["body"] + b" "),
        lambda r: r.update(body=b""),
        lambda r: r.update(path="/go"),
        lambda r: r.update(path="/arm?x=1"),
        lambda r: r.update(method="GET"),
        lambda r: r["headers"].update({protocol.HEADER_COUNTER: "2"}),
        lambda r: r["headers"].update({protocol.HEADER_COUNTER: "01"}),
        lambda r: r["headers"].update({protocol.HEADER_COUNTER: "+1"}),
        lambda r: r["headers"].update({protocol.HEADER_COUNTER: "1" * 30}),
        lambda r: r["headers"].update({protocol.HEADER_SESSION: "0" * 32}),
        lambda r: r["headers"].update({protocol.HEADER_SESSION: "-"}),
        lambda r: r["headers"].update({protocol.HEADER_MAC: "0" * 64}),
        lambda r: r["headers"].update({protocol.HEADER_MAC: r["headers"][protocol.HEADER_MAC].upper()}),
        lambda r: r["headers"].update({protocol.HEADER_MAC: r["headers"][protocol.HEADER_MAC][:-1]}),
        lambda r: r["headers"].update({protocol.HEADER_MAC: "é" * 64}),
        lambda r: r["headers"].pop(protocol.HEADER_MAC),
        lambda r: r["headers"].pop(protocol.HEADER_SESSION),
        lambda r: r["headers"].pop(protocol.HEADER_COUNTER),
    ],
)
def test_a_request_changed_after_signing_is_refused_with_401(verifier, signer, change):
    body = command_body(verifier, {"show_id": "s1"})
    request = {"method": "POST", "path": protocol.PATH_ARM, "headers": signer.headers("POST", "/arm", body)}
    request["body"] = body
    change(request)
    with pytest.raises(BadMacError) as refusal:
        verifier.verify(request["method"], request["path"], request["headers"], request["body"])
    assert refusal.value.status == 401 and refusal.value.reply()["error"] == "bad_mac"
    # the refused request used up nothing: the request as it was signed still passes
    assert verifier.verify("POST", "/arm", signer.headers("POST", "/arm", body), body).counter == 2


def test_a_request_signed_with_another_key_is_refused_with_401(verifier, signer):
    forger = RequestSigner(OTHER_KEY, agent=AGENT)
    forger.adopt({"session": signer.session})
    with pytest.raises(BadMacError):
        verifier.verify("POST", "/stop", forger.headers("POST", "/stop"))
    with pytest.raises(BadMacError):
        verifier.verify_stop("POST", "/stop", *forger.stop_request())
    headers, body = forger.session_request()
    with pytest.raises(BadMacError):
        verifier.open_session("POST", "/session", headers, body, agent_idle=True)
    assert verifier.session_count() == 1


def test_a_wrong_mac_is_401_also_for_a_session_nobody_knows(verifier):
    """Somebody without the key must not learn which sessions exist."""
    forger = RequestSigner(OTHER_KEY, agent=AGENT)
    forger.adopt({"session": "f" * 32})
    with pytest.raises(BadMacError):
        verifier.verify("GET", "/status", forger.headers("GET", "/status"))


# --- the robot a request is for -------------------------------------------------------------------------------------


@pytest.fixture()
def other_verifier(clock):
    """The agent of another robot of the same show: the same key, another name."""
    return RequestVerifier(KEY, now=clock.now, agent=OTHER_AGENT)


def test_a_session_request_for_one_robot_opens_no_session_at_another(verifier, other_verifier):
    """All robots hold one key: without the name, a device on the path could hand LEFT's console to RIGHT."""
    signer = RequestSigner(KEY, agent=AGENT)
    assert (signer.agent, verifier.agent, other_verifier.agent) == ("left", "left", "right")
    headers, body = signer.session_request(other_verifier.challenge())
    with pytest.raises(BadMacError) as refusal:
        other_verifier.open_session("POST", "/session", headers, body, agent_idle=True)
    assert refusal.value.status == 401 and other_verifier.session_count() == 0
    headers, body = signer.session_request(verifier.challenge())
    assert verifier.open_session("POST", "/session", headers, body, agent_idle=True).controller


def test_a_command_for_one_robot_is_refused_by_another_that_knows_the_session(clock):
    """The cross-wired show: the operator confirms LEFT and holds Prepare, and RIGHT must not carry it out.

    The sessions cannot be told apart by their ids alone, so this other agent is made to know the very session
    id the console uses; only the name in the signed text is left to refuse the request.
    """
    left = RequestVerifier(KEY, now=clock.now, agent=AGENT)
    right = RequestVerifier(KEY, now=clock.now, agent=OTHER_AGENT)
    console_for_left = RequestSigner(KEY, agent=AGENT)
    console_for_right = RequestSigner(KEY, agent=OTHER_AGENT)
    open_session(left, console_for_left)
    open_session(right, console_for_right)
    console_for_left.adopt({"session": console_for_right.session})
    for path in (protocol.PATH_CHECK, protocol.PATH_PREPARE, protocol.PATH_ARM, protocol.PATH_GO):
        body = command_body(right, {"confirmed": True})
        with pytest.raises(BadMacError):
            right.verify("POST", path, console_for_left.headers("POST", path, body), body, controller_only=True)
    with pytest.raises(BadMacError):
        right.verify("POST", "/heartbeat", console_for_left.headers("POST", "/heartbeat"))
    with pytest.raises(BadMacError):
        right.verify("GET", "/status", console_for_left.headers("GET", "/status"))
    # nothing of it used up a counter: the console of that robot goes on with its next one
    body = command_body(right)
    assert right.verify("POST", "/prepare", console_for_right.headers("POST", "/prepare", body), body).counter == 1


def test_a_stop_recorded_on_the_way_to_one_robot_does_not_stop_another(verifier, other_verifier):
    """Each stop is new to every agent that has not seen it; the name is what keeps it from the other robots."""
    console_for_left = RequestSigner(KEY, agent=AGENT)
    headers, body = console_for_left.stop_request({"reason": "rehearsal"})
    with pytest.raises(BadMacError) as refusal:
        other_verifier.verify_stop("POST", "/stop", headers, body)
    assert refusal.value.status == 401
    open_session(verifier, console_for_left)
    in_session_body = protocol.encode_body({"nonce": protocol.new_nonce()})
    in_session = console_for_left.headers("POST", "/stop", in_session_body)
    with pytest.raises(BadMacError):
        other_verifier.verify_stop("POST", "/stop", in_session, in_session_body)
    # the robot it was signed for follows both
    assert verifier.verify_stop("POST", "/stop", headers, body).session is None
    assert verifier.verify_stop("POST", "/stop", in_session, in_session_body).session == console_for_left.session


def test_a_console_that_names_the_robot_differently_cannot_stop_it(verifier):
    """The price of the name in the signed text, which the console has to tell its operator."""
    headers, body = RequestSigner(KEY, agent="Left").stop_request()
    with pytest.raises(BadMacError):
        verifier.verify_stop("POST", "/stop", headers, body)


@pytest.mark.parametrize("name", ["", "left\nright", "left\n", "a b", "-left", "x" * 65, None, 7, b"left"])
def test_a_name_that_cannot_stand_in_a_signed_text_is_refused(name):
    with pytest.raises(ValueError):
        RequestSigner(KEY, agent=name)
    with pytest.raises(ValueError):
        RequestVerifier(KEY, agent=name)
    with pytest.raises(ValueError):
        protocol.check_agent_name(name)


def test_the_names_a_preset_takes_can_be_signed_for(clock):
    for name in ("left", "robot_2", "stage.left-1", "왼쪽", "x" * 64):
        verifier = RequestVerifier(KEY, now=clock.now, agent=name)
        assert open_session(verifier, RequestSigner(KEY, agent=name)).controller


def test_signer_and_verifier_take_the_name_by_keyword_only():
    """A name passed by position would be taken for the clock of a verifier."""
    with pytest.raises(TypeError):
        RequestSigner(KEY)
    with pytest.raises(TypeError):
        RequestSigner(KEY, AGENT)
    with pytest.raises(TypeError):
        RequestVerifier(KEY)


# --- replay, counter, unknown session -------------------------------------------------------------------------------


def test_a_request_sent_twice_is_refused_with_409(verifier, signer):
    body = command_body(verifier)
    headers = signer.headers("POST", protocol.PATH_PREPARE, body)
    verifier.verify("POST", protocol.PATH_PREPARE, headers, body)
    with pytest.raises(ReplayError) as refusal:
        verifier.verify("POST", protocol.PATH_PREPARE, headers, body)
    assert refusal.value.status == 409 and refusal.value.reply()["error"] == "replay"


def test_a_request_that_arrives_after_a_later_one_is_refused(verifier, signer):
    first = signer.headers("GET", "/status")
    second = signer.headers("GET", "/status")
    verifier.verify("GET", "/status", second)
    with pytest.raises(ReplayError):
        verifier.verify("GET", "/status", first)
    assert verifier.verify("GET", "/status", signer.headers("GET", "/status")).counter == 3


def test_a_restarted_agent_knows_no_old_session(signer, clock):
    restarted = RequestVerifier(KEY, now=clock.now, agent=AGENT)
    with pytest.raises(UnknownSessionError) as refusal:
        restarted.verify("GET", "/status", signer.headers("GET", "/status"))
    assert refusal.value.status == 409 and refusal.value.reply()["error"] == "unknown_session"
    assert isinstance(refusal.value, ReplayError)
    # the console's remedy: forget the session and open a new one
    signer.forget()
    assert signer.session is None
    assert open_session(restarted, signer).controller
    assert restarted.verify("GET", "/status", signer.headers("GET", "/status")).counter == 1


def test_a_request_of_a_session_cannot_be_signed_with_the_sessionless_id(verifier, signer):
    headers = {
        protocol.HEADER_PROTOCOL: "1",
        protocol.HEADER_SESSION: "-",
        protocol.HEADER_COUNTER: "5",
        protocol.HEADER_MAC: protocol.sign(KEY, "POST", "/go", AGENT, "-", 5, b"{}"),
    }
    with pytest.raises(UnknownSessionError):
        verifier.verify("POST", "/go", headers, b"{}")


def test_a_recorded_session_request_cannot_open_a_second_session(verifier):
    headers, body = RequestSigner(KEY, agent=AGENT).session_request(verifier.challenge())
    verifier.open_session("POST", "/session", headers, body, agent_idle=True)
    with pytest.raises(ReplayError):
        verifier.open_session("POST", "/session", headers, body, agent_idle=True)
    assert verifier.session_count() == 1


@pytest.mark.parametrize(
    "session, counter, body",
    [
        ("-", 0, b"{}"),  # no nonce
        ("-", 0, b'{"console_nonce":"short"}'),
        ("-", 0, b'{"console_nonce":12345678901234567890}'),
        ("-", 0, b"not json"),
        ("-", 0, b"[]"),
        ("-", 1, b'{"console_nonce":"0123456789abcdef0123"}'),
        ("a" * 32, 0, b'{"console_nonce":"0123456789abcdef0123"}'),
    ],
)
def test_a_signed_session_request_of_the_wrong_shape_is_refused_with_400(verifier, session, counter, body):
    headers = {
        protocol.HEADER_PROTOCOL: "1",
        protocol.HEADER_SESSION: session,
        protocol.HEADER_COUNTER: str(counter),
        protocol.HEADER_MAC: protocol.sign(KEY, "POST", "/session", AGENT, session, counter, body),
    }
    with pytest.raises(MalformedRequestError) as refusal:
        verifier.open_session("POST", "/session", headers, body, agent_idle=True)
    assert refusal.value.status == 400 and refusal.value.reply()["error"] == "malformed"
    assert verifier.session_count() == 0


# --- freshness: the challenge ---------------------------------------------------------------------------------------


def test_a_challenge_is_sixteen_random_bytes_and_a_new_one_comes_after_the_period(clock):
    issuer = ChallengeIssuer(clock.now)
    first = issuer.current()
    assert len(first) == 32 and bytes.fromhex(first) and first == first.lower()
    clock.time += 0.25
    assert issuer.current() == first
    clock.time += 0.001
    second = issuer.current()
    assert second != first and issuer.current() == second
    assert ChallengeIssuer(clock.now).current() != first


def test_a_challenge_is_accepted_for_two_seconds_and_any_number_of_times(clock):
    issuer = ChallengeIssuer(clock.now)
    challenge = issuer.current()
    for _ in range(3):
        issuer.check(challenge)
    clock.time += 2.0
    issuer.check(challenge)
    assert issuer.is_current(challenge)
    clock.time += 0.001
    assert not issuer.is_current(challenge)
    with pytest.raises(StaleChallengeError) as refusal:
        issuer.check(challenge)
    assert refusal.value.status == 409 and refusal.value.code == "stale"
    assert not isinstance(refusal.value, ReplayError)
    # the refusal hands out a challenge that works, so the console needs no extra request
    reply = refusal.value.reply()
    assert reply["error"] == "stale" and reply["challenge"] == issuer.current() != challenge
    issuer.check(reply["challenge"])


@pytest.mark.parametrize("challenge", [None, "", "0" * 32, "g" * 32, "0" * 31, 5, ["a"], {"a": 1}, b"0" * 32])
def test_a_challenge_the_agent_never_issued_is_stale(clock, challenge):
    issuer = ChallengeIssuer(clock.now)
    issuer.current()
    assert not issuer.is_current(challenge)
    with pytest.raises(StaleChallengeError):
        issuer.check(challenge)


def test_the_issuer_remembers_only_the_challenges_of_twice_the_lifetime(clock):
    issuer = ChallengeIssuer(clock.now)
    issued = []
    for _ in range(400):
        clock.time += 0.26
        issued.append(issuer.current())
    assert len(set(issued)) == 400
    assert len(issuer._issued) <= 17
    assert [issuer.is_current(challenge) for challenge in issued[-9:]] == [False] + [True] * 8


def test_the_issuer_tells_until_when_a_challenge_vouches_for_its_sender(clock):
    issuer = ChallengeIssuer(clock.now)
    challenge = issuer.current()
    assert issuer.vouches_until(challenge) == 1002.0
    clock.time += 3.9
    assert issuer.current() != challenge and issuer.vouches_until(challenge) == 1002.0
    clock.time += 0.2
    issuer.current()
    assert issuer.vouches_until(challenge) is None
    for never_issued in (None, "", "0" * 32, 5, ["a"], b"0" * 32):
        assert issuer.vouches_until(never_issued) is None
    assert ChallengeIssuer(clock.now, lifetime=0.5).vouches_until(issuer.current()) is None


def test_period_and_lifetime_of_an_issuer_can_be_set(clock):
    issuer = ChallengeIssuer(clock.now, period=1.0, lifetime=3.0)
    first = issuer.current()
    clock.time += 1.0
    assert issuer.current() == first
    clock.time += 2.0
    issuer.check(first)
    clock.time += 0.5
    assert not issuer.is_current(first)


def test_threads_share_an_issuer():
    issuer = ChallengeIssuer(period=0.0)
    seen: list[str] = []

    def work():
        for _ in range(200):
            challenge = issuer.current()
            issuer.check(challenge)
            seen.append(challenge)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(seen) == 1600


@pytest.mark.parametrize("path", ["/check", "/prepare", "/arm", "/go"])
def test_a_start_command_must_carry_a_challenge_of_the_last_two_seconds(verifier, signer, clock, path):
    for message in ({}, {"challenge": "0" * 32}, {"challenge": None}, {"challenge": 5}, {"challenge": ["x"]}):
        body = protocol.encode_body({"confirmed": True, **message})
        with pytest.raises(StaleChallengeError) as refusal:
            verifier.verify("POST", path, signer.headers("POST", path, body), body, controller_only=True)
        assert refusal.value.status == 409 and refusal.value.reply()["error"] == "stale"
    for body in (b"", b"not json", b"[]", b'"' + verifier.challenge().encode() + b'"'):
        with pytest.raises(StaleChallengeError):
            verifier.verify("POST", path, signer.headers("POST", path, body), body)
    body = command_body(verifier, {"confirmed": True})
    clock.time += 2.0
    assert verifier.verify("POST", path, signer.headers("POST", path, body), body, controller_only=True).controller
    # a query does not take the path out of the rule
    with pytest.raises(StaleChallengeError):
        verifier.verify("POST", path + "?x=1", signer.headers("POST", path + "?x=1", b"{}"), b"{}")


@pytest.mark.parametrize("held_for", [2.001, 20.0, 92.0])
def test_a_prepare_that_was_held_back_on_the_way_is_refused_when_it_is_let_go(verifier, signer, clock, held_for):
    """The request is signed with the key and its counter is new for ever, because the holder lets nothing
    else of the session through; only its challenge tells the agent how long ago it was signed."""
    body = command_body(verifier, {"confirmed": True})
    held = signer.headers("POST", "/prepare", body)
    clock.time += held_for
    with pytest.raises(StaleChallengeError) as refusal:
        verifier.verify("POST", "/prepare", held, body, controller_only=True)
    assert refusal.value.status == 409
    # let go a second time it is refused again, now as a request that was seen
    with pytest.raises(ProtocolError):
        verifier.verify("POST", "/prepare", held, body, controller_only=True)
    # a console that is still there signs the command again with the challenge of the refusal
    body = protocol.encode_body({"confirmed": True, "challenge": refusal.value.reply()["challenge"]})
    assert verifier.verify("POST", "/prepare", signer.headers("POST", "/prepare", body), body).controller


def test_a_refusal_as_stale_names_the_session_it_refuses_and_a_session_request_names_none(verifier, signer):
    """Whoever answers a stale heartbeat with the status must know whom it tells: the refusal of a request of a
    session carries what the request would have been verified as. A session request has no session yet."""
    unknown = RequestSigner(KEY, agent=AGENT)
    headers, body = unknown.session_request(None)
    with pytest.raises(StaleChallengeError) as first:
        verifier.open_session("POST", "/session", headers, body, agent_idle=True)
    assert first.value.sender is None
    for path in ("/heartbeat", "/arm"):
        headers = signer.headers("POST", path, b"{}")
        with pytest.raises(StaleChallengeError) as refusal:
            verifier.verify("POST", path, headers, b"{}")
        sender = refusal.value.sender
        counter = int(headers["X-Show-Counter"])
        assert (sender.session, sender.controller, sender.counter) == (signer.session, True, counter)
    assert "sender" not in refusal.value.reply() and set(refusal.value.reply()) == {"error", "message", "challenge"}


def test_the_status_of_a_stale_heartbeat_is_read_from_that_refusal_only():
    status = {"state": "DANCING"}
    read = protocol.stale_heartbeat_status
    assert read({"error": "stale", "message": "old", "challenge": "c" * 32, "status": status}) is status
    assert read({"error": "stale", "message": "old"}) is None
    assert read({"error": "refused", "status": status}) is None and read({"status": status}) is None
    for malformed in (None, [], "stale", 5, {"error": "stale", "status": "DANCING"}, {"error": "stale", "status": []}):
        assert read(malformed) is None


def test_a_stale_command_has_used_up_its_counter(verifier, signer):
    stale = signer.headers("POST", "/arm", b"{}")
    with pytest.raises(StaleChallengeError):
        verifier.verify("POST", "/arm", stale, b"{}")
    with pytest.raises(ReplayError):
        verifier.verify("POST", "/arm", stale, b"{}")
    body = command_body(verifier)
    assert verifier.verify("POST", "/arm", signer.headers("POST", "/arm", body), body).counter == 2


def test_a_viewer_is_told_that_it_is_a_viewer_not_that_its_command_is_stale(verifier, signer, clock):
    viewer = RequestSigner(KEY, agent=AGENT)
    open_session(verifier, viewer, agent_idle=False)
    with pytest.raises(NotControllerError):
        verifier.verify("POST", "/prepare", viewer.headers("POST", "/prepare", b"{}"), b"{}", controller_only=True)


def test_a_wrong_mac_is_401_whatever_the_challenge(verifier, signer):
    body = command_body(verifier)
    forger = RequestSigner(OTHER_KEY, agent=AGENT)
    forger.adopt({"session": signer.session})
    with pytest.raises(BadMacError):
        verifier.verify("POST", "/prepare", forger.headers("POST", "/prepare", body), body)
    with pytest.raises(BadMacError):
        verifier.verify("POST", "/prepare", forger.headers("POST", "/prepare", b"{}"), b"{}")


@pytest.mark.parametrize("path", ["/stop", "/disarm", "/cancel", "/status"])
def test_what_stops_or_calls_off_needs_no_challenge_however_late_it_arrives(verifier, signer, clock, path):
    """Nothing new stands in the way of a stop."""
    method = "GET" if path == "/status" else "POST"
    late = signer.headers(method, path, b"{}")
    clock.time += 3600.0
    assert verifier.verify(method, path, late, b"{}", controller_only=path != "/status").counter == 1
    headers, body = signer.stop_request({"challenge": "0" * 32})
    clock.time += 3600.0
    assert verifier.verify_stop("POST", "/stop", headers, body).session is None
    in_session = signer.headers("POST", "/stop")
    clock.time += 3600.0
    assert verifier.verify_stop("POST", "/stop", in_session).session == signer.session


def test_a_session_request_that_was_held_back_opens_no_session(verifier, clock):
    """Let go later, it would take the control of an idle agent away from the console that runs the show."""
    console = RequestSigner(KEY, agent=AGENT)
    open_session(verifier, console)
    held_headers, held_body = RequestSigner(KEY, agent=AGENT).session_request(verifier.challenge())
    clock.time += 2.001
    with pytest.raises(StaleChallengeError):
        verifier.open_session("POST", "/session", held_headers, held_body, agent_idle=True)
    assert verifier.session_count() == 1 and verifier.is_controller(console.session)


def test_a_console_gets_its_first_challenge_from_the_refusal_of_its_session_request(verifier):
    """A status needs a session and a session needs a challenge: the refusal is where the first one comes from."""
    signer = RequestSigner(KEY, agent=AGENT)
    cache = ChallengeCache()
    assert cache.challenge is None and not cache.is_fresh() and cache.attach({"a": 1}) == {"a": 1}
    headers, body = signer.session_request(cache.challenge)
    with pytest.raises(StaleChallengeError) as refusal:
        verifier.open_session("POST", "/session", headers, body, agent_idle=True)
    assert verifier.session_count() == 0
    assert cache.remember(refusal.value.reply()) and cache.is_fresh()
    headers, body = signer.session_request(cache.challenge)
    signer.adopt({"session": verifier.open_session("POST", "/session", headers, body, agent_idle=True).session})
    body = protocol.encode_body(cache.attach({"show_id": "s1"}))
    assert verifier.verify("POST", "/arm", signer.headers("POST", "/arm", body), body).controller


def test_an_agent_that_was_started_again_knows_no_old_challenge(signer, verifier, clock):
    restarted = RequestVerifier(KEY, now=clock.now, agent=AGENT)
    headers, body = signer.session_request(verifier.challenge())
    with pytest.raises(StaleChallengeError) as refusal:
        restarted.open_session("POST", "/session", headers, body, agent_idle=True)
    headers, body = signer.session_request(refusal.value.challenge)
    assert restarted.open_session("POST", "/session", headers, body, agent_idle=True).controller


def test_a_verifier_checks_with_the_issuer_it_is_given(clock):
    issuer = ChallengeIssuer(clock.now, lifetime=10.0)
    verifier = RequestVerifier(KEY, now=clock.now, agent=AGENT, challenges=issuer)
    signer = RequestSigner(KEY, agent=AGENT)
    open_session(verifier, signer)
    assert verifier.challenge() == issuer.current()
    body = command_body(verifier)
    clock.time += 9.0
    assert verifier.verify("POST", "/go", signer.headers("POST", "/go", body), body).counter == 1


def test_the_console_keeps_the_last_challenge_and_its_age(clock):
    cache = ChallengeCache(clock.now)
    assert (cache.challenge, cache.age(), cache.is_fresh()) == (None, None, False)
    assert cache.remember({"state": "IDLE", "challenge": "a" * 32})
    assert (cache.challenge, cache.age(), cache.is_fresh()) == ("a" * 32, 0.0, True)
    clock.time += 1.0
    assert cache.age() == 1.0 and cache.is_fresh()
    clock.time += 0.001
    assert not cache.is_fresh()
    assert cache.attach({"show_id": "s1", "challenge": "old"}) == {"show_id": "s1", "challenge": "a" * 32}
    assert cache.attach() == {"challenge": "a" * 32}
    assert cache.remember({"challenge": "b" * 32}) and cache.challenge == "b" * 32 and cache.age() == 0.0
    cache.forget()
    assert (cache.challenge, cache.age(), cache.is_fresh()) == (None, None, False)
    assert ChallengeCache(clock.now, refresh=0.0).remember({"challenge": "a" * 32})


def test_an_answer_that_repeats_the_challenge_does_not_make_it_younger(clock):
    """The agent issues one every 0.25 s; an answer in between carries the one the console already holds."""
    cache = ChallengeCache(clock.now)
    cache.remember({"challenge": "a" * 32})
    clock.time += 0.6
    assert cache.remember({"challenge": "a" * 32})
    assert cache.age() == pytest.approx(0.6)
    clock.time += 0.5
    assert not cache.is_fresh()


@pytest.mark.parametrize(
    "reply",
    [{}, {"challenge": None}, {"challenge": 5}, {"challenge": "A" * 32}, {"challenge": "a" * 31}, [], None, "a" * 32],
)
def test_the_console_takes_no_malformed_challenge(clock, reply):
    cache = ChallengeCache(clock.now)
    cache.remember({"challenge": "a" * 32})
    assert not cache.remember(reply)
    assert cache.challenge == "a" * 32


def test_a_challenge_somebody_put_into_an_answer_only_makes_the_command_stale(verifier, signer, clock):
    """A console gives its cache the answers the agent signed and no others; a text that got in all the same
    does no more than this."""
    cache = ChallengeCache(clock.now)
    cache.remember({"challenge": "f" * 32})
    body = protocol.encode_body(cache.attach({"confirmed": True}))
    with pytest.raises(StaleChallengeError):
        verifier.verify("POST", "/prepare", signer.headers("POST", "/prepare", body), body)


# --- freshness of a heartbeat: the chain ----------------------------------------------------------------------------


def test_a_heartbeat_is_taken_only_with_a_challenge_of_the_last_two_seconds(verifier, signer, clock):
    challenge = verifier.challenge()
    clock.time += 2.0
    assert heartbeat(verifier, signer, challenge).controller and verifier.heartbeat_age() == 0.0
    clock.time += 0.001
    with pytest.raises(StaleChallengeError) as refusal:
        heartbeat(verifier, signer, challenge)
    assert (refusal.value.status, refusal.value.reply()["error"]) == (409, "stale")
    # it was no sign of life for now, and the refusal brings the challenge with which the next one is
    assert verifier.heartbeat_age() == pytest.approx(0.001)
    assert heartbeat(verifier, signer, refusal.value.reply()["challenge"]).controller
    assert verifier.heartbeat_age() == 0.0


def test_a_heartbeat_is_a_sign_of_life_until_its_challenge_runs_out_and_no_longer(verifier, signer, clock):
    """What a challenge shows is that the console signed after it was issued, so a heartbeat vouches for its
    console from that issue for the lifetime, whenever it arrives; arriving late adds nothing to that."""
    first = verifier.challenge()  # issued at 1000
    clock.time += 1.0
    second = verifier.challenge()  # issued at 1001
    heartbeat(verifier, signer, first)
    assert verifier.heartbeat_age() == 0.0
    for arrives_at, challenge, last_sign_of_life in (
        (1002.5, first, 1002.0),  # the challenge ran out half a second ago: alive until then, as far as it shows
        (1003.5, second, 1003.0),
        (1003.8, first, 1003.0),  # an older one takes nothing back
        (1004.5, second, 1003.0),  # however late and however often
    ):
        clock.time = arrives_at
        with pytest.raises(StaleChallengeError):
            heartbeat(verifier, signer, challenge)
        assert verifier.heartbeat_age() == pytest.approx(arrives_at - last_sign_of_life)
    clock.time = 1005.5  # the agent has forgotten when it issued the first one: no sign of life at all
    verifier.challenge()
    with pytest.raises(StaleChallengeError):
        heartbeat(verifier, signer, first)
    assert verifier.heartbeat_age() == pytest.approx(2.5)


@pytest.mark.parametrize(
    "body", [b"", b"{}", b"not json", b'{"challenge":null}', b'{"challenge":"' + b"0" * 32 + b'"}']
)
def test_a_heartbeat_without_a_challenge_of_this_agent_is_no_sign_of_life(verifier, signer, clock, body):
    clock.time += 1.5
    with pytest.raises(StaleChallengeError) as refusal:
        verifier.verify("POST", "/heartbeat", signer.headers("POST", "/heartbeat", body), body)
    assert verifier.heartbeat_age() == 1.5 and len(refusal.value.challenge) == 32


def test_a_stale_heartbeat_has_used_up_its_counter_and_is_refused_as_a_replay_afterwards(verifier, signer, clock):
    body = protocol.encode_body({"challenge": verifier.challenge()})
    held = signer.headers("POST", "/heartbeat", body)
    clock.time += 30.0
    with pytest.raises(StaleChallengeError):
        verifier.verify("POST", "/heartbeat", held, body)
    with pytest.raises(ReplayError):
        verifier.verify("POST", "/heartbeat", held, body)
    # its console signed it at the start; that vouches for the 2 s after the challenge was issued
    assert verifier.heartbeat_age() == 28.0


def test_the_errors_of_a_heartbeat_come_in_the_order_of_the_other_requests(verifier, signer, clock):
    """A wrong MAC, an unknown session and a repeated counter are told before the challenge is looked at, so
    somebody without the key learns nothing from a heartbeat and a console learns that its session is gone."""
    body = protocol.encode_body({"challenge": "0" * 32})
    with pytest.raises(BadMacError):
        forger = RequestSigner(OTHER_KEY, agent=AGENT)
        forger.adopt({"session": signer.session})
        verifier.verify("POST", "/heartbeat", forger.headers("POST", "/heartbeat", body), body)
    restarted = RequestVerifier(KEY, now=clock.now, agent=AGENT)
    with pytest.raises(UnknownSessionError):
        restarted.verify("POST", "/heartbeat", signer.headers("POST", "/heartbeat", body), body)


def test_a_viewers_heartbeat_needs_a_challenge_too_and_never_counts(verifier, signer, clock):
    viewer = RequestSigner(KEY, agent=AGENT)
    open_session(verifier, viewer, agent_idle=False)
    clock.time += 3.0
    with pytest.raises(StaleChallengeError):
        heartbeat(verifier, viewer, "0" * 32)
    assert not heartbeat(verifier, viewer).controller
    assert verifier.heartbeat_age() == 3.0


def test_a_controller_whose_heartbeats_are_all_stale_loses_the_control_like_a_silent_one(verifier, clock):
    first = RequestSigner(KEY, agent=AGENT)
    open_session(verifier, first)
    old = verifier.challenge()
    for _ in range(21):
        clock.time += 0.25
        with pytest.raises(StaleChallengeError) if clock.time - 1000.0 > 2.0 else nullcontext():
            heartbeat(verifier, first, old)
    # 5.25 s after the session opened, 3.25 s after the last heartbeat that was current
    assert verifier.heartbeat_age() == pytest.approx(3.25)
    clock.time += 1.76
    assert open_session(verifier, RequestSigner(KEY, agent=AGENT), agent_idle=False).controller


class HeldBack:
    """A console, its agent's verifier and a device between them that delivers what it likes when it likes.

    The console is the real one in what matters here: it signs each heartbeat with the newest challenge it
    holds, and it holds a challenge only from an answer that reached it (:meth:`answer_arrives`). The device has
    no key: all it can do is deliver the heartbeats it was given, in the order they were signed, at times of
    its choice.
    """

    def __init__(self, clock: ManualClock):
        self.clock = clock
        self.verifier = RequestVerifier(KEY, now=clock.now, agent=AGENT)
        self.signer = RequestSigner(KEY, agent=AGENT)
        self.cache = ChallengeCache(clock.now)
        headers, body = self.signer.session_request(self.verifier.challenge())
        verified = self.verifier.open_session("POST", "/session", headers, body, agent_idle=False)
        self.signer.adopt({protocol.FIELD_SESSION: verified.session})
        self.cache.remember({protocol.FIELD_CHALLENGE: self.verifier.challenge()})
        self.counted = 0
        self.refused = 0

    def sign(self) -> tuple[dict, bytes]:
        body = protocol.encode_body(self.cache.attach({}))
        return self.signer.headers("POST", "/heartbeat", body), body

    def deliver(self, heartbeat: tuple[dict, bytes]) -> dict:
        """Hand a heartbeat to the agent now; returns the agent's answer (what it says of the challenge)."""
        try:
            self.verifier.verify("POST", "/heartbeat", *heartbeat)
        except StaleChallengeError as refusal:
            self.refused += 1
            return refusal.reply()
        self.counted += 1
        return {protocol.FIELD_CHALLENGE: self.verifier.challenge()}

    def answer_arrives(self, answer: dict) -> None:
        self.cache.remember(answer)


def test_heartbeats_a_device_collected_do_not_stand_in_for_a_console_that_fell_silent(clock):
    """Known issue 19: the device delivers the heartbeats at half the rate they are signed with, so the number
    it holds grows, and it lets them go one by one after the console stopped sending (the operator pressed
    STOP; the device keeps the stops away too). Each heartbeat is signed with the key and arrives in order.

    The console hears no answer to a heartbeat that arrives later than its time limit, so its challenge stops
    being renewed; what the device holds is then worth nothing ``CHALLENGE_LIFETIME`` after it was signed.
    """
    link = HeldBack(clock)
    held: list[tuple[float, tuple[dict, bytes]]] = []
    poll_timeout = 0.5
    worst_age, last_counted = 0.0, clock.time
    for tick in range(240):  # 60 s of a dance
        clock.time += 0.25
        held.append((clock.time, link.sign()))
        if tick % 2 == 0:
            signed_at, heartbeat_ = held.pop(0)
            answer = link.deliver(heartbeat_)
            if clock.time - signed_at <= poll_timeout:
                link.answer_arrives(answer)
        if link.verifier.heartbeat_age() == 0.0:
            last_counted = clock.time
        worst_age = max(worst_age, link.verifier.heartbeat_age())
    fell_silent = clock.time
    # the device was found out long before: the agent stopped counting 2 s after the console's last answer
    assert last_counted - 1000.0 < 5.0 and worst_age > 50.0 and len(held) == 120
    while held:
        clock.time += 1.5
        link.deliver(held.pop(0)[1])
        assert link.verifier.heartbeat_age() > protocol.LINK_LOSS_TIMEOUT_DEFAULT
    assert clock.time - fell_silent == 180.0 and link.refused > 200


@pytest.mark.parametrize("keeps_for", [0.0, 0.5, 1.0, 1.9])
@pytest.mark.parametrize("delivers_every", [0.05, 0.2, 1.0, 1.9, 3.0])
def test_no_delivery_schedule_keeps_an_agent_alive_two_seconds_after_its_console_fell_silent(
    clock, keeps_for, delivers_every
):
    """The best the device can do: let everything pass until the console falls silent, so that the last
    heartbeats carry the newest challenge there is, keep those, and deliver them when it likes.

    A heartbeat is a sign of life up to ``CHALLENGE_LIFETIME`` after the issue of its challenge, and the console
    signed it after that issue. So the last sign of life is at most ``CHALLENGE_LIFETIME`` after the console's
    last heartbeat, and the agent's link-loss rule ends the dance ``link_loss_timeout`` after that at the latest.
    """
    link = HeldBack(clock)
    for _ in range(40):
        clock.time += 0.25
        link.answer_arrives(link.deliver(link.sign()))
    held = []
    for _ in range(int(keeps_for / 0.25)):
        clock.time += 0.25
        held.append(link.sign())
    held.append(link.sign())
    fell_silent = clock.time
    last_sign_of_life = fell_silent - link.verifier.heartbeat_age()
    for step in range(3000):
        clock.time = fell_silent + 0.01 * (step + 1)
        if held and step % round(delivers_every / 0.01) == 0:
            link.deliver(held.pop(0))
        last_sign_of_life = max(last_sign_of_life, clock.time - link.verifier.heartbeat_age())
    assert not held
    assert last_sign_of_life - fell_silent <= protocol.CHALLENGE_LIFETIME + 1e-9
    assert link.verifier.heartbeat_age() >= 30.0 - protocol.CHALLENGE_LIFETIME - 1e-9


def every_fifth(number: int) -> bool:
    return number % 5 == 0


def two_in_a_row_of_ten(number: int) -> bool:
    return number % 10 in (0, 1)


def lossy_link(seed: int, minutes: float, *, jitter: float = 0.3, lost=0.2, lose_answers: float = 0.0) -> dict:
    """A dance of ``minutes`` over a link that delays every message by up to ``jitter`` [s] each way and loses
    heartbeats (``lost``: the share that is lost at random, or a function that tells it of the n-th heartbeat)
    and the share ``lose_answers`` of the answers, on a simulated clock.

    The console is the conductor's status round in what matters: a heartbeat every 0.25 s, a wait of at most
    0.5 s for its answer, the next one right after an answer that came late or not at all. The agent side is
    the real verifier. Returns what the agent saw: ``stops`` counts the times its heartbeat age went beyond the
    link-loss time, ``plain`` the times a rule without challenges would have (no heartbeat with a right
    signature and a new counter for that long), ``chain_only`` those of ``stops`` that began while the plain
    rule was content, ``stale`` the heartbeats answered as stale and ``current`` the others.
    """
    period, poll_timeout, link_loss = protocol.HEARTBEAT_PERIOD, 0.5, protocol.LINK_LOSS_TIMEOUT_DEFAULT
    randomly = random.Random(seed)
    is_lost = lost if callable(lost) else lambda _number: randomly.random() < lost
    clock = ManualClock()
    link = HeldBack(clock)
    events: list[tuple[float, int, str, object]] = []  # (time, order, kind, payload)
    order = 0

    def at(time: float, kind: str, payload: object) -> None:
        nonlocal order
        order += 1
        events.append((time, order, kind, payload))
        events.sort()

    seen = {"stops": 0, "plain": 0, "chain_only": 0, "stale": 0, "current": 0}
    last_arrival = clock.time
    stopped = plainly_stopped = False
    waiting: int | None = None
    sent = 0
    at(clock.time + period, "send", None)
    end = clock.time + 60.0 * minutes
    while events and events[0][0] <= end:
        time, _, kind, payload = events.pop(0)
        # what the agent's own rule saw in the time that passed: checked on the way, in steps of its tick
        while clock.time + 0.02 < time:
            clock.time += 0.02
            plainly_late = clock.time - last_arrival > link_loss
            late = link.verifier.heartbeat_age() > link_loss
            seen["plain"] += plainly_late and not plainly_stopped
            seen["stops"] += late and not stopped
            seen["chain_only"] += late and not stopped and not plainly_late
            stopped, plainly_stopped = late, plainly_late
        clock.time = time
        if kind == "send":
            sent += 1
            waiting = sent
            heartbeat_ = link.sign()
            if not is_lost(sent):
                at(time + randomly.uniform(0.0, jitter), "arrive", (sent, heartbeat_))
            at(time + poll_timeout, "timeout", sent)
        elif kind == "arrive":
            number, heartbeat_ = payload
            before = link.refused
            try:
                answer = link.deliver(heartbeat_)
            except ReplayError:
                continue  # overtaken by a later heartbeat on a newer connection
            last_arrival = time
            seen["stale" if link.refused > before else "current"] += 1
            if randomly.random() >= lose_answers:
                at(time + randomly.uniform(0.0, jitter), "answer", (number, answer))
        elif kind == "answer":
            number, answer = payload
            if number == waiting:
                # in time: the console holds the challenge and sends the next heartbeat a period after this one
                link.answer_arrives(answer)
                waiting = None
                sent_at = next(when for when, _, what, which in events if what == "timeout" and which == number)
                at(max(time, sent_at - poll_timeout + period), "send", None)
        elif kind == "timeout" and payload == waiting:
            waiting = None
            at(time, "send", None)
    return seen


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("lost", [every_fifth, two_in_a_row_of_ten])
def test_jitter_and_one_heartbeat_in_five_lost_never_stop_a_dance(seed, lost):
    """G1b (a): 300 ms of jitter each way and 20 % of the heartbeats lost, one at a time or two in a row, for
    half an hour of dancing. The plain rule (2 s without any heartbeat) never stops such a dance, and the
    challenge chain adds no stop of its own: a heartbeat whose challenge ran out because the answers before it
    were lost still counts up to that moment, and the one after it counts in full."""
    seen = lossy_link(seed, minutes=30.0, lost=lost)
    assert (seen["stops"], seen["plain"], seen["chain_only"]) == (0, 0, 0), seen
    # stale ones do occur (an answer later than the console waits is a lost one too); they cost nothing here
    assert seen["current"] > 3500 and seen["stale"] * 100 <= seen["current"], seen


def test_on_a_link_that_loses_heartbeats_at_random_the_chain_rule_stops_few_dances_the_plain_rule_would_not():
    """The same link with every heartbeat lost with a chance of 20 %, whatever happened to the one before.
    Four in a row are then lost every few minutes, and that stops a dance with or without challenges (the
    plain rule). The chain rule adds a stop where the console got no answer for seconds while some of its
    heartbeats still arrived: it is the smaller part by far, and it is a console that could not see its robot.
    """
    seen = {}
    for seed in (1, 2, 3, 4, 5):
        for key, value in lossy_link(seed, minutes=30.0).items():
            seen[key] = seen.get(key, 0) + value
    assert seen["plain"] >= 20, seen
    assert seen["chain_only"] * 8 <= seen["plain"], seen
    assert seen["stops"] <= seen["plain"] + seen["chain_only"], seen


def test_the_chain_rule_stops_a_dance_whose_console_hears_no_answer():
    """The other side of the same simulation: heartbeats that arrive while every answer is lost are those of
    a console that cannot see its robot. The plain rule would let it dance on; the chain does not."""
    seen = lossy_link(1, minutes=1.0, lost=0.0, lose_answers=1.0)
    assert (seen["stops"], seen["chain_only"], seen["plain"]) == (1, 1, 0) and seen["stale"] > 50, seen


# --- the agent signs its answers ------------------------------------------------------------------------------------


def exchange(verifier: RequestVerifier, signer: RequestSigner, method: str, path: str, message: dict | None = None):
    """One signed request and the agent's signed answer to it: ``(request headers, body, answer headers)`` for
    the answer ``200 ANSWER``. The agent signs whatever its handler did; these tests do not need a handler."""
    body = b"" if message is None else protocol.encode_body(message)
    headers = signer.headers(method, path, body)
    return headers, body, verifier.answer_headers(method, path, headers, body, 200, ANSWER)


ANSWER = b'{"ok":true}'
VERSION_ONLY = {"X-Show-Protocol": "1"}
"""The protocol headers of an answer the agent does not sign."""


def test_the_mac_of_an_answer_covers_the_agent_the_request_the_status_the_body_and_the_version():
    request_mac = "ab" * 32
    text = "answer\nleft\n" + request_mac + "\n200\n" + hashlib.sha256(ANSWER).hexdigest() + "\n1"
    expected = hmac.new(KEY, text.encode(), hashlib.sha256).hexdigest()
    assert protocol.answer_mac(KEY, "left", request_mac, 200, ANSWER) == expected
    assert protocol.answer_mac(KEY, "left", request_mac, 200, ANSWER, 1) == expected
    others = {
        protocol.answer_mac(OTHER_KEY, "left", request_mac, 200, ANSWER),
        protocol.answer_mac(KEY, "right", request_mac, 200, ANSWER),
        protocol.answer_mac(KEY, "left", "cd" * 32, 200, ANSWER),
        protocol.answer_mac(KEY, "left", request_mac, 409, ANSWER),
        protocol.answer_mac(KEY, "left", request_mac, 200, b'{"ok":false}'),
        protocol.answer_mac(KEY, "left", request_mac, 200, ANSWER, 0),
        protocol.answer_mac(KEY, "left", request_mac, 200, ANSWER, 2),
    }
    assert expected not in others and len(others) == 7
    of_version_2 = text[: -len("1")] + "2"
    assert protocol.answer_mac(KEY, "left", request_mac, 200, ANSWER, 2) == (
        hmac.new(KEY, of_version_2.encode(), hashlib.sha256).hexdigest()
    )


def test_no_signed_text_of_one_kind_is_one_of_another_kind():
    """A request, an answer and a clock reading are signed with the same key. The text of each of the last two
    starts with a word of its own in small letters, that of a request with its method in capitals whatever the
    caller wrote, so no MAC of one kind is one of another kind."""
    nonce = "0" * 32
    for word in ("answer", "time"):
        assert protocol.canonical_string(word, "/x", "left", "-", 0).startswith(word.upper() + "\n")
    macs = {
        protocol.answer_mac(KEY, "left", nonce, 200, b""),
        protocol.time_mac(KEY, "left", nonce, 200.0, 0.0),
        protocol.sign(KEY, "answer", "left", nonce, "200", 0, b""),
        protocol.sign(KEY, "time", "left", nonce, "200", 0, b""),
    }
    assert len(macs) == 4


@pytest.mark.parametrize(
    ("method", "path", "message"),
    [
        ("POST", "/heartbeat", {"challenge": "0" * 32}),
        ("POST", "/stop", None),
        ("POST", "/disarm", None),
        ("POST", "/prepare", {"motion": "a"}),
        ("GET", "/status", None),
        ("GET", "/events", None),
        ("GET", "/no/such/path", None),
    ],
)
def test_an_agent_signs_every_answer_to_a_request_whose_mac_is_right(verifier, signer, method, path, message):
    headers, body, signed = exchange(verifier, signer, method, path, message)
    assert set(signed) == {"X-Show-Answer-Mac", "X-Show-Protocol"}
    assert signed["X-Show-Answer-Mac"] == protocol.answer_mac(KEY, AGENT, headers["X-Show-Mac"], 200, ANSWER)
    assert signer.check_answer(method, path, headers, 200, signed, ANSWER)
    # a refusal is the agent's answer too: the console must be able to tell it from one somebody made up
    for status in (403, 404, 409, 422, 500):
        refusal = verifier.answer_headers(method, path, headers, body, status, b'{"error":"x"}')
        assert signer.check_answer(method, path, headers, status, refusal, b'{"error":"x"}')
        assert not signer.check_answer(method, path, headers, 200, refusal, b'{"error":"x"}')


def test_signing_an_answer_uses_up_nothing_and_needs_no_session(verifier, signer, clock):
    """The answer is signed after the handler, for the request as it arrived: a second look at the same request
    must not count as a replay, and a request the handler refused (unknown session, replay) is still signed."""
    body = protocol.encode_body({"challenge": verifier.challenge()})
    headers = signer.headers("POST", "/heartbeat", body)
    for _ in range(3):
        assert verifier.answer_headers("POST", "/heartbeat", headers, body, 200, ANSWER)
    assert verifier.verify("POST", "/heartbeat", headers, body).controller
    with pytest.raises(ReplayError):
        verifier.verify("POST", "/heartbeat", headers, body)
    assert verifier.answer_headers("POST", "/heartbeat", headers, body, 409, ANSWER)
    restarted = RequestVerifier(KEY, now=clock.now, agent=AGENT)
    signed = restarted.answer_headers("POST", "/heartbeat", headers, body, 409, ANSWER)
    assert signer.check_answer("POST", "/heartbeat", headers, 409, signed, ANSWER)
    stop_headers, stop_body = RequestSigner(KEY, agent=AGENT).stop_request()
    assert restarted.answer_headers("POST", "/stop", stop_headers, stop_body, 200, ANSWER)


def test_an_agent_signs_no_answer_to_a_request_it_could_not_check(verifier, signer):
    body = protocol.encode_body({"challenge": verifier.challenge()})
    good = signer.headers("POST", "/heartbeat", body)
    forger = RequestSigner(OTHER_KEY, agent=AGENT)
    forger.adopt({"session": signer.session})
    elsewhere = RequestSigner(KEY, agent=OTHER_AGENT)
    elsewhere.adopt({"session": signer.session})
    for headers, sent_body, path in (
        ({}, body, "/heartbeat"),
        ({"X-Show-Mac": good["X-Show-Mac"]}, body, "/heartbeat"),
        ({**good, "X-Show-Mac": "0" * 64}, body, "/heartbeat"),
        ({**good, "X-Show-Counter": "x"}, body, "/heartbeat"),
        (good, body + b" ", "/heartbeat"),
        (good, body, "/stop"),
        (forger.headers("POST", "/heartbeat", body), body, "/heartbeat"),
        (elsewhere.headers("POST", "/heartbeat", body), body, "/heartbeat"),
    ):
        for status in (200, 401, 409):
            assert verifier.answer_headers("POST", path, headers, sent_body, status, ANSWER) == VERSION_ONLY
    # and the clock exchange, which carries no signature of the console, keeps the MAC inside its answer
    assert verifier.answer_headers("GET", "/time?n=" + "0" * 32, {}, b"", 200, ANSWER) == VERSION_ONLY


def test_an_answer_signed_for_one_request_is_refused_for_another(verifier, signer):
    """A device on the path holds every answer the agent ever gave. None of them fits a request it was not
    given to: not the answer to the last stop for this stop, not that to a heartbeat for a stop."""
    first_headers, first_body = signer.stop_request()
    second_headers, second_body = signer.stop_request()
    first = verifier.answer_headers("POST", "/stop", first_headers, first_body, 200, ANSWER)
    second = verifier.answer_headers("POST", "/stop", second_headers, second_body, 200, ANSWER)
    assert signer.check_answer("POST", "/stop", first_headers, 200, first, ANSWER)
    assert signer.check_answer("POST", "/stop", second_headers, 200, second, ANSWER)
    assert not signer.check_answer("POST", "/stop", second_headers, 200, first, ANSWER)
    assert not signer.check_answer("POST", "/stop", first_headers, 200, second, ANSWER)
    beat_headers, _, beat = exchange(verifier, signer, "POST", "/heartbeat", {"challenge": verifier.challenge()})
    assert not signer.check_answer("POST", "/stop", second_headers, 200, beat, ANSWER)
    next_headers, _, _ = exchange(verifier, signer, "POST", "/heartbeat", {"challenge": verifier.challenge()})
    assert beat_headers["X-Show-Mac"] != next_headers["X-Show-Mac"]
    assert not signer.check_answer("POST", "/heartbeat", next_headers, 200, beat, ANSWER)


def test_the_answer_of_one_robot_is_refused_for_another_robot_with_the_same_key(clock):
    """Both robots hold the key, and a console sends both the same stop at the same moment. Each signs for its
    own name, so the "stopped" of the one that did stop cannot be shown as the other's."""
    left, right = (RequestVerifier(KEY, now=clock.now, agent=name) for name in (AGENT, OTHER_AGENT))
    to_left, to_right = (RequestSigner(KEY, agent=name) for name in (AGENT, OTHER_AGENT))
    left_headers, left_body = to_left.stop_request()
    right_headers, right_body = to_right.stop_request()
    of_left = left.answer_headers("POST", "/stop", left_headers, left_body, 200, ANSWER)
    of_right = right.answer_headers("POST", "/stop", right_headers, right_body, 200, ANSWER)
    assert to_left.check_answer("POST", "/stop", left_headers, 200, of_left, ANSWER)
    assert to_right.check_answer("POST", "/stop", right_headers, 200, of_right, ANSWER)
    assert not to_right.check_answer("POST", "/stop", right_headers, 200, of_left, ANSWER)
    assert not to_left.check_answer("POST", "/stop", left_headers, 200, of_right, ANSWER)
    # the request for the one robot gets no signed answer from the other at all, and none that would fit
    assert right.answer_headers("POST", "/stop", left_headers, left_body, 200, ANSWER) == VERSION_ONLY
    forged = {
        **VERSION_ONLY,
        "X-Show-Answer-Mac": protocol.answer_mac(KEY, OTHER_AGENT, left_headers["X-Show-Mac"], 200, ANSWER),
    }
    assert not to_left.check_answer("POST", "/stop", left_headers, 200, forged, ANSWER)
    forged["X-Show-Answer-Mac"] = protocol.answer_mac(KEY, AGENT, left_headers["X-Show-Mac"], 200, ANSWER)
    assert to_left.check_answer("POST", "/stop", left_headers, 200, forged, ANSWER)


@pytest.mark.parametrize(
    "change",
    [
        lambda status, headers, answer: (409, headers, answer),
        lambda status, headers, answer: (status, headers, answer.replace(b"true", b"false")),
        lambda status, headers, answer: (status, headers, answer + b" "),
        lambda status, headers, answer: (status, {}, answer),
        lambda status, headers, answer: (status, {"X-Show-Answer-Mac": ""}, answer),
        lambda status, headers, answer: (status, {"X-Show-Answer-Mac": "0" * 64}, answer),
        lambda status, headers, answer: (status, {"X-Show-Answer-Mac": headers["X-Show-Answer-Mac"].upper()}, answer),
        lambda status, headers, answer: (status, {"X-Show-Answer-Mac": headers["X-Show-Answer-Mac"][:-1]}, answer),
        lambda status, headers, answer: (status, {"X-Show-Answer-Mac": headers["X-Show-Answer-Mac"] + "0"}, answer),
        lambda status, headers, answer: (status, {"X-Show-Answer-Mac": "é" * 64}, answer),
        lambda status, headers, answer: (status, {"X-Show-Mac": headers["X-Show-Answer-Mac"]}, answer),
        # the version the answer states is signed with it: the MAC alone, or beside another version, is not enough
        lambda status, headers, answer: (status, {"X-Show-Answer-Mac": headers["X-Show-Answer-Mac"]}, answer),
        lambda status, headers, answer: (status, {**headers, "X-Show-Protocol": "0"}, answer),
        lambda status, headers, answer: (status, {**headers, "X-Show-Protocol": "2"}, answer),
        lambda status, headers, answer: (status, {**headers, "X-Show-Protocol": "01"}, answer),
        lambda status, headers, answer: (status, {**headers, "X-Show-Protocol": "1, 1"}, answer),
    ],
)
def test_an_answer_changed_on_the_way_or_without_the_mac_fails_the_check(verifier, signer, change):
    headers, _, signed = exchange(verifier, signer, "POST", "/stop")
    assert signer.check_answer("POST", "/stop", headers, 200, signed, ANSWER)
    assert not signer.check_answer("POST", "/stop", headers, *change(200, signed, ANSWER))


def test_the_names_of_the_answer_headers_are_matched_whatever_their_case(verifier, signer):
    headers, _, signed = exchange(verifier, signer, "POST", "/stop")
    lowered = {name.lower(): value for name, value in signed.items()}
    assert set(lowered) == {"x-show-answer-mac", "x-show-protocol"}
    assert signer.check_answer("POST", "/stop", headers, 200, lowered, ANSWER)


def test_an_answer_made_with_another_key_fails_the_check(verifier, signer):
    headers, _, _ = exchange(verifier, signer, "POST", "/stop")
    forged = {
        **VERSION_ONLY,
        "X-Show-Answer-Mac": protocol.answer_mac(OTHER_KEY, AGENT, headers["X-Show-Mac"], 200, ANSWER),
    }
    assert not signer.check_answer("POST", "/stop", headers, 200, forged, ANSWER)
    forged["X-Show-Answer-Mac"] = protocol.answer_mac(KEY, AGENT, headers["X-Show-Mac"], 200, ANSWER)
    assert signer.check_answer("POST", "/stop", headers, 200, forged, ANSWER)


def test_a_request_without_a_signature_has_no_answer_to_check(signer):
    """The clock exchange: its answer is checked by its own MAC, inside the body."""
    assert signer.check_answer("GET", "/time?n=" + "0" * 32, {}, 200, {}, ANSWER)
    assert signer.check_answer("GET", "/time?n=" + "0" * 32, {"Host": "x"}, 503, {}, b"")


def test_a_status_is_signed_for_the_question_it_answers(verifier, signer):
    """A status question is a request of the session, so its answer carries the MAC every answer carries and
    nothing of its own: no nonce in the target, no second header."""
    headers = signer.headers("GET", "/status")
    signed = verifier.answer_headers("GET", "/status", headers, b"", 200, ANSWER)
    assert set(signed) == {"X-Show-Answer-Mac", "X-Show-Protocol"}
    assert signer.check_answer("GET", "/status", headers, 200, signed, ANSWER)
    # a status somebody made up, or changed on the way, is not the agent's
    assert not signer.check_answer("GET", "/status", headers, 200, VERSION_ONLY, ANSWER)
    assert not signer.check_answer(
        "GET", "/status", headers, 200, {**VERSION_ONLY, "X-Show-Answer-Mac": "0" * 64}, ANSWER
    )
    assert not signer.check_answer("GET", "/status", headers, 200, signed, b'{"ok":false}')
    refusal = verifier.answer_headers("GET", "/status", headers, b"", 409, ANSWER)
    assert signer.check_answer("GET", "/status", headers, 409, refusal, ANSWER)
    assert not signer.check_answer("GET", "/status", headers, 200, refusal, ANSWER)


def test_a_recorded_status_is_refused_for_a_later_question(verifier, signer):
    """The status "no dance process" of a minute ago, with its MAC, does not answer the question the console asks
    now: each question is another request (its counter grew), and the answer is signed for the request. Nor does
    the status of the other robot."""
    old_headers = signer.headers("GET", "/status")
    old = verifier.answer_headers("GET", "/status", old_headers, b"", 200, ANSWER)
    headers = signer.headers("GET", "/status")
    assert old_headers["X-Show-Mac"] != headers["X-Show-Mac"]
    assert signer.check_answer("GET", "/status", old_headers, 200, old, ANSWER)
    assert not signer.check_answer("GET", "/status", headers, 200, old, ANSWER)
    fresh = verifier.answer_headers("GET", "/status", headers, b"", 200, ANSWER)
    assert fresh != old and signer.check_answer("GET", "/status", headers, 200, fresh, ANSWER)
    # the answer to a heartbeat carries a status too, and is no answer to a status question either
    beat_headers, _, beat = exchange(verifier, signer, "POST", "/heartbeat", {"challenge": verifier.challenge()})
    assert signer.check_answer("POST", "/heartbeat", beat_headers, 200, beat, ANSWER)
    assert not signer.check_answer("GET", "/status", signer.headers("GET", "/status"), 200, beat, ANSWER)
    other = RequestVerifier(KEY, agent=OTHER_AGENT)
    to_other = RequestSigner(KEY, agent=OTHER_AGENT)
    open_session(other, to_other)
    other_headers = to_other.headers("GET", "/status")
    of_other = other.answer_headers("GET", "/status", other_headers, b"", 200, ANSWER)
    assert to_other.check_answer("GET", "/status", other_headers, 200, of_other, ANSWER)
    assert not signer.check_answer("GET", "/status", headers, 200, of_other, ANSWER)


def test_no_status_question_and_no_answer_carries_a_mac_of_its_own_for_the_status(verifier, signer):
    """The status had a nonce in its question and a second MAC in its answer. Both said what the answer MAC
    says, so both are gone: the names, the header and the query."""
    for name in ("HEADER_STATUS_MAC", "QUERY_STATUS_NONCE", "status_mac", "status_nonce", "status_request_path"):
        assert not hasattr(protocol, name), name
    assert not hasattr(signer, "status_request")
    # a question with a query is a request like any other: one MAC, and the check takes it
    target = "/status?n=" + "a" * 32
    headers = signer.headers("GET", target)
    signed = verifier.answer_headers("GET", target, headers, b"", 200, ANSWER)
    assert set(signed) == {"X-Show-Answer-Mac", "X-Show-Protocol"}
    assert signer.check_answer("GET", target, headers, 200, signed, ANSWER)


# --- the protocol version -------------------------------------------------------------------------------------------


def test_every_request_of_a_signer_states_the_protocol_version():
    signer = RequestSigner(KEY, agent=AGENT)
    session_headers, _ = signer.session_request()
    stop_headers, _ = signer.stop_request()
    signer.adopt({"session": "ab" * 16})
    for headers in (session_headers, stop_headers, signer.headers("GET", "/status"), protocol.unsigned_headers()):
        assert headers["X-Show-Protocol"] == "1"
    assert protocol.unsigned_headers() == {"X-Show-Protocol": "1"}


@pytest.mark.parametrize(
    ("headers", "version"),
    [
        ({}, 0),
        ({"X-Show-Protocol": "1"}, 1),
        ({"x-show-protocol": "7"}, 7),
        ({"X-Show-Protocol": "0"}, 0),
        ({"X-Show-Protocol": "123456789"}, 123456789),
        ({"X-Show-Protocol": ""}, 0),
        ({"X-Show-Protocol": "01"}, 0),
        ({"X-Show-Protocol": "1.0"}, 0),
        ({"X-Show-Protocol": "-1"}, 0),
        ({"X-Show-Protocol": " 1"}, 0),
        ({"X-Show-Protocol": "one"}, 0),
        ({"X-Show-Protocol": "1" * 40}, 0),
        ({"X-Show-Protocol": "\u0661"}, 0),
        ({"X-Show-Protocol": 1}, 0),
    ],
)
def test_a_message_without_a_readable_version_header_counts_as_version_0(headers, version):
    assert protocol.protocol_version(headers) == version


def test_the_words_for_a_robot_of_another_version_name_both_versions():
    assert protocol.version_mismatch_text(0) == "agent speaks protocol 0, this console 1: update both"
    assert protocol.version_mismatch_text(3, 2) == "agent speaks protocol 3, this console 2: update both"


def of_version(headers: dict, version: int | None, method: str, path: str, body: bytes = b"", key: bytes = KEY) -> dict:
    """The headers of a request as a console of another version signs and sends it: the version it states is
    part of what it signs. None: a console from before the header existed, which states nothing and is 0."""
    changed = {name: value for name, value in headers.items() if name != "X-Show-Protocol"}
    if version is not None:
        changed["X-Show-Protocol"] = str(version)
    session, counter = headers["X-Show-Session"], int(headers["X-Show-Counter"])
    changed["X-Show-Mac"] = protocol.sign(key, method, path, AGENT, session, counter, body, version=version or 0)
    return changed


def header_changed(headers: dict, stated: str | None) -> dict:
    """Signed headers after a device on the way rewrote the version header (None: took it out). The device
    holds no key: the MAC is still the one the console made for the version it wrote."""
    changed = {name: value for name, value in headers.items() if name != "X-Show-Protocol"}
    if stated is not None:
        changed["X-Show-Protocol"] = stated
    return changed


CHANGED_VERSIONS = [None, "0", "2", "01", "banana", "1, 1"]
"""What a device may leave of the version header of a message of version 1."""

SESSION_REQUESTS = [
    ("GET", "/status", None),
    ("POST", "/heartbeat", {}),
    ("POST", "/check", {}),
    ("POST", "/prepare", {"confirmed": True}),
    ("POST", "/arm", {"show_id": "s"}),
    ("POST", "/go", {"show_id": "s", "time": 1.0}),
    ("POST", "/disarm", {}),
    ("POST", "/cancel", {}),
]


@pytest.mark.parametrize("version", [None, 0, 2])
def test_an_agent_refuses_the_session_request_of_another_version_and_names_its_own(verifier, version):
    signer = RequestSigner(KEY, agent=AGENT)
    headers, body = signer.session_request(verifier.challenge())
    other = of_version(headers, version, "POST", "/session", body)
    with pytest.raises(ProtocolVersionError) as refusal:
        verifier.open_session("POST", "/session", other, body, agent_idle=True)
    reply = refusal.value.reply()
    assert (refusal.value.status, reply["error"], reply["protocol"]) == (426, "protocol", 1)
    stated = version or 0
    assert refusal.value.version == stated
    assert f"This agent speaks protocol 1, the console that sent this request protocol {stated}" in reply["message"]
    assert verifier.session_count() == 0 and not verifier.has_controller()
    # the refusal is the agent's signed word, so the console knows it is not a device's
    assert "X-Show-Answer-Mac" in verifier.answer_headers("POST", "/session", other, body, 426, ANSWER)


def test_a_header_that_is_no_version_is_version_0_for_the_mac_as_for_the_refusal(verifier):
    """One reading of the header for both: what is signed is the version the agent then compares."""
    headers, body = RequestSigner(KEY, agent=AGENT).session_request(verifier.challenge())
    other = {**of_version(headers, None, "POST", "/session", body), "X-Show-Protocol": "banana"}
    with pytest.raises(ProtocolVersionError) as refusal:
        verifier.open_session("POST", "/session", other, body, agent_idle=True)
    assert refusal.value.version == 0


@pytest.mark.parametrize("stated", CHANGED_VERSIONS)
def test_a_request_whose_version_header_was_changed_on_the_way_is_one_nobody_signed(verifier, signer, stated):
    """A device without the key that takes the version header out of a request, or writes another one, must
    not get the agent's signed refusal for it: the agent carries out the request as the console sent it, and
    with a signed "not carried out" for its copy the device could tell the console that nothing was done. The
    copy has a wrong MAC like any request nobody signed (401, no signature on the answer), and the request as
    it was signed is not used up by it."""
    session_headers, session_body = RequestSigner(KEY, agent=AGENT).session_request(verifier.challenge())
    changed = header_changed(session_headers, stated)
    with pytest.raises(BadMacError):
        verifier.open_session("POST", "/session", changed, session_body, agent_idle=True)
    assert verifier.answer_headers("POST", "/session", changed, session_body, 401, ANSWER) == VERSION_ONLY
    for method, path, message in SESSION_REQUESTS:
        body = b"" if message is None else command_body(verifier, message)
        headers = signer.headers(method, path, body)
        changed = header_changed(headers, stated)
        with pytest.raises(BadMacError):
            verifier.verify(method, path, changed, body)
        for status in (200, 401, 426):
            assert verifier.answer_headers(method, path, changed, body, status, ANSWER) == VERSION_ONLY
        assert verifier.verify(method, path, headers, body).counter == int(headers["X-Show-Counter"])
        # after the original as before it: the copy is nobody's request, not a replay with a signed answer
        with pytest.raises(BadMacError):
            verifier.verify(method, path, changed, body)
        assert verifier.answer_headers(method, path, changed, body, 426, ANSWER) == VERSION_ONLY


@pytest.mark.parametrize(("method", "path", "message"), SESSION_REQUESTS)
def test_an_agent_refuses_every_request_of_another_version(verifier, signer, clock, method, path, message):
    body = b"" if message is None else command_body(verifier, message)
    headers = signer.headers(method, path, body)
    clock.time += 1.0
    for version in (None, 0, 2):
        other = of_version(headers, version, method, path, body)
        with pytest.raises(ProtocolVersionError) as refusal:
            verifier.verify(method, path, other, body)
        assert refusal.value.version == (version or 0)
    # nothing of it is followed: a heartbeat of another version is no sign of life
    assert verifier.heartbeat_age() == 1.0


def test_the_refusal_of_another_version_needs_the_key_and_is_signed_with_the_agents_version(verifier, signer):
    """Somebody without the key learns nothing new (401 as before), and a console of another version gets a
    refusal it can tell from one a device made up: the answer states the agent's version and is signed with it,
    and the console checks with the version the answer states."""
    body = protocol.encode_body({"challenge": verifier.challenge()})
    forger = RequestSigner(OTHER_KEY, agent=AGENT)
    forger.adopt({"session": signer.session})
    forged = of_version(forger.headers("POST", "/heartbeat", body), 2, "POST", "/heartbeat", body, key=OTHER_KEY)
    with pytest.raises(BadMacError):
        verifier.verify("POST", "/heartbeat", forged, body)
    headers = of_version(signer.headers("POST", "/heartbeat", body), 2, "POST", "/heartbeat", body)
    with pytest.raises(ProtocolVersionError) as refusal:
        verifier.verify("POST", "/heartbeat", headers, body)
    answer = protocol.encode_body(refusal.value.reply())
    signed = verifier.answer_headers("POST", "/heartbeat", headers, body, 426, answer)
    assert signed == {
        "X-Show-Protocol": "1",
        "X-Show-Answer-Mac": protocol.answer_mac(KEY, AGENT, headers["X-Show-Mac"], 426, answer, 1),
    }
    assert signer.check_answer("POST", "/heartbeat", headers, 426, signed, answer)
    assert protocol.protocol_version(signed) == 1


@pytest.mark.parametrize("version", [None, 0, 2, 7])
def test_a_stop_is_followed_whatever_version_its_console_speaks(verifier, signer, version):
    """Nothing new stands in the way of a stop: not a challenge, and not a version either. The answer is
    signed like every other, so the console of that version has its stop confirmed."""
    headers, body = RequestSigner(KEY, agent=AGENT).stop_request()
    other = of_version(headers, version, "POST", "/stop", body)
    assert verifier.verify_stop("POST", "/stop", other, body).session is None
    assert "X-Show-Answer-Mac" in verifier.answer_headers("POST", "/stop", other, body, 200, ANSWER)
    body = protocol.encode_body({"nonce": protocol.new_nonce()})
    headers = of_version(signer.headers("POST", "/stop", body), version, "POST", "/stop", body)
    assert verifier.verify_stop("POST", "/stop", headers, body).controller


@pytest.mark.parametrize("stated", CHANGED_VERSIONS)
def test_a_stop_whose_version_header_was_changed_on_the_way_fails_like_a_forged_one(verifier, signer, stated):
    """The version is signed in a stop as in every request, so a stop a device took the header out of is not
    this console's stop any more: 401 without a signature, as for a changed body, and the console sends the
    next one. Nothing of the changed copy is used: the stop as it was signed is still new when it arrives."""
    headers, body = RequestSigner(KEY, agent=AGENT).stop_request()
    changed = header_changed(headers, stated)
    with pytest.raises(BadMacError):
        verifier.verify_stop("POST", "/stop", changed, body)
    assert verifier.answer_headers("POST", "/stop", changed, body, 401, ANSWER) == VERSION_ONLY
    assert verifier.verify_stop("POST", "/stop", headers, body).session is None
    body = protocol.encode_body({"nonce": protocol.new_nonce()})
    headers = signer.headers("POST", "/stop", body)
    with pytest.raises(BadMacError):
        verifier.verify_stop("POST", "/stop", header_changed(headers, stated), body)
    assert verifier.verify_stop("POST", "/stop", headers, body).controller


def test_the_signed_answer_of_an_agent_of_another_version_is_that_agents_and_names_its_version(signer):
    """The check says whose answer it is; which version it is of is the caller's to compare, and after the
    check that version is the agent's own word. With the header rewritten the answer is nobody's."""
    headers = signer.headers("GET", "/status")
    for version, stated in ((2, {"X-Show-Protocol": "2"}), (0, {"X-Show-Protocol": "0"}), (0, {})):
        mac = protocol.answer_mac(KEY, AGENT, headers["X-Show-Mac"], 426, ANSWER, version)
        signed = {**stated, "X-Show-Answer-Mac": mac}
        assert signer.check_answer("GET", "/status", headers, 426, signed, ANSWER)
        assert protocol.protocol_version(signed) == version
        assert not signer.check_answer("GET", "/status", headers, 426, {**signed, "X-Show-Protocol": "1"}, ANSWER)


def test_every_answer_of_an_agent_states_its_version_signed_or_not(verifier, signer):
    headers = signer.headers("GET", "/status")
    assert verifier.answer_headers("GET", "/status", headers, b"", 200, ANSWER)["X-Show-Protocol"] == "1"
    assert verifier.answer_headers("GET", "/status", {}, b"", 401, ANSWER) == VERSION_ONLY


# --- controller and viewers -----------------------------------------------------------------------------------------


def test_the_first_session_is_the_controller_whatever_the_agent_does(verifier):
    assert not verifier.has_controller() and verifier.heartbeat_age() is None
    first = RequestSigner(KEY, agent=AGENT)
    assert open_session(verifier, first, agent_idle=False).controller
    assert verifier.is_controller(first.session) and verifier.has_controller()
    assert not verifier.is_controller(None) and not verifier.is_controller("-")


def test_a_new_session_takes_control_of_an_idle_agent_at_once(verifier, clock):
    first, second = RequestSigner(KEY, agent=AGENT), RequestSigner(KEY, agent=AGENT)
    open_session(verifier, first)
    clock.time += 0.1
    assert open_session(verifier, second, agent_idle=True).controller
    assert verifier.is_controller(second.session) and not verifier.is_controller(first.session)
    assert not heartbeat(verifier, first).controller


def test_a_new_session_of_a_busy_agent_is_a_viewer_while_the_controller_is_heard(verifier, clock):
    first, second = RequestSigner(KEY, agent=AGENT), RequestSigner(KEY, agent=AGENT)
    open_session(verifier, first)
    clock.time += 4.9
    viewer = open_session(verifier, second, agent_idle=False)
    assert not viewer.controller and verifier.is_controller(first.session)
    # a viewer reads the status, but its commands are refused
    assert not verifier.verify("GET", "/status", second.headers("GET", "/status")).controller
    with pytest.raises(NotControllerError) as refusal:
        verifier.verify("POST", "/go", second.headers("POST", "/go", b"{}"), b"{}", controller_only=True)
    assert refusal.value.status == 403 and refusal.value.reply()["error"] == "not_controller"
    body = command_body(verifier)
    assert verifier.verify("POST", "/go", first.headers("POST", "/go", body), body, controller_only=True).controller


def test_a_new_session_takes_control_of_a_busy_agent_after_five_seconds_of_silence(verifier, clock):
    first = RequestSigner(KEY, agent=AGENT)
    open_session(verifier, first)
    clock.time += 3.0
    heartbeat(verifier, first)
    assert verifier.heartbeat_age() == 0.0
    # 5.0 s after the last heartbeat is not yet "older than" the limit
    clock.time += 5.0
    exactly = RequestSigner(KEY, agent=AGENT)
    assert not open_session(verifier, exactly, agent_idle=False).controller
    clock.time += 0.001
    assert verifier.heartbeat_age() == pytest.approx(5.001)
    late = RequestSigner(KEY, agent=AGENT)
    assert open_session(verifier, late, agent_idle=False).controller
    assert verifier.is_controller(late.session) and not verifier.is_controller(first.session)
    assert verifier.heartbeat_age() == 0.0
    # the console that lost the control is told so by its next answer, and its commands are refused
    assert not heartbeat(verifier, first).controller
    with pytest.raises(NotControllerError):
        verifier.verify("POST", "/arm", first.headers("POST", "/arm"), controller_only=True)


def test_only_a_heartbeat_of_the_controller_counts_as_its_heartbeat(verifier, clock):
    first, second = RequestSigner(KEY, agent=AGENT), RequestSigner(KEY, agent=AGENT)
    open_session(verifier, first)
    clock.time += 1.0
    open_session(verifier, second, agent_idle=False)
    clock.time += 3.0
    # neither another request of the controller nor a viewer's heartbeat renews it
    verifier.verify("GET", "/status", first.headers("GET", "/status"))
    heartbeat(verifier, second)
    assert verifier.heartbeat_age() == pytest.approx(4.0)
    clock.time += 1.5
    assert open_session(verifier, RequestSigner(KEY, agent=AGENT), agent_idle=False).controller


def test_a_heartbeat_keeps_the_control(verifier, clock):
    first = RequestSigner(KEY, agent=AGENT)
    open_session(verifier, first)
    for _ in range(40):
        clock.time += 0.25
        assert heartbeat(verifier, first).controller
    assert not open_session(verifier, RequestSigner(KEY, agent=AGENT), agent_idle=False).controller


def test_silent_viewers_are_forgotten_but_never_the_controller(clock):
    verifier = RequestVerifier(KEY, now=clock.now, agent=AGENT, max_sessions=3)
    controller = RequestSigner(KEY, agent=AGENT)
    open_session(verifier, controller)
    viewers = []
    for _ in range(4):
        clock.time += 0.1
        viewers.append(RequestSigner(KEY, agent=AGENT))
        open_session(verifier, viewers[-1], agent_idle=False)
        if len(viewers) == 2:
            # the first viewer speaks: the second one is now the one that was silent the longest
            clock.time += 0.1
            verifier.verify("GET", "/status", viewers[0].headers("GET", "/status"))
    assert verifier.session_count() == 3
    assert heartbeat(verifier, controller).controller
    with pytest.raises(UnknownSessionError):
        verifier.verify("GET", "/status", viewers[1].headers("GET", "/status"))
    assert verifier.verify("GET", "/status", viewers[3].headers("GET", "/status")).counter == 1


# --- stop -----------------------------------------------------------------------------------------------------------


def test_a_stop_is_followed_from_a_viewer(verifier, clock):
    controller, viewer = RequestSigner(KEY, agent=AGENT), RequestSigner(KEY, agent=AGENT)
    open_session(verifier, controller)
    open_session(verifier, viewer, agent_idle=False)
    body = protocol.encode_body({"reason": "seen from the hall"})
    verified = verifier.verify_stop("POST", "/stop", viewer.headers("POST", "/stop", body), body)
    assert verified.session == viewer.session and not verified.controller
    assert verifier.is_controller(controller.session)


def test_a_stop_without_a_session_is_followed_by_an_agent_that_never_saw_the_console(clock):
    verifier = RequestVerifier(KEY, now=clock.now, agent=AGENT)
    headers, body = RequestSigner(KEY, agent=AGENT).stop_request({"reason": "console restarted"})
    assert headers[protocol.HEADER_SESSION] == "-" and headers[protocol.HEADER_COUNTER] == "0"
    message = json.loads(body)
    assert message["reason"] == "console restarted" and len(message["nonce"]) >= 16
    verified = verifier.verify_stop("POST", "/stop", headers, body)
    assert verified.session is None and not verified.controller


def test_a_recorded_stop_is_refused_when_it_is_sent_again(verifier, signer):
    headers, body = signer.stop_request()
    verifier.verify_stop("POST", "/stop", headers, body)
    with pytest.raises(ReplayError) as refusal:
        verifier.verify_stop("POST", "/stop", headers, body)
    assert refusal.value.status == 409
    # each new stop is a new request
    verifier.verify_stop("POST", "/stop", *signer.stop_request())


def test_a_stop_request_does_not_touch_the_counter_of_the_session(verifier, signer):
    """So a stop may overtake, or be overtaken by, any other request of its console."""
    earlier = signer.headers("GET", "/status")
    verifier.verify_stop("POST", "/stop", *signer.stop_request())
    assert verifier.verify("GET", "/status", earlier).counter == 1
    stop = signer.stop_request()
    verifier.verify("GET", "/status", signer.headers("GET", "/status"))
    assert verifier.verify_stop("POST", "/stop", *stop).session is None


def test_a_stop_signed_in_a_session_gets_through_out_of_order_when_it_carries_a_nonce(verifier, signer):
    body = protocol.encode_body({"nonce": protocol.new_nonce()})
    stop = signer.headers("POST", "/stop", body)
    verifier.verify("GET", "/status", signer.headers("GET", "/status"))
    assert verifier.verify_stop("POST", "/stop", stop, body).session == signer.session
    with pytest.raises(ReplayError):
        verifier.verify_stop("POST", "/stop", stop, body)


def test_a_stop_without_a_nonce_needs_a_known_session_and_a_new_counter(verifier, signer, clock):
    stop = signer.headers("POST", "/stop")
    assert verifier.verify_stop("POST", "/stop", stop).counter == 1
    with pytest.raises(ReplayError):
        verifier.verify_stop("POST", "/stop", stop)
    with pytest.raises(UnknownSessionError):
        RequestVerifier(KEY, now=clock.now, agent=AGENT).verify_stop("POST", "/stop", signer.headers("POST", "/stop"))


def test_a_changed_stop_is_refused_with_401(verifier, signer):
    headers, body = signer.stop_request()
    with pytest.raises(BadMacError):
        verifier.verify_stop("POST", "/stop", headers, body.replace(b"nonce", b"nonse"))
    with pytest.raises(BadMacError):
        verifier.verify_stop("POST", "/go", headers, body)
    verifier.verify_stop("POST", "/stop", headers, body)


def test_a_stop_nonce_is_no_session_nonce(verifier):
    """The two kinds of nonce are remembered apart: a stop does not use up a session request, nor the reverse."""
    nonce = protocol.new_nonce()
    for path, field in (("/stop", "nonce"), ("/session", "console_nonce")):
        body = command_body(verifier, {field: nonce})
        headers = {
            protocol.HEADER_PROTOCOL: "1",
            protocol.HEADER_SESSION: "-",
            protocol.HEADER_COUNTER: "0",
            protocol.HEADER_MAC: protocol.sign(KEY, "POST", path, AGENT, "-", 0, body),
        }
        if path == "/stop":
            verifier.verify_stop("POST", path, headers, body)
        else:
            assert verifier.open_session("POST", path, headers, body, agent_idle=True).controller


def test_the_memory_of_nonces_is_bounded(clock):
    verifier = RequestVerifier(KEY, now=clock.now, agent=AGENT, max_nonces=2)
    stops = [RequestSigner(KEY, agent=AGENT).stop_request() for _ in range(3)]
    for headers, body in stops:
        verifier.verify_stop("POST", "/stop", headers, body)
    for headers, body in stops[1:]:
        with pytest.raises(ReplayError):
            verifier.verify_stop("POST", "/stop", headers, body)
    assert len(verifier._nonces) == 2


# --- signer ---------------------------------------------------------------------------------------------------------


def test_a_signer_without_a_session_signs_a_stop_but_nothing_else():
    signer = RequestSigner(KEY, agent=AGENT)
    assert signer.session is None
    with pytest.raises(NoSessionError):
        signer.headers("POST", "/arm")
    headers, body = signer.stop_request()
    assert headers[protocol.HEADER_MAC] == protocol.sign(KEY, "POST", "/stop", AGENT, "-", 0, body)


@pytest.mark.parametrize("reply", [{}, {"session": None}, {"session": "-"}, {"session": "x y"}, {"session": 5}, []])
def test_a_signer_refuses_an_answer_without_a_session_id_and_keeps_its_session(verifier, signer, reply):
    session = signer.session
    with pytest.raises(ValueError):
        signer.adopt(reply)
    assert signer.session == session


def test_each_session_request_and_each_stop_is_a_new_one():
    signer = RequestSigner(KEY, agent=AGENT)
    assert signer.session_request()[1] != signer.session_request()[1]
    assert signer.stop_request()[1] != signer.stop_request()[1]


def test_threads_that_share_a_signer_never_get_one_counter_twice(verifier, signer):
    counters: list[int] = []

    def work():
        mine = [int(signer.headers("GET", "/status")[protocol.HEADER_COUNTER]) for _ in range(200)]
        counters.extend(mine)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(counters) == list(range(1, 1601))


def test_threads_that_share_a_verifier_accept_each_request_once(verifier, signer):
    requests = [signer.headers("GET", "/status") for _ in range(50)]
    outcomes: list[str] = []

    def work():
        for headers in requests:
            try:
                verifier.verify("GET", "/status", headers)
                outcomes.append("accepted")
            except ReplayError:
                outcomes.append("refused")

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # at most one thread wins each request, and a request overtaken by a later one is lost for all
    assert 1 <= outcomes.count("accepted") <= 50
    assert len(outcomes) == 200
    assert verifier.verify("GET", "/status", signer.headers("GET", "/status")).counter == 51


# --- small helpers --------------------------------------------------------------------------------------------------


def test_the_time_answer_round_trips():
    assert protocol.parse_time_reply(protocol.time_reply(12.5, 12.75)) == (12.5, 12.75)
    assert protocol.parse_time_reply({"t_receive": 3, "t_send": 4}) == (3.0, 4.0)
    for reply in ({}, {"t_receive": 1.0}, {"t_receive": "1", "t_send": 2.0}, {"t_receive": True, "t_send": 2.0}, []):
        with pytest.raises(ValueError):
            protocol.parse_time_reply(reply)


@pytest.mark.parametrize(
    "text",
    [
        '{"t_receive": 1' + "0" * 400 + ', "t_send": 2.0}',
        '{"t_receive": 1.0, "t_send": 1' + "0" * 400 + "}",
        '{"t_receive": 1e999, "t_send": 2.0}',
        '{"t_receive": Infinity, "t_send": 2.0}',
        '{"t_receive": 1.0, "t_send": NaN}',
        '{"t_receive": [[[[1.0]]]], "t_send": 2.0}',
        "null",
        "7",
    ],
    ids=["huge-receive", "huge-send", "overflow", "infinity", "nan", "nested", "null", "number"],
)
def test_a_time_answer_with_numbers_no_clock_gives_is_a_value_error(text):
    """Nobody signs an answer before its MAC is checked; an integer of 400 digits leaves float() as an
    OverflowError, which no caller of the console expects."""
    with pytest.raises(ValueError) as failure:
        protocol.parse_time_reply(json.loads(text))
    assert len(str(failure.value)) < 400


# --- signed clock answers -------------------------------------------------------------------------------------------

NONCE = "0123456789abcdef" * 2


def test_the_mac_of_a_time_answer_covers_the_name_the_nonce_both_readings_and_the_version():
    text = "time\nleft\n" + NONCE + "\n12.5\n12.75\n1"
    expected = hmac.new(KEY, text.encode(), hashlib.sha256).hexdigest()
    assert protocol.time_mac(KEY, "left", NONCE, 12.5, 12.75) == expected
    of_version_2 = hmac.new(KEY, (text[: -len("1")] + "2").encode(), hashlib.sha256).hexdigest()
    assert protocol.time_mac(KEY, "left", NONCE, 12.5, 12.75, version=2) == of_version_2 != expected
    assert protocol.signed_time_reply(KEY, "left", NONCE, 12.5, 12.75, version=2)["mac"] == of_version_2
    assert protocol.signed_time_reply(KEY, "left", NONCE, 12.5, 12.75) == {
        "t_receive": 12.5,
        "t_send": 12.75,
        "mac": expected,
    }
    # a clock that gives whole numbers: both sides sign the reading as a float, whatever JSON carried
    assert protocol.time_mac(KEY, "left", NONCE, 12, 13) == protocol.time_mac(KEY, "left", NONCE, 12.0, 13.0)


def test_a_clock_exchange_is_asked_with_a_random_nonce_in_the_query():
    assert protocol.time_request_path(NONCE) == "/time?n=" + NONCE
    assert protocol.time_nonce({"n": NONCE}) == NONCE
    assert protocol.time_nonce({"n": protocol.new_nonce()})
    for query in ({}, {"n": ""}, {"n": NONCE.upper()}, {"n": NONCE[:-1]}, {"n": NONCE + "\n12.5"}, {"x": NONCE}, None):
        with pytest.raises(MalformedRequestError) as refusal:
            protocol.time_nonce(query)
        assert refusal.value.status == 400 and refusal.value.reply()["error"] == "malformed"


@pytest.mark.parametrize(
    "readings",
    [(12.5, 12.75), (0.1 + 0.2, 1e-7), (123456789.12345679, 123456789.12345681), (1e22, 1e23), (3, 4), (-5.5, -5.25)],
)
def test_a_signed_time_answer_passes_the_check_after_its_way_as_json(readings):
    reply = json.loads(json.dumps(protocol.signed_time_reply(KEY, AGENT, NONCE, *readings)))
    assert protocol.check_time_reply(KEY, AGENT, NONCE, reply, 1) == tuple(float(value) for value in readings)


@pytest.mark.parametrize(
    "change",
    [
        lambda reply: reply.update(t_receive=reply["t_receive"] + 5.0, t_send=reply["t_send"] + 5.0),
        lambda reply: reply.update(t_receive=reply["t_receive"] - 1.5),
        lambda reply: reply.update(t_send=reply["t_send"] + 1e-9),
        lambda reply: reply.update(mac="0" * 64),
        lambda reply: reply.update(mac=reply["mac"].upper()),
        lambda reply: reply.update(mac=reply["mac"][:-1]),
        lambda reply: reply.update(mac=None),
        lambda reply: reply.update(mac=5),
        lambda reply: reply.update(mac=[reply["mac"]]),
        lambda reply: reply.pop("mac"),
    ],
)
def test_a_time_answer_changed_on_the_way_fails_the_check(change):
    """A device on the path that adds five seconds to both readings shifts the start of that robot by five
    seconds, and the round trip, the only thing the uncertainty gate looks at, stays as small as it was."""
    reply = protocol.signed_time_reply(KEY, AGENT, NONCE, 1234.5, 1234.5005)
    assert protocol.check_time_reply(KEY, AGENT, NONCE, dict(reply), 1) == (1234.5, 1234.5005)
    change(reply)
    with pytest.raises(TimeMacError):
        protocol.check_time_reply(KEY, AGENT, NONCE, reply, 1)
    assert issubclass(TimeMacError, ValueError)


def test_the_time_answer_of_another_robot_exchange_or_key_fails_the_check():
    reply = protocol.signed_time_reply(KEY, AGENT, NONCE, 1234.5, 1234.5005)
    with pytest.raises(TimeMacError):
        protocol.check_time_reply(KEY, OTHER_AGENT, NONCE, reply, 1)
    with pytest.raises(TimeMacError):
        protocol.check_time_reply(KEY, AGENT, NONCE[::-1], reply, 1)
    with pytest.raises(TimeMacError):
        protocol.check_time_reply(OTHER_KEY, AGENT, NONCE, reply, 1)
    # the unsigned answer of the console's own page API is no agent's answer
    with pytest.raises(TimeMacError):
        protocol.check_time_reply(KEY, AGENT, NONCE, protocol.time_reply(1234.5, 1234.5005), 1)
    for malformed in ({}, {"mac": reply["mac"]}, {**reply, "t_send": "1234.5005"}, {**reply, "t_send": 10**400}, []):
        with pytest.raises(ValueError):
            protocol.check_time_reply(KEY, AGENT, NONCE, malformed, 1)


def test_a_time_answer_with_a_changed_version_header_fails_the_check_and_one_of_another_version_is_not_used():
    """The version an answer states is signed with its readings. A device that rewrites the header makes the
    answer nobody's; an agent that really speaks another version signs with that version, and its readings are
    its own but written by other rules: no measurement either way."""
    reply = protocol.signed_time_reply(KEY, AGENT, NONCE, 1234.5, 1234.5005)
    assert protocol.check_time_reply(KEY, AGENT, NONCE, reply, 1) == (1234.5, 1234.5005)
    for stated in (0, 2):
        with pytest.raises(TimeMacError):
            protocol.check_time_reply(KEY, AGENT, NONCE, reply, stated)
        other = protocol.signed_time_reply(KEY, AGENT, NONCE, 1234.5, 1234.5005, version=stated)
        with pytest.raises(TimeMacError):
            protocol.check_time_reply(KEY, AGENT, NONCE, other, 1)
        with pytest.raises(ValueError, match=f"agent speaks protocol {stated}, this console 1") as unused:
            protocol.check_time_reply(KEY, AGENT, NONCE, other, stated)
        assert not isinstance(unused.value, TimeMacError)
    signer = RequestSigner(KEY, agent=AGENT)
    assert signer.check_time_reply(NONCE, reply, {"x-show-protocol": "1"}) == (1234.5, 1234.5005)
    for headers in ({}, {"X-Show-Protocol": "0"}, {"X-Show-Protocol": "2"}, {"X-Show-Protocol": "01"}):
        with pytest.raises(TimeMacError):
            signer.check_time_reply(NONCE, reply, headers)
    other = protocol.signed_time_reply(KEY, AGENT, NONCE, 1234.5, 1234.5005, version=2)
    with pytest.raises(ValueError, match="agent speaks protocol 2"):
        signer.check_time_reply(NONCE, other, {"X-Show-Protocol": "2"})


def test_an_agent_signs_a_time_answer_only_for_a_nonce_that_is_a_random_number(verifier):
    """The agent signs a time answer for whoever asks, so that signature must be of no use as a request's: the
    signed text of a request has seven lines and starts with the method in capitals, the one of a time answer
    has six and starts with "time", as long as the nonce cannot hold a line break."""
    request_text = protocol.canonical_string("post", "/stop", AGENT, "-", 0, b"")
    assert len(request_text.split("\n")) == 7 and request_text.split("\n")[0] == "POST"
    for nonce in ("left\n-\n0\n" + "0" * 20, NONCE + "\n", NONCE.upper(), "", None, 5):
        with pytest.raises(MalformedRequestError):
            protocol.signed_time_reply(KEY, AGENT, nonce, 1.0, 2.0)
        with pytest.raises(MalformedRequestError):
            verifier.signed_time_reply(nonce, 1.0, 2.0)


def test_verifier_and_signer_sign_and_check_time_answers_with_their_own_key_and_name(verifier, other_verifier):
    """So neither the agent's API nor the console's client handles the key."""
    signer = RequestSigner(KEY, agent=AGENT)
    nonce, path = signer.time_request()
    assert path == "/time?n=" + nonce and protocol.time_nonce({"n": nonce}) == nonce
    assert signer.time_request()[0] != nonce
    reply = verifier.signed_time_reply(nonce, 1234.5, 1234.5005)
    assert reply == protocol.signed_time_reply(KEY, AGENT, nonce, 1234.5, 1234.5005)
    assert signer.check_time_reply(nonce, reply, VERSION_ONLY) == (1234.5, 1234.5005)
    with pytest.raises(TimeMacError):
        signer.check_time_reply(nonce, other_verifier.signed_time_reply(nonce, 1234.5, 1234.5005), VERSION_ONLY)
    with pytest.raises(TimeMacError):
        signer.check_time_reply(signer.time_request()[0], reply, VERSION_ONLY)
    with pytest.raises(TimeMacError):
        RequestSigner(OTHER_KEY, agent=AGENT).check_time_reply(nonce, reply, VERSION_ONLY)


# --- answers of an agent --------------------------------------------------------------------------------------------


def test_parsing_an_agent_answer_passes_the_result_on():
    assert protocol.parse_agent_answer(lambda answer: float(answer["heartbeat_age"]), {"heartbeat_age": 1}) == 1.0
    assert protocol.parse_agent_answer(protocol.parse_time_reply, {"t_receive": 1.0, "t_send": 2.0}) == (1.0, 2.0)


@pytest.mark.parametrize(
    "parse, answer",
    [
        (lambda answer: answer["state"], {}),
        (lambda answer: answer["log"][3], {"log": []}),
        (lambda answer: float(answer["heartbeat_age"]), {"heartbeat_age": 10**400}),
        (lambda answer: float(answer["heartbeat_age"]), {"heartbeat_age": "soon"}),
        (lambda answer: float(answer["heartbeat_age"]), {"heartbeat_age": [1.0]}),
        (lambda answer: answer["config"].get("mode"), {"config": None}),
        (lambda answer: 1.0 / answer["speed_scale"], {"speed_scale": 0}),
        (lambda answer: math.exp(answer["speed_scale"]), {"speed_scale": 1e6}),
        (lambda answer: answer["log"] + ["a line"], {"log": "text"}),
        (protocol.parse_time_reply, {"t_receive": 10**400, "t_send": 1.0}),
    ],
)
def test_an_agent_answer_that_cannot_be_read_is_one_kind_of_error(parse, answer):
    with pytest.raises(MalformedAnswerError) as failure:
        protocol.parse_agent_answer(parse, answer)
    assert isinstance(failure.value, ValueError) and failure.value.__cause__ is not None
    assert len(str(failure.value)) < 400


def test_an_agent_answer_nested_too_deeply_to_walk_is_that_error_too():
    deep: list = []
    for _ in range(100_000):
        deep = [deep]

    def depth(value) -> int:
        return 1 + depth(value[0]) if value else 0

    with pytest.raises(MalformedAnswerError, match="RecursionError"):
        protocol.parse_agent_answer(depth, deep)


def test_a_fault_of_the_console_itself_is_not_called_a_malformed_answer():
    def broken(answer):
        raise RuntimeError("bug")

    with pytest.raises(RuntimeError):
        protocol.parse_agent_answer(broken, {})


def test_addresses():
    assert protocol.parse_host_port("192.168.1.30:8770") == ("192.168.1.30", 8770)
    assert protocol.parse_host_port(" upc-left:9000 ") == ("upc-left", 9000)
    assert protocol.parse_host_port("192.168.1.30", protocol.AGENT_PORT) == ("192.168.1.30", 8770)
    for text in ("", "192.168.1.30", "host:", ":8770", "host:0", "host:65536", "host:port", "http://host:8770"):
        with pytest.raises(ValueError):
            protocol.parse_host_port(text)
    for text in ("host:", "http://host", "host/path", "a b"):
        with pytest.raises(ValueError):
            protocol.parse_host_port(text, protocol.AGENT_PORT)


def test_encode_body_is_stable():
    assert protocol.encode_body({"b": 1, "a": "é"}) == b'{"a":"\\u00e9","b":1}'


# -- the stop mark

CONSOLE = "0123456789abcdef0123456789abcdef"


def test_stop_mark_is_read_from_a_body_and_written_back_as_its_two_keys():
    mark = protocol.StopMark(CONSOLE, 3)
    assert mark.fields() == {"console": CONSOLE, "stops": 3}
    assert protocol.stop_mark(mark.fields()) == mark
    assert protocol.stop_mark(protocol.encode_body({"reason": "x", **mark.fields()})) == mark
    assert protocol.stop_mark({**mark.fields(), "stops": 0}) == protocol.StopMark(CONSOLE, 0)
    # the largest count is read, the next one is not (see the list below)
    assert protocol.stop_mark({**mark.fields(), "stops": 2**53}) == protocol.StopMark(CONSOLE, 2**53)


@pytest.mark.parametrize(
    "message",
    [
        None,
        b"",
        b"not json",
        b"[" * 100000,
        [],
        "text",
        {},
        {"console": CONSOLE},
        {"stops": 1},
        {"console": "short", "stops": 1},
        {"console": CONSOLE + "!", "stops": 1},
        {"console": 7, "stops": 1},
        {"console": CONSOLE, "stops": -1},
        {"console": CONSOLE, "stops": True},
        {"console": CONSOLE, "stops": 1.0},
        {"console": CONSOLE, "stops": "1"},
        {"console": CONSOLE, "stops": 2**53 + 1},
    ],
)
def test_a_body_without_a_well_formed_stop_mark_carries_none(message):
    """Such a message is held against no stop and holds nothing back: it is not refused for it."""
    assert protocol.stop_mark(message) is None
