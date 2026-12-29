# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The operator documents say what the code does: stop codes, defaults, options and record columns of the dance.

These tests live in the lab suite, not in ``deploy/tests``: the runtime suite also runs on a robot's UPC, where a
documentation edit must not fail it. The runtime is imported from ``deploy/`` without the robot SDK. Table cells are
compared as exact option strings (``--max-state-age 0.1``), so no unit or Korean text is parsed.
"""

import ast
import importlib
import inspect
import os
import re
from pathlib import Path
from unittest import mock

import pytest

pytestmark = pytest.mark.unit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = PROJECT_ROOT / "deploy"
RUNBOOK = DEPLOY_DIR / "RUNBOOK.md"
PIPELINE = PROJECT_ROOT / "docs" / "dance_pipeline.md"
HISTORY = PROJECT_ROOT / "docs" / "history" / "dance_log.md"
"""The dated record of the dance work, moved out of the pipeline document on 2026-12-14."""

DANCE_SECTION = "## 댄스 "
STOP_CODE_HEADING = "### 댄스 정지 코드"

THRESHOLD_ROWS = {
    "max_state_age": "stale_state",
    "max_loop_delay": "loop_delay",
    "max_schedule_slip": "loop_delay",
    "max_start_delay": "loop_delay",
    "joint_speed_factor": "joint_speed",
    "max_tracking_error": "tracking",
    "min_link_distance": "self_collision",
    "max_start_posture_error": "posture",
    "stage_half_size": "stage",
    "max_base_position_error": "base_tracking",
    "max_base_yaw_error": "base_tracking",
}
"""Row of the dance stop table that documents each ``DanceSafetyConfig`` threshold."""
NOT_A_STOP = {"joint_limit_factor"}
"""``DanceSafetyConfig`` fields that clamp targets instead of stopping the dance."""
SCHEDULE_SLIP_DEFAULT = "max(0.1 s, 2 × `--max-loop-delay`)"

OPTION_SOURCES = (
    DEPLOY_DIR / "run_dance.py",
    DEPLOY_DIR / "show_agent.py",
    DEPLOY_DIR / "show_console.py",
    DEPLOY_DIR / "tools" / "check_motion_clearance.py",
    DEPLOY_DIR / "tools" / "analyze_dance_run.py",
    DEPLOY_DIR / "tools" / "make_playback_bundle.py",
    DEPLOY_DIR / "tools" / "fake_rehearsal.py",
    PROJECT_ROOT / "tools" / "dance" / "retarget_dance.py",
)
"""Programs whose options the dance section may name (the show agent and console for its show subsection, the
retargeter for the motion's ``--min-distance``)."""


@pytest.fixture()
def runtime(monkeypatch):
    """The dance runtime modules, imported from ``deploy/`` as the robot's UPC runs them."""
    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    # run_dance sets thread-count variables at import; they must not leak into later tests' subprocesses
    with mock.patch.dict(os.environ):
        run_dance = importlib.import_module("run_dance")
    session = importlib.import_module("rby1_reach_runtime.dance_session")
    return run_dance, session


def section(text: str, heading: str) -> str:
    """Text from the line that starts with ``heading`` to the next heading of the same or a higher level. A line of
    a fenced code block is no heading: a shell comment there starts with ``#`` as well."""
    level = len(heading) - len(heading.lstrip("#"))
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    end, fenced = len(lines), False
    for i in range(start + 1, len(lines)):
        if lines[i].lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and lines[i].startswith("#") and len(lines[i]) - len(lines[i].lstrip("#")) <= level:
            end = i
            break
    return "\n".join(lines[start:end])


def stop_table() -> dict[str, str]:
    """Rows of the dance stop table by code: the whole row text."""
    rows = {}
    for line in section(RUNBOOK.read_text(encoding="utf-8"), STOP_CODE_HEADING).splitlines():
        match = re.match(r"\| `(\w+)` \|", line)
        if match:
            assert match.group(1) not in rows, f"stop code {match.group(1)} has two rows"
            rows[match.group(1)] = line
    return rows


def raised_stop_codes() -> set[str]:
    """First argument of every ``SafetyViolation(...)`` in the dance runtime modules."""
    codes = set()
    for path in sorted((DEPLOY_DIR / "rby1_reach_runtime").glob("dance_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "SafetyViolation":
                code = node.args[0] if node.args else None
                assert isinstance(code, ast.Constant) and isinstance(code.value, str), (
                    f"{path.name}:{node.lineno}: a stop code that is not a literal; update this test and the RUNBOOK"
                )
                codes.add(code.value)
    return codes


def defined_options() -> set[str]:
    names = {"--help"}  # argparse adds it to every program
    for path in OPTION_SOURCES:
        names.update(re.findall(r"add_argument\(\s*\"(--[a-z0-9-]+)\"", path.read_text(encoding="utf-8")))
    return names


def test_dance_stop_table_lists_the_codes_the_runtime_raises():
    raised, documented = raised_stop_codes(), set(stop_table())
    assert raised - documented == set(), f"RUNBOOK '{STOP_CODE_HEADING}' lacks rows for {sorted(raised - documented)}"
    assert documented - raised == set(), f"RUNBOOK '{STOP_CODE_HEADING}' has rows the runtime never raises"


def test_dance_stop_table_names_every_threshold_with_its_default(runtime):
    run_dance, session = runtime
    config = session.DanceSafetyConfig()
    fields = set(vars(config)) - NOT_A_STOP
    assert fields == set(THRESHOLD_ROWS), "a new dance threshold needs its row in the RUNBOOK stop table"
    options = {action.dest: action for action in run_dance.build_parser()._actions}
    rows = stop_table()
    for name, code in THRESHOLD_ROWS.items():
        default = getattr(config, name)
        assert options[name].default == default, f"run_dance --{name} does not default to DanceSafetyConfig"
        flag = "--" + name.replace("_", "-")
        if default is None:
            expected = f"`{flag}`"
        elif isinstance(default, tuple):
            expected = f"`{flag} {' '.join(str(value) for value in default)}`"
        else:
            expected = f"`{flag} {default}`"
        assert expected in rows[code], f"row {code} must name {expected}"


def test_documented_schedule_slip_default_is_the_runtimes(runtime):
    _, session = runtime
    assert SCHEDULE_SLIP_DEFAULT in stop_table()["loop_delay"], f"row loop_delay must give {SCHEDULE_SLIP_DEFAULT}"
    for loop_delay in (0.01, 0.05, 0.2, 1.0):
        config = session.DanceSafetyConfig(max_loop_delay=loop_delay)
        assert config.schedule_slip_limit() == pytest.approx(max(0.1, 2.0 * loop_delay))
    # the LAN recipe of the RUNBOOK
    assert session.DanceSafetyConfig(max_loop_delay=0.2).schedule_slip_limit() == pytest.approx(0.4)
    assert "`--max-loop-delay 0.2`(슬립 한계 0.4 s)" in stop_table()["loop_delay"]


def test_dance_section_names_only_existing_options():
    defined = defined_options()
    text = section(RUNBOOK.read_text(encoding="utf-8"), DANCE_SECTION)
    named = set()
    for line in text.splitlines():
        if "docker run" not in line:  # the simulator container's own options
            named.update(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", line))
    assert named, "the dance section names no option"
    assert named - defined == set(), f"the dance section names options no dance program has: {sorted(named - defined)}"


def steps_csv_bullet() -> str:
    """The ``steps.csv`` bullet of the dance record paragraph, up to the next bullet."""
    lines = section(RUNBOOK.read_text(encoding="utf-8"), DANCE_SECTION).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("- `steps.csv`"))
    end = next(i for i in range(start + 1, len(lines)) if not lines[i].startswith("  "))
    return "\n".join(lines[start:end])


def test_dance_record_columns_are_documented(runtime):
    _, session = runtime
    log = session.DanceLog(Path("unused"), 1, ("j",), action_size=1)
    documented = steps_csv_bullet()
    exact = set(session.DanceLog.SCALARS) | set(session.DanceLog.TIMING)
    for column in log.columns:
        name = column if column in exact else column[: column.rfind("_") + 1] + "*"
        assert f"`{name}`" in documented, f"steps.csv column {column} is not in the RUNBOOK dance record paragraph"


SHOW_HEADING = "### 쇼: 예약 시작과 음악"
"""The present-state subsection of the pipeline document on the show (agent, console, page)."""
SMALL_NUMBERS = {1: "하나", 2: "둘", 3: "셋", 4: "넷", 5: "다섯", 6: "여섯", 7: "일곱", 8: "여덟", 9: "아홉"}
"""Counts as the documents write them in words."""


ALIVE_PATH = "/api/alive"
"""Route of the console that takes the sign of life of the page that controls a show."""
LIVENESS_THREAD = "show-page-liveness"
"""Name of the console's thread that looks at the signs of life of the controlling page."""


def page_alive_period() -> float:
    """How often the page gives its sign of life [s], read from its script."""
    script = (DEPLOY_DIR / "show_ui" / "show.js").read_text(encoding="utf-8")
    assert f'fetch("{ALIVE_PATH}"' in script and "setInterval(sendAlive, ALIVE_PERIOD_MS)" in script
    return int(re.search(r"^  const ALIVE_PERIOD_MS = (\d+);$", script, flags=re.MULTILINE).group(1)) / 1000.0


def webdriver_log_variable() -> str:
    """The environment variable of the browser tests' client that names a directory for the driver's log, read
    from its source: importing the client is not needed for one name."""
    source = (DEPLOY_DIR / "tests" / "webdriver_client.py").read_text(encoding="utf-8")
    return re.search(r'^LOG_VARIABLE = "(\w+)"$', source, flags=re.MULTILINE).group(1)


def test_pipeline_show_subsection_states_the_times_and_names_of_the_show_code(monkeypatch):
    """The structure paragraphs of the show are prose; the times and names in them are the code's. The operator's
    chapter in the RUNBOOK has its own tests (``test_docs_runbook.py``)."""
    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    # show_agent imports run_dance, which sets thread-count variables at import
    with mock.patch.dict(os.environ):
        agent = importlib.import_module("show_agent")
        run_dance = importlib.import_module("run_dance")
    console = importlib.import_module("show_console")
    protocol, supervisor, conductor = (
        importlib.import_module(f"rby1_reach_runtime.{name}")
        for name in ("show_protocol", "show_supervisor", "show_conductor")
    )
    timing = conductor.ConductorTiming()
    present = PIPELINE.read_text(encoding="utf-8")
    text = " ".join(section(present, SHOW_HEADING).split())
    # a stall of the console counts as one step of silence: so many of them, and one more, find a robot that is gone
    stalls_until_lost = int(timing.robot_silence_limit / timing.silence_step_limit) + 1
    alive_period = page_alive_period()
    lifetime = f"{protocol.CHALLENGE_LIFETIME:g} s"
    # the last request a console signs for one command: after two session requests, the command and two status
    # questions; it is taken while its challenge lasts and waits for its turn
    last_signed = 3 * timing.request_timeout + 2 * timing.poll_timeout
    last_carried_out = last_signed + protocol.CHALLENGE_LIFETIME + supervisor.COMMAND_TIMEOUT
    assert last_carried_out < supervisor.STOP_COUNT_LIFETIME
    statements = (
        # a start command that a stop overtook: what the two sides carry and keep
        "시작 쪽 명령과 정지는 콘솔의 id와 정지 횟수를 싣는다"
        "(`show_protocol.StopMark`: 명령은 호출된 때의 수, 정지는 자신을 포함한 수)",
        f"점검·준비·Arm·GO를 `{supervisor.REFUSED_STOPPED}`로 거부하며",
        f"콘솔의 수는 적어도 {supervisor.STOP_COUNT_LIFETIME:g} s 동안 기억한다"
        "(돌고 있는 콘솔이 같은 명령에 같은 수로 다시 서명한 요청이 실행될 수 있는 것은 콘솔이 수를 본 뒤"
        f" 약 {last_carried_out:g} s까지임)",
        "(`Supervisor.submit`이 수를 적고 `Supervisor._carry_out`이 거부함)",
        # a heartbeat vouches for its console no longer than its challenge lasts
        f"거기 실린 챌린지를 낸 때부터 {lifetime}까지만 콘솔이 있다는 표시로 센다",
        f"그 뒤 {lifetime} + 침묵 한계(기본 {protocol.LINK_LOSS_TIMEOUT_DEFAULT:g} s) 안에 멈춘다",
        # a heartbeat refused as stale is still the agent's signed answer, with its status
        f"오래된 챌린지로 거부된 하트비트의 응답({protocol.StaleChallengeError.status} `{protocol.ERROR_STALE}`)은"
        " 에이전트의 상태와 새 챌린지를 싣는 서명된 응답이고",
        # the status question is a signed request of the session: the answer's signature binds its answer
        f"상태 질문(`GET {protocol.PATH_STATUS}`)도 세션의 서명한 요청이라 그 응답은 이 서명으로 그 질문에 묶인다",
        # the protocol version
        f"헤더 `{protocol.HEADER_PROTOCOL}`에 버전(`show_protocol.PROTOCOL_VERSION`,"
        f" 지금 {protocol.PROTOCOL_VERSION})을 싣는다",
        f"버전이 자기와 다르면 {protocol.ProtocolVersionError.status} `{protocol.ERROR_PROTOCOL}`로 거부하고",
        f"카드에 `{protocol.version_mismatch_text('N')}`를 보인다",
        # the version is signed: a message is checked with the version it states, and none is version 0
        "버전은 서명하는 글에 들어 있다",
        "그 메시지가 헤더에 실은 버전을 마지막 줄로 넣고",
        "헤더가 없거나 값이 버전으로 읽히지 않는 메시지는 버전 0으로 세고 서명도 0으로 확인한다",
        f"요청이면 에이전트가 따르지 않고 서명 없는 {protocol.BadMacError.status}로 답하며",
        "시계 응답에 서명한다(로봇 이름, 요청의 무작위 값, 두 시각, 응답이 실은 프로토콜 버전)",
        "서명이 맞지 않는 응답과 버전이 다른 에이전트의 응답을 버리고",
        # the console's time limits bound the whole exchange
        f"(명령 {timing.request_timeout:g} s, 하트비트·상태·시계 교환 {timing.poll_timeout:g} s,"
        f" 정지 {timing.stop_timeout:g} s)",
        # the stop
        f"에이전트가 답한 정지도 {timing.stop_contradiction:g} s 뒤까지 상태가 같은 댄스 프로세스를 보이면 다시 연다",
        "지켜보는 것은 정지의 응답이 보인 바로 그 댄스 프로세스(pid)뿐이다",
        f"에이전트의 주 스레드가 {supervisor.STOP_COMMAND_TIMEOUT:g} s 안에 정지를 넘겨받지 못하면",
        f"(콘솔이 정지 요청 하나를 기다리는 {timing.stop_timeout:g} s의 절반)",
        # every thread a stop needs exists from the console's start
        "정지에 쓰는 스레드는 콘솔이 시작할 때 모두 만든다",
        f"새 연결로 보내는 스레드 {SMALL_NUMBERS[timing.stop_workers]}(`ConductorTiming.stop_workers`:",
        f"전체 정지는 스레드를 만들지 않고 이 스레드들을 깨울 뿐이며 {timing.stop_wait:g} s 안에 돌아온다",
        "이 스레드를 하나라도 시작하지 못한 콘솔은 뜨지 않는다",
        f"{timing.go_timeout:g} s 안에 답이 없는 로봇이 하나라도 있으면 GO 전체가 실패하고 모든 로봇에 정지가 간다",
        # a robot is lost by its silence, counted in the time the console itself ran
        f"쇼 도중 {timing.robot_silence_limit:g} s 동안 응답이 없는 로봇은 잃은 것으로 보고",
        "침묵은 콘솔이 깨어 있던 시간으로 센다(`ShowConductor._count_silence`)",
        f"규칙을 볼 때마다({timing.tick_period:g} s 간격)",
        f"흐른 시간을 {timing.silence_step_limit:g} s (`ConductorTiming.silence_step_limit`, 하트비트 주기의 두 배)"
        "까지만 더한다",
        f"자꾸 멈추는 콘솔도 {SMALL_NUMBERS[stalls_until_lost]} 번 멈춘 뒤에는 사라진 로봇을 알아챈다",
        # the pace of a stop, and the commands that were called before one
        f"새 정지의 첫 시도는 곧바로 나가고 그 뒤로는 {timing.stop_period:g} s마다 하나다",
        "전체 정지를 다시 눌러도 시도를 따로 시작하지 않는다",
        f"가장 오래된 것이 시한 {timing.stop_timeout:g} s를 넘겼을 때만 나온다",
        "점검, 준비, Arm, GO는 호출된 때의 정지 횟수를 기억하고",
        "(`... a stop arrived; the Prepare was not sent.`)",
        "시작 취소와 Arm 해제는 정지 뒤에도 보낸다",
        # the controlling page gives signs of life
        f"{alive_period:g} s마다 `POST {ALIVE_PATH}`를 보내고",
        f"(`{LIVENESS_THREAD}`,",
        f"{console.PAGE_CHECK_PERIOD:g} s마다 그 침묵을 본다",
        f"표시가 {console.PAGE_SILENCE_LIMIT:g} s(`show_console.PAGE_SILENCE_LIMIT`) 넘게 없으면 스트림이 닫힌 때와"
        " 같은 코드 경로로 자리를 비운다",
        f"(한 번 볼 때 {console.PAGE_LONGEST_STEP:g} s까지)",
        "보기만 하는 페이지는 표시를 보내지 않는다",
        # the page words the console's sentences it knows by their shape
        "(`its stop is open again`)",
        "(`HTTP status N, not signed by the agent`)",
        # the reload of the controlling page
        "(`sessionStorage`)",
        f"그 페이지를 이었다고 알린 페이지가 붙은 지 {console.RELOAD_WINDOW:g} s 안이면 자리를 넘긴다",
        # the agent holds its dance options to the runtime's own check
        "함수 `dance_options(args)`로 옮겼다",
        "(`DanceSession.check_options`, `run_dance.py`가 연결 전에 하는 검사)",
        "댄스 옵션의 규칙은 런타임의 그 검사 한 곳에만 있다",
        # the page
        "페이지는 콘솔의 첫 상태를 받은 때 자기 id를 그 값에 적는다",
        "Firefox에는 출력 타임스탬프와 출력 지연을 묻지 않는다",
    )
    for statement in statements:
        assert statement in text, f"the show subsection must say: {statement}"
    # the names the stop-mark statements write are the code's
    assert hasattr(protocol, "StopMark")
    assert callable(supervisor.Supervisor.submit) and callable(supervisor.Supervisor._carry_out)
    assert timing.stop_timeout == 2 * supervisor.STOP_COMMAND_TIMEOUT
    assert timing.silence_step_limit == 2 * protocol.HEARTBEAT_PERIOD < timing.robot_silence_limit
    assert not hasattr(timing, "sleep_limit"), "the pause rule the silence count replaced is back"
    # the page's signs of life: the route, the thread that looks at them, and a limit several signs long
    console_source = (DEPLOY_DIR / "show_console.py").read_text(encoding="utf-8")
    assert f'route("POST", "{ALIVE_PATH}", self._alive)' in console_source
    assert f'name="{LIVENESS_THREAD}"' in console_source
    assert 3 * alive_period < console.PAGE_SILENCE_LIMIT and console.PAGE_LONGEST_STEP == 2 * console.PAGE_CHECK_PERIOD
    # the version a message states is the last line of what its MAC signs, in all three signed texts
    for signed in (protocol.canonical_string, protocol.answer_mac, protocol.time_mac):
        assert list(inspect.signature(signed).parameters)[-1] == "version", f"{signed.__name__} signs the version"
    assert callable(run_dance.dance_options) and callable(agent.check_dance_options)
    # the mismatch text is the console's, with the agent's version in the place of N
    assert protocol.version_mismatch_text(0).startswith("agent speaks protocol 0, this console ")
    # the agent keeps no copy of a rule on dance options: the runtime's check holds them
    agent_check = inspect.getsource(agent.check_dance_options)
    runtime_check = inspect.getsource(run_dance.DanceSession.check_options)
    assert "state_rate=args.state_rate" in agent_check and "must be" not in agent_check
    for option in ("--posture-duration", "--stage-half-size", "--lead-time", "--state-rate"):
        assert f"{option} must be" in runtime_check, f"the runtime's check holds the rule on {option}"
    # the known issues and owner decisions that name code
    rest = " ".join(present.split())
    settings = (DEPLOY_DIR / "pyproject.toml").read_text(encoding="utf-8")
    stated = set(re.findall(r"`faulthandler_timeout = (\d+)`", rest))
    assert len(stated) == 1 and f"\nfaulthandler_timeout = {stated.pop()}\n" in settings, (
        "the time limit of a hung test"
    )
    assert f"에이전트가 답했는데 {timing.stop_contradiction:g} s 뒤에도 댄스 프로세스가 보임" in rest
    assert f"콘솔이 {1000 * timing.tick_period:g} ms마다 규칙을 보므로" in rest
    # the two texts of a robot's row that an operator must tell apart, as the console writes them
    for card, constant in (
        ("its stop is open again: ", conductor.STOP_OPEN_AGAIN),
        ("its stop is not confirmed: ", conductor.STOP_NOT_CONFIRMED),
    ):
        assert constant.startswith(card) and f"(`{card}...`" in rest, f"the card text: {card}"
    for line, source in (
        ("THE STOP IS OPEN AGAIN", Path(conductor.__file__).read_text(encoding="utf-8")),
        ("NO ANSWER TO THE STOP FROM", console_source),
    ):
        assert line in source and f"`{line}" in rest, f"the log line: {line}"
    # the line a console prints when it ends, and when: interrupted, not after a quit
    assert "콘솔이 끝날 때의 문구 `NO ANSWER TO THE STOP FROM <로봇>`은 답이 없었다는 뜻이고" in rest
    assert "    except KeyboardInterrupt:\n        _stop_and_report(conductor)\n" in inspect.getsource(console.main)
    assert "_stop_and_report" not in inspect.getsource(console.run_text_console)
    assert "`NO ANSWER TO THE STOP FROM <로봇>`을 출력하는 것은 Ctrl-C나 종료 신호로 끝낼 때뿐이다" in rest
    assert callable(protocol.RequestVerifier.verify) and "`RequestVerifier.verify`" in rest
    assert conductor.unsigned_refusal_text(409).startswith("HTTP status 409, not signed by the agent")
    assert "`HTTP status N, not signed by the agent (...)`" in rest
    # what stays open of this subsection's rules is listed under its number
    for open_item in (
        "34. 페이지가 살아 있다는 표시에 남은 것.",
        "응답을 잃은 명령은 실행되지 않은 명령이 아니다",
        "(g) 정지 전에 누른 명령에 남은 틈:",
        f"에이전트는 그 명령을 `{supervisor.REFUSED_STOPPED}`로 거부하고",
        f"에이전트가 기억하는 정지 횟수는 메모리에만 있다(콘솔이 {supervisor.MAX_STOP_CONSOLES}개를 넘으면",
        f"정지한 지 {supervisor.STOP_COUNT_LIFETIME:g} s가 지난 콘솔부터 잊음",
        # a restarted agent knows no session: the verifier asks for the session before it looks at the challenge
        f"늦은 명령을 `{protocol.ERROR_UNKNOWN_SESSION}`으로 거부하고",
        f"또 세션·정지 요청이 {protocol.MAX_NONCES}개 더 쌓인 뒤에는",
        f"가려진 탭의 타이머를 {console.PAGE_SILENCE_LIMIT:g} s 넘게 늦추는 브라우저에서는",
    ):
        assert open_item in rest, f"the known issues must state: {open_item}"
    assert f"`{webdriver_log_variable()}`" in rest, "the variable that makes the test browser keep its driver's log"
    # what the earlier reviews closed is not listed as open any more, and what was taken out is named as gone only
    gone = (
        "하트비트에는 챌린지가 없어서",
        "에이전트의 응답은 서명하지 않는다",
        "프로토콜에 버전 필드가 없으므로",
        "에이전트만의 규칙은 둘이다",
        "원인은 찾지 못했다",
        "X-Show-Status-Mac",
        "status?n=",
        # the version is signed, a page that stands still is noticed, and the pause rule is the silence count
        "헤더는 서명하는 글에 들어 있지 않다",
        "버전 헤더는 서명하지 않는다",
        "멈춘 페이지도 콘솔은 알아채지 못한다",
        "sleep_limit",
        "까닭은 가려내지 않았다",
    )
    for closed in gone:
        assert closed not in rest, f"the pipeline document still states what is gone: {closed}"
    assert "THE STOP DID NOT REACH" not in console_source and "NO THREAD COULD BE STARTED" not in rest
    for name in ("HEADER_STATUS_MAC", "QUERY_STATUS_NONCE"):
        assert not hasattr(protocol, name), f"show_protocol.{name} is back: the documents say it was taken out"


def test_dance_outcomes_are_documented():
    source = (DEPLOY_DIR / "rby1_reach_runtime" / "dance_session.py").read_text(encoding="utf-8")
    outcomes = set(re.findall(r"outcome, reason(?:, failure)? = \"(\w+)\"", source))
    assert outcomes == {"completed", "stopped", "declined", "interrupted", "error"}
    documented = section(RUNBOOK.read_text(encoding="utf-8"), DANCE_SECTION)
    for outcome in outcomes:
        assert f"`{outcome}`" in documented, f"outcome {outcome} is not in the RUNBOOK dance section"


def test_evaluation_and_export_name_the_motion():
    # the scripts run the motion the checkpoint learned; another one, or other control settings, stop them
    override, escape = "env.commands.motion.motion_file=", "--allow-config-mismatch"
    rows = [line for line in PIPELINE.read_text(encoding="utf-8").splitlines() if re.match(r"\| (8|9)\. ", line)]
    assert len(rows) == 2 and override in rows[0] and escape in rows[0]
    # a report belongs to a bundle when these agree
    assert all(key in rows[1] for key in ("checkpoint_sha256", "motion_sha256", "assets.usd_sha256"))
    for script in ("evaluate_dance.py", "export_dance_policy.py"):
        docstring = ast.get_docstring(ast.parse((PROJECT_ROOT / "scripts" / script).read_text(encoding="utf-8")))
        assert override in docstring and escape in docstring and "test_groove_stance.npz" in docstring, script


TORQUE_TABLE = ("<!-- torque-table:begin -->", "<!-- torque-table:end -->")
TORQUE_COLUMNS = ("URDF effort", "repeated rating", "current limit", "drive torque", "dance sim effort")
"""Numeric columns of the torque table in ``docs/dance_pipeline.md``, after the group and member columns."""


def torque_table() -> dict[str, list[str]]:
    """Rows of the torque table between its markers, by drive group: the cells after the group cell."""
    text = PIPELINE.read_text(encoding="utf-8")
    start, end = (text.index(marker) for marker in TORQUE_TABLE)
    rows = {}
    for line in text[start:end].splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        match = re.fullmatch(r"`(\w+)`", cells[0])
        if match:
            assert match.group(1) not in rows, f"torque table: group {match.group(1)} has two rows"
            rows[match.group(1)] = cells[1:]
    return rows


def test_documented_torque_table_matches_the_code():
    import sys

    sys.path.insert(0, str(PROJECT_ROOT / "tools" / "dance"))
    import motion_io
    import retarget_dance

    from rby1_lab.assets import rby1_drive_data
    from rby1_lab.assets.robots import RBY1_M_PLANAR_DANCE_CFG

    rows = torque_table()
    assert set(rows) == set(rby1_drive_data.DRIVE_GROUPS), "the torque table needs one row per drive group"
    for group, cells in rows.items():
        documented = [float(cell) for cell in cells[1 : 1 + len(TORQUE_COLUMNS)]]
        members = [name for name in motion_io.JOINT_NAMES if rby1_drive_data.drive_group(name) == group]
        for name in members:
            code = (
                motion_io.torque_limit(name),
                motion_io.repeated_peak_torque(name),
                rby1_drive_data.CURRENT_LIMIT_A[group],
                motion_io.drive_peak_torque(name),
                RBY1_M_PLANAR_DANCE_CFG.actuators[group].joint_effort_limit,
            )
            for column, value, expected in zip(TORQUE_COLUMNS, documented, code, strict=True):
                assert value == pytest.approx(expected), (
                    f"torque table {group} ({name}) {column}: {value} != {expected}"
                )
    # the defaults the section states: shaping on, the IK's limit off, one margin for both and the verdict
    section_text = section(PIPELINE.read_text(encoding="utf-8"), "### 토크 한계 두 가지")
    defaults = retarget_dance.build_parser().parse_args(["--keypoints", "k", "--output", "o"])
    assert defaults.torque_shaping and not defaults.torque_limit
    assert defaults.torque_margin == motion_io.TORQUE_MARGIN == 0.15
    for text in ("`--torque-shaping`(기본 켬)", "`--torque-limit`(기본 끔)", "`--torque-margin 0.15`"):
        assert text in section_text, f"the torque section must say {text}"
    # and the shaping stage's stop rules
    import torque_shaping

    settings = torque_shaping.ShapingSettings()
    rules = (
        f"최대 {settings.max_iterations}회",
        f"{settings.stall_programs}회 동안 최고비가 {settings.stall_improvement:g} 넘게 내려가지 않음",
        # no budget by default: one would make the motion depend on the machine's load
        "시간 예산은 기본으로 없다" if settings.max_seconds is None else f"시간 예산 {settings.max_seconds:g} s",
        "`--torque-shaping-seconds`",
        f"[0, {1.0 - settings.pad:g})",
    )
    for text in rules:
        assert text in section_text, f"the torque section must say {text}"


# -- docs/dance_pipeline.md: one present-state section, pinned to the code; the history (docs/history/dance_log.md) is
# append-only

PRESENT_HEADING = "## 현재 상태"
HISTORY_HEADING = "## 개발 기록"
CHANGE_RECORD_HEADING = "## 2026-12 검토 수정"
POINTER = re.compile(r"> → 현재 상태 '([^']+)'")
"""A line of the history that points a stale statement to the present-state subsection it names."""

TOOLS_DANCE = PROJECT_ROOT / "tools" / "dance"
MOTIONS = PROJECT_ROOT / "src" / "rby1_lab" / "assets" / "data" / "motions"
SHIPPED_MOTIONS = (MOTIONS / "upload_63-77_crisp_v6.npz", MOTIONS / "upload_63-77_crisp_v8_heading.npz")
"""The reference motions of the bundles in the repository: v15 and crisp_v6_playback, v17 and crisp_v8_playback."""

VALUE_TABLE = ("<!-- dance-values:begin -->", "<!-- dance-values:end -->")


def feasibility_markers(motion: Path) -> tuple[str, str]:
    return f"<!-- feasibility:{motion.stem}:begin -->", f"<!-- feasibility:{motion.stem}:end -->"


REQUIRED_VALUE_ROWS = {
    "retarget_dance.py --acceleration",
    "retarget_dance.py --min-distance",
    "retarget_dance.py --torso-velocity-scale",
    "retarget_dance.py --torque-shaping",
    "retarget_dance.py --torque-limit",
    "retarget_dance.py --torque-margin",
    "retarget_dance.py --arm-frame",
    "retarget_dance.py --range-margin-fraction",
    "retarget_dance.py --com-wheels",
    "retarget_dance.py --strict",
    "dance_env_cfg.ACCELERATION_LIMIT",
    "dance_env_cfg.MOTION_FILE",
    "DanceSafetyConfig.min_link_distance",
    "DanceSafetyConfig.max_base_yaw_error",
}
"""Rows the value table keeps: values the history states differently and the defaults the 2026-12 fixes changed."""


def marked_block(text: str, markers: tuple[str, str]) -> str:
    """The text between a pair of markers, without them and the blank lines next to them."""
    begin, end = markers
    assert text.count(begin) == 1 and text.count(end) == 1, f"{begin} and {end} must occur once each"
    return text[text.index(begin) + len(begin) : text.index(end)].strip("\n")


def table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def test_present_state_is_one_section_before_the_history():
    text = PIPELINE.read_text(encoding="utf-8")
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    present = [i for i, line in enumerate(headings) if line.startswith(PRESENT_HEADING)]
    history = [i for i, line in enumerate(headings) if line.startswith(HISTORY_HEADING)]
    assert len(present) == 1 and len(history) == 1, "one '현재 상태' and one '개발 기록' heading"
    # the present state ends at the history section, the last one: it holds the rules and the link, no dated entry
    assert history[0] == present[0] + 1 and history[0] == len(headings) - 1
    assert f"({HISTORY.relative_to(PIPELINE.parent).as_posix()})" in section(text, HISTORY_HEADING)
    # the dated entries are in the history file, the change record among them
    dated = [line for line in HISTORY.read_text(encoding="utf-8").splitlines() if line.startswith("## ")]
    assert len(dated) > 10 and len([line for line in dated if line.startswith(CHANGE_RECORD_HEADING)]) == 1
    present_text = section(text, PRESENT_HEADING)
    for begin, _ in (TORQUE_TABLE, VALUE_TABLE, *map(feasibility_markers, SHIPPED_MOTIONS)):
        assert begin in present_text, f"{begin} belongs in the present state"


def test_history_pointers_name_subsections_of_the_present_state():
    text = PIPELINE.read_text(encoding="utf-8")
    present_text = section(text, PRESENT_HEADING)
    subsections = [line.removeprefix("### ") for line in present_text.splitlines() if line.startswith("### ")]
    assert not any(POINTER.match(line) for line in text.splitlines()), "pointers belong in the history file"
    history = HISTORY.read_text(encoding="utf-8")
    pointers = [match.group(1) for line in history.splitlines() if (match := POINTER.match(line))]
    assert len(pointers) >= 5
    for name in pointers:
        assert any(title.startswith(name) for title in subsections), f"pointer '{name}': no '현재 상태' subsection"


STALE_STATEMENTS = (
    "자기충돌 배리어(기본 8 cm)",
    "리포트 `torque_ratio_p999`",
    "Model M 실기, UPC 실행은 아직 해보지 않았습니다",
    "팔·머리 40 rad/s²로 맞췄습니다",
    "손목 캡슐은 그리퍼까지 감싸",
    "2.8 cm라 잡음에도 민감하다",
    "이 모션의 실기 기록은 아직 없다",
    "UPC에는 올리지 않았다(사용자 확인 대기",
    "실기 정책 실행 기록은 아직 없다",
    "`torque_ratio_p999`(3.1배)",
)
"""History statements that read as today's fact (review section 3 and the superseded evaluation figures)."""


def test_stale_history_statements_keep_their_pointer():
    pipeline = PIPELINE.read_text(encoding="utf-8")
    lines = HISTORY.read_text(encoding="utf-8").splitlines()
    for statement in STALE_STATEMENTS:
        found = [i for i, line in enumerate(lines) if statement in line]
        assert len(found) == 1 and statement not in pipeline, f"'{statement}' must occur once, in the history"
        # the pointer follows in the same dated section: the first quote or heading after the statement
        following = next((line for line in lines[found[0] + 1 :] if line.startswith((">", "## "))), "")
        assert following.startswith("> →"), f"no '> →' pointer after '{statement}' in its section"


def documented_value(value) -> str:
    """A code value as the value table writes it: switches as 켬/끔, numbers in their shortest form."""
    if isinstance(value, bool):
        return "켬" if value else "끔"
    if isinstance(value, int | float):
        return f"{value:g}"
    if isinstance(value, tuple | list):
        return " ".join(f"{item:g}" for item in value)
    if isinstance(value, dict):
        return ", ".join(f"{key} {item:g}" for key, item in value.items())
    if isinstance(value, Path):
        return value.name
    return str(value)


def module_constant(path: Path, name: str):
    """A literal module-level constant, read without importing the module (the deploy tools edit ``sys.path``)."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{path.name} defines no constant {name}")


def value_rows() -> dict[str, str]:
    """Rows of the value table: the code reference of the backticked second cell -> the backticked third cell.

    Every row below the header must have both: a row written without the backticks would otherwise drop out of the
    comparison with the code and nothing would say so."""
    header, separator, *body = marked_block(PIPELINE.read_text(encoding="utf-8"), VALUE_TABLE).splitlines()
    assert header.startswith("| ") and separator.startswith("|---"), "value table: a header row and |---| first"
    rows = {}
    for line in body:
        cells = table_cells(line)
        source, value = (re.fullmatch(r"`([^`]+)`", cell) for cell in (cells + ["", ""])[1:3])
        assert source and value, f"value table: write the code and its value in backticks: {line}"
        assert source.group(1) not in rows, f"value table: {source.group(1)} has two rows"
        rows[source.group(1)] = value.group(1)
    return rows


def test_pipeline_values_are_the_code_values(runtime, monkeypatch):
    _, session = runtime
    monkeypatch.syspath_prepend(str(TOOLS_DANCE))
    import motion_io
    import retarget_dance

    from rby1_lab.tasks.dance.config.rby1 import dance_env_cfg

    parser = retarget_dance.build_parser()
    required = ["--keypoints", "k", "--output", "o"]
    defaults = parser.parse_args(required)
    safety = session.DanceSafetyConfig()

    def resolved_twist(base_yaw: str) -> float:
        # --max-twist is None on the command line and resolved from --base-yaw after parsing
        return retarget_dance.resolve_options(parser.parse_args([*required, "--base-yaw", base_yaw])).max_twist

    def code_value(source: str) -> str:
        if match := re.fullmatch(r"retarget_dance\.py (--[a-z-]+)", source):
            if match.group(1) == "--max-twist":
                return ", ".join(f"{yaw} {resolved_twist(yaw):g}" for yaw in ("fixed", "follow"))
            return documented_value(getattr(defaults, match.group(1)[2:].replace("-", "_")))
        module, _, name = source.partition(".")
        sources = {
            "dance_env_cfg": lambda: getattr(dance_env_cfg, name),
            "motion_io": lambda: getattr(motion_io, name),
            "DanceSafetyConfig": lambda: getattr(safety, name),
            "check_motion_clearance": lambda: module_constant(DEPLOY_DIR / "tools" / "check_motion_clearance.py", name),
        }
        assert module in sources, f"value table: no rule to read {source} from the code"
        return documented_value(sources[module]())

    rows = value_rows()
    assert set(rows) >= REQUIRED_VALUE_ROWS, f"the value table lacks {sorted(REQUIRED_VALUE_ROWS - set(rows))}"
    for source, documented in rows.items():
        code = code_value(source)
        assert documented == code, f"value table row {source}: documents `{documented}`, the code has `{code}`"


def feasibility_block(path: Path) -> str:
    """The present state's table of a motion's feasibility, from a check with today's tables and URDF."""
    import motion_feasibility
    from motion_io import verdict_summary

    result = motion_feasibility.recheck(path)
    check = result["feasibility"]
    torque, support = check["torque"], check["support"]
    post_check, one_step = torque["post_check"], torque["one_step"]

    def ranked(ratios: dict[str, float], count: int) -> str:
        top = sorted(ratios.items(), key=lambda item: -item[1])[:count]
        return ", ".join(f"{name} {value:g}" for name, value in top) or "없음"

    margin = f"{support['min_support_margin_cm']:+g}".replace("-", "−")
    rows = (
        ("파일", f"`{path.name}`, sha256 `{result['sha256'][:12]}`, {result['frames']}프레임, {result['fps']:g} Hz"),
        ("판정", verdict_summary(check["verdict"])),
        ("구동 토크 / 구동기 전류 한계 토크, 사후 검사", ranked(post_check["drive_peak_over_current_limit"], 3)),
        ("구동 토크 / 구동기 전류 한계 토크, 1스텝", ranked(one_step["drive_peak_over_current_limit"], 3)),
        (
            "링크 토크 / 감속기 순간 정격 최대, 사후 검사 · 1스텝",
            f"{post_check['max_gear_joint']} {post_check['max_gear_ratio']:g}"
            f" · {one_step['max_gear_joint']} {one_step['max_gear_ratio']:g}",
        ),
        ("감속기 반복 정격 위 시간 최대 [s]", ranked(torque["time_above_repeated_rating_s"], 1)),
        (
            "ZMP 최소 여유 [cm] (시각), 지지면 밖 시간",
            f"{margin} ({support['min_support_margin_at_s']:g} s), {support['outside_support_s']:g} s",
        ),
        ("관절 범위 밖", ", ".join(check["limit_violations"]) or "없음"),
        ("관절 최대 속도 / URDF 속도 한계", f"{max(check['peak_speed_ratio'].values()):g}"),
        ("95 % 범위 밖 [rad]", ranked(check["limits"]["outside_runtime_range_rad"], 3)),
    )
    return "\n".join(("| 항목 | 값 |", "|---|---|", *(f"| {name} | {value} |" for name, value in rows)))


@pytest.mark.parametrize("motion", SHIPPED_MOTIONS, ids=lambda path: path.stem)
def test_documented_feasibility_of_the_shipped_motions(motion, monkeypatch):
    # the motions are read, never written: a change of the motion tables or the URDF changes these blocks on purpose
    monkeypatch.syspath_prepend(str(TOOLS_DANCE))
    expected = feasibility_block(motion)
    documented = marked_block(PIPELINE.read_text(encoding="utf-8"), feasibility_markers(motion))
    assert documented == expected, f"the check of {motion.name} changed; paste between the markers:\n{expected}"
