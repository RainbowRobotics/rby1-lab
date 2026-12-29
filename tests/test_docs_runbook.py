# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The RUNBOOK's dance upload, policy-bundle, run-analysis and show paragraphs name the files, keys and values the code
has.

Lab suite only, like ``test_docs.py``: the runtime suite also runs on a robot's UPC, where a documentation edit must
not fail it. Nothing here connects to a robot or needs the robot SDK.
"""

import ast
import fnmatch
import hashlib
import hmac
import importlib
import inspect
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = PROJECT_ROOT / "deploy"
RUNBOOK = DEPLOY_DIR / "RUNBOOK.md"
RUNTIME_PACKAGE = "rby1_reach_runtime"
V15_BUNDLE = DEPLOY_DIR / "bundles" / "dance_upload_63-77_crisp_v15"

DANCE_SECTION = "## 댄스 "
UPLOAD_CHECK = "`python3 run_dance.py --help`"
NEW_RUNTIME_MODULES = ("stop_signals", "dance_command_law")
"""Runtime modules added after the runtime the robots ran on 2026-11-24: an upload of changed files only needs them."""
DANCE_TOOLS = ("analyze_dance_run.py", "check_motion_clearance.py", "make_playback_bundle.py")
"""The dance tools of ``deploy/tools``; the others belong to Reach."""
ANALYSIS_PARAGRAPHS = ("요약과 재생용 모션 추출", "**정책 번들과 런타임")
"""First lines of the run-analysis paragraphs and of the paragraph after them."""

SHOW_HEADING = "### 쇼: "
"""Heading of the dance section's subsection on shows: a start at a set time, with music, of one or several robots."""
SHOW_PROGRAMS = {"show_agent.py": "- **UPC:**", "show_console.py": "- **운영 PC:**"}
"""The show's programs and the bullet of the subsection's copy list for the PC each one runs on."""
SHOW_OPTION_TABLES = {
    "show_agent.py": ("<!-- show-agent-options:begin -->", "<!-- show-agent-options:end -->"),
    "show_console.py": ("<!-- show-console-options:begin -->", "<!-- show-console-options:end -->"),
}
SHOW_TIMES_TABLE = ("<!-- show-times:begin -->", "<!-- show-times:end -->")
SHOW_PRESET_TABLE = ("<!-- show-preset:begin -->", "<!-- show-preset:end -->")
SHOW_PROTOCOL_TABLE = ("<!-- show-protocol:begin -->", "<!-- show-protocol:end -->")
SHOW_PAGE_SCRIPT = DEPLOY_DIR / "show_ui" / "show.js"
SHOW_SAFETY_RULES = "**안전 규칙:**"
"""The paragraph that opens the numbered safety rules of a show."""
PAGE_TEXTS_QUOTED = (
    "이 콘솔은 이 로봇에 명령하거나 이 로봇을 정지시킬 수 없습니다",
    "쇼를 제어하는 페이지가 없습니다. 콘솔이 로봇에 하트비트를 보내지 않습니다.",
    "제어하려면 이 페이지를 새로 고치십시오.",
    "이 쇼의 페이지가 너무 많이 열려 있습니다",
    "이 공연장의 음향 지연이 보정되지 않았습니다",
    "드라이런: 다음 로봇은 움직이지 않습니다",
    "이 브라우저와 이 음향 장치로 공연장 음향 지연을 보정하십시오.",
    "응답 없음. 명령이 {seconds} s 안에 실행될 수 있으니 로봇을 지켜보십시오",
    "정지가 확인되지 않음",
    "이 브라우저는 이 탭에 아무것도 저장하지 않습니다(세션 저장소가 꺼져 있거나 가득 참).",
    "그래서 이 페이지를 새로 고치면 콘솔은 새 페이지로 봅니다. 쇼 중에는 이 페이지를 새로 고치지 마십시오.",
    "ARM 상태의 쇼는 ARM이 해제되고, 진행 중인 쇼는 하트비트가 끊겨 로봇이 정지합니다.",
    "이 페이지는 이 브라우저에 출력 타임스탬프와 음향 장치의 지연을 묻지 않습니다.",
    "다른 페이지가 쇼를 제어합니다.",
    "양쪽을 같은 버전의 쇼 소프트웨어로 업데이트하십시오. 그때까지 이 콘솔은 이 로봇을 ARM하지 않습니다",
    "다음 로봇의 정지가 다시 열렸습니다:",
    "이 로봇의 정지가 다시 열렸습니다(",
    "정지가 다시 열림:",
)
"""Sentences of the page that the show subsection quotes word for word (the page joins its long texts from pieces,
so they are compared without the joins)."""
SMALL_NUMBERS = {1: "한", 2: "두", 3: "세", 4: "네", 5: "다섯", 6: "여섯", 7: "일곱", 8: "여덟", 9: "아홉"}
"""Counts as the chapter writes them before a counter word (``일곱 개``) or, from five on, alone."""
SHIPPED_PRESETS = "example_*.json"
"""File names of the show presets that ship in ``deploy/shows``; any other preset there is the operator's own."""
SHOW_MODULE_PREFIX = "show_"
"""Runtime modules of the show programs; the dance modules a show's UPC needs are the upload note's."""

# Blocks the robot SDK, as on a machine without it, and prints the runtime modules '--help' loaded.
_HELP_PROBE = """
import importlib.abc, json, runpy, sys

class NoSdk(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "rby1_sdk" or name.startswith("rby1_sdk."):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return None

sys.meta_path.insert(0, NoSdk())
sys.path.insert(0, sys.argv[1])
sys.argv = ["run_dance.py", "--help"]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as stop:
    code = stop.code
print(json.dumps({"exit": code, "modules": sorted(m for m in sys.modules if m.startswith("rby1_reach_runtime."))}))
"""


def dance_section() -> str:
    """The dance section of the RUNBOOK, up to the next second-level heading."""
    lines = RUNBOOK.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(DANCE_SECTION))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end])


def paragraphs(text: str, first: str, after: str) -> str:
    """Lines of ``text`` from the one that starts with ``first`` up to the one that starts with ``after``, excluded."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(first))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith(after))
    return "\n".join(lines[start:end])


def runtime_imports(path: Path) -> set[str]:
    """Runtime modules ``path`` imports at run time (``from rby1_reach_runtime.X`` or ``from .X``), without the ones
    imported only for type checking."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    type_only = {
        id(node)
        for guard in ast.walk(tree)
        if isinstance(guard, ast.If) and "TYPE_CHECKING" in ast.unparse(guard.test)
        for node in ast.walk(guard)
    }
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or id(node) in type_only or node.module is None:
            continue
        if node.level == 1:
            found.add(node.module.split(".")[0])
        elif node.module.startswith(f"{RUNTIME_PACKAGE}."):
            found.add(node.module.split(".")[1])
    return found


def dance_runtime_modules() -> set[str]:
    """Every runtime module that ``run_dance.py`` and the dance tools need, transitively."""
    entries = [DEPLOY_DIR / "run_dance.py", *(DEPLOY_DIR / "tools" / name for name in DANCE_TOOLS)]
    pending = set().union(*(runtime_imports(path) for path in entries))
    needed = set()
    while pending:
        module = pending.pop()
        needed.add(module)
        pending |= runtime_imports(DEPLOY_DIR / RUNTIME_PACKAGE / f"{module}.py") - needed
    return needed


def test_upload_check_loads_every_runtime_module_a_dance_needs():
    # the RUNBOOK's check after an upload of changed files: '--help' fails on any missing module, without the SDK
    result = subprocess.run(
        [sys.executable, "-B", "-c", _HELP_PROBE, str(DEPLOY_DIR)],
        cwd=DEPLOY_DIR,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    probe = json.loads(result.stdout.strip().splitlines()[-1])
    assert probe["exit"] == 0
    loaded = {name.split(".")[1] for name in probe["modules"]}
    needed = dance_runtime_modules()
    assert needed <= loaded, f"'run_dance.py --help' does not load {sorted(needed - loaded)}"
    # the paragraph with the check, not the whole section: later paragraphs name the same files for other reasons
    upload = next((text for text in dance_section().split("\n\n") if UPLOAD_CHECK in text), None)
    assert upload is not None, f"the dance section must give the upload check {UPLOAD_CHECK}"
    for module in NEW_RUNTIME_MODULES:
        assert module in needed, f"{module} is no longer a dance module; update NEW_RUNTIME_MODULES and the RUNBOOK"
        assert f"`{RUNTIME_PACKAGE}/{module}.py`" in upload, f"the upload note must name {module}.py"


def test_base_velocity_paragraph_matches_the_runtime(monkeypatch):
    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    law = importlib.import_module(f"{RUNTIME_PACKAGE}.dance_command_law")
    contract = importlib.import_module(f"{RUNTIME_PACKAGE}.dance_contract")
    section = dance_section()
    assert "`policy.observation.base_velocity_source`" in section
    # every source the contract knows is named; the one control feeds is also what the loader reads a bundle without
    # the key as (v15, exported before the key)
    for source in contract.BASE_VELOCITY_SOURCES:
        assert f"`{source}`" in section, f"the dance section must name the base velocity source {source}"
    before_the_key = contract.load_dance_contract(V15_BUNDLE)
    assert "base_velocity_source" not in before_the_key.raw["policy"]["observation"], "use a bundle without the key"
    assert before_the_key.policy.base_velocity_source == law.RUNTIME_BASE_VELOCITY_SOURCE
    # the run.json key the record paragraph names is the one the session writes under "bundle"
    assert "`bundle.base_velocity_source`" in section
    tree = ast.parse((DEPLOY_DIR / RUNTIME_PACKAGE / "dance_session.py").read_text(encoding="utf-8"))
    bundle_keys = {
        key.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for name, value in zip(node.keys, node.values, strict=True)
        if isinstance(name, ast.Constant) and name.value == "bundle" and isinstance(value, ast.Dict)
        for key in value.keys
        if isinstance(key, ast.Constant)
    }
    assert "base_velocity_source" in bundle_keys


def test_limits_file_recipe_matches_the_tools():
    text = paragraphs(dance_section(), *ANALYSIS_PARAGRAPHS)
    writer = "tools/dance/write_limits_file.py"
    assert (PROJECT_ROOT / writer).is_file()
    written = re.findall(rf"{re.escape(writer)} (\S+\.json)", text)
    read = re.findall(r"--limits-from (\S+\.json)", text)
    assert written and read and set(written) == set(read), "the RUNBOOK must read the limits file it writes"
    # every summary key the analysis paragraphs name is one the tool writes
    source = (DEPLOY_DIR / "tools" / "analyze_dance_run.py").read_text(encoding="utf-8")
    literals = {node.value for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Constant)}
    keys = {key for key in re.findall(r"`([a-z][a-z0-9_]*)`", text) if "_" in key}
    assert {"limits_from", "peak_torque_over_gear_rating", "peak_current_over_limit"} <= keys
    assert keys - literals == set(), f"the analysis paragraphs name keys the tool does not write: {keys - literals}"


def test_run_dance_examples_use_its_options_and_mark_the_owner_run():
    path = DEPLOY_DIR / "run_dance.py"
    source = path.read_text(encoding="utf-8")
    docstring = ast.get_docstring(ast.parse(source))
    defined = set(re.findall(r"add_argument\(\s*\"(--[a-z0-9-]+)\"", source)) | {"--help"}
    named = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", docstring))
    assert named - defined == set(), f"run_dance.py's docstring names options it lacks: {sorted(named - defined)}"
    # customer runs go up to 0.9x (owner decision 2026-12-01): the 1x example with music is the owner's run, said in
    # the comment block right above it
    lines = docstring.splitlines()
    audio = next(i for i, line in enumerate(lines) if "--audio " in line and not line.lstrip().startswith("#"))
    command = next(i for i in range(audio, -1, -1) if lines[i].lstrip().startswith("python3 run_dance.py"))
    comment = []
    for line in reversed(lines[:command]):
        if not line.lstrip().startswith("#"):
            break
        comment.append(line)
    assert "owner only" in " ".join(comment), "the --audio example must be marked as the owner's run"


# -- the show subsection: the programs of a show (deploy/show_agent.py on each robot's UPC, deploy/show_console.py and
# its page on the operator PC)


def show_section() -> str:
    """The show subsection of the dance section, up to the next heading of its level or above."""
    lines = dance_section().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(SHOW_HEADING))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith(("### ", "## "))), len(lines))
    return "\n".join(lines[start:end])


def marked_rows(text: str, markers: tuple[str, str]) -> list[list[str]]:
    """Cells of the table rows between a pair of markers, without the header and the separator row."""
    begin, end = markers
    assert text.count(begin) == 1 and text.count(end) == 1, f"{begin} and {end} must occur once each"
    lines = text[text.index(begin) + len(begin) : text.index(end)].strip("\n").splitlines()
    assert len(lines) > 2 and lines[1].startswith("|---"), f"{begin}: a header row and |---| first"
    return [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines[2:]]


def is_venue_file(path: Path) -> bool:
    """Whether ``path`` is the venue file a console writes next to a preset it ran."""
    return path.name.endswith(".venue.json")


def protocol_source() -> str:
    """The source of the show's wire protocol."""
    return (DEPLOY_DIR / RUNTIME_PACKAGE / "show_protocol.py").read_text(encoding="utf-8")


def one_line(text: str) -> str:
    """``text`` without the line breaks of its wrapped paragraphs."""
    return re.sub(r"\s*\n\s*", " ", text)


def safety_rules(text: str) -> dict[int, str]:
    """The numbered safety rules of the show subsection: number -> the rule with its sub-bullets, on one line."""
    body = text.split(SHOW_SAFETY_RULES, 1)[1].split("\n**", 1)[0]
    parts = re.split(r"^(\d+)\. ", body, flags=re.MULTILINE)
    return {int(number): one_line(rule) for number, rule in zip(parts[1::2], parts[2::2], strict=True)}


def requests_refused_without_a_challenge(protocol, methods: dict[str, str]) -> set[str]:
    """The paths of ``methods`` (path -> HTTP method) whose request an agent's verifier refuses as stale when its
    body carries no challenge, found by sending each one to a verifier."""
    key = bytes(range(32))
    verifier = protocol.RequestVerifier(key, agent="robot1")
    signer = protocol.RequestSigner(key, agent="robot1")
    refused = set()
    headers, body = signer.session_request()
    with pytest.raises(protocol.StaleChallengeError):
        verifier.open_session("POST", protocol.PATH_SESSION, headers, body, agent_idle=True)
    refused.add(protocol.PATH_SESSION)
    headers, body = signer.session_request(verifier.challenge())
    opened = verifier.open_session("POST", protocol.PATH_SESSION, headers, body, agent_idle=True)
    signer.adopt({protocol.FIELD_SESSION: opened.session})
    headers, body = signer.stop_request()
    verifier.verify_stop("POST", protocol.PATH_STOP, headers, body)
    for path, method in methods.items():
        if path in (protocol.PATH_TIME, protocol.PATH_SESSION, protocol.PATH_STOP):
            # the clock exchange is not a signed request; the other two were sent above
            continue
        body = protocol.encode_body({}) if method == "POST" else b""
        try:
            verifier.verify(method, path, signer.headers(method, path, body), body)
        except protocol.StaleChallengeError:
            refused.add(path)
    return refused


def challenge_memory(protocol) -> float:
    """How long an agent can still date a heartbeat by a challenge it issued [s], found by asking an issuer on a
    clock of the test."""
    clock = [0.0]
    issuer = protocol.ChallengeIssuer(lambda: clock[0])
    challenge = issuer.current()
    for tenths in range(1, 10 * 60):
        clock[0] = tenths / 10 + 0.05
        issuer.current()
        if issuer.vouches_until(challenge) is None:
            return tenths / 10
    raise AssertionError("an issuer never forgets a challenge")


def package_modules(path: Path) -> set[str]:
    """Runtime modules ``path`` imports, also as ``from . import X`` and ``from rby1_reach_runtime import X``."""
    found = runtime_imports(path)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and (
            (node.level == 1 and node.module is None) or (node.level == 0 and node.module == RUNTIME_PACKAGE)
        ):
            found.update(alias.name for alias in node.names)
    return found


def show_modules(program: str) -> set[str]:
    """The show modules a show program needs, transitively and with the ones it imports only when it runs."""
    pending = package_modules(DEPLOY_DIR / program)
    needed = set()
    while pending:
        module = pending.pop()
        needed.add(module)
        pending |= package_modules(DEPLOY_DIR / RUNTIME_PACKAGE / f"{module}.py") - needed
    return {module for module in needed if module.startswith(SHOW_MODULE_PREFIX)}


@pytest.fixture()
def show_code(monkeypatch):
    """Names of the show's code as the time table writes them (``module.CONSTANT``, ``Class.field``) -> the object
    to read the value from, and the two programs."""
    import os
    from unittest import mock

    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    # show_agent imports run_dance, which sets thread-count variables at import; they must not leak into later tests
    with mock.patch.dict(os.environ):
        show_agent = importlib.import_module("show_agent")
    show_console = importlib.import_module("show_console")
    modules = {
        name: importlib.import_module(f"{RUNTIME_PACKAGE}.{name}")
        for name in ("show_protocol", "show_preset", "show_supervisor", "show_conductor", "show_http", "dance_session")
    }
    sources = {
        **modules,
        "show_agent": show_agent,
        "show_console": show_console,
        "ConductorTiming": modules["show_conductor"].ConductorTiming(),
        "DanceSafetyConfig": modules["dance_session"].DanceSafetyConfig(),
    }
    return sources, {"show_agent.py": show_agent, "show_console.py": show_console}


def test_show_copy_list_names_the_modules_each_pc_needs():
    text = show_section()
    bullets = text.split("\n- ")
    for program, bullet_start in SHOW_PROGRAMS.items():
        bullet = next((part for part in bullets if ("- " + part).startswith(bullet_start)), None)
        assert bullet is not None, f"the show subsection must list what to copy in a bullet '{bullet_start}'"
        assert f"`{program}`" in bullet
        needed = show_modules(program)
        assert len(needed) >= 4, f"{program}: the import scan no longer finds its show modules"
        for module in needed:
            assert f"`{RUNTIME_PACKAGE}/{module}.py`" in bullet, f"'{bullet_start}' must name {module}.py"
    # the console's PC never needs what only a robot's UPC has
    assert show_modules("show_console.py").isdisjoint({"show_operator", "show_supervisor"})
    console_bullet = next(part for part in bullets if ("- " + part).startswith(SHOW_PROGRAMS["show_console.py"]))
    for page_file in sorted((DEPLOY_DIR / "show_ui").iterdir()):
        assert f"`{page_file.name}`" in console_bullet, f"the operator PC's copy list must name {page_file.name}"
    # every file the subsection names under shows/ ships with the runtime
    presets = set(re.findall(r"`(shows/[\w.-]+\.json)`", text)) - {"shows/my_show.json"}
    # the shipped ones are the examples: an operator's own preset next to them (step 2 of the procedure) and the
    # venue file a console writes next to a preset it ran are not the repository's
    shipped = {path.name for path in (DEPLOY_DIR / "shows").glob(SHIPPED_PRESETS) if not is_venue_file(path)}
    assert len(shipped) >= 2, "the two example presets ship with the runtime"
    assert presets == {f"shows/{name}" for name in shipped}
    assert "shows/my_show.json" in text, "the commands run the operator's own copy of an example"
    assert not fnmatch.fnmatch("my_show.json", SHIPPED_PRESETS), "the operator's copy must not count as shipped"


def test_own_presets_in_the_checkout_are_kept_out_of_the_repository():
    """Step 2 of the show procedure has the operator write a preset next to the examples: it holds the addresses of
    a venue and must not be committed, while the examples and nothing else of ``shows/`` stay tracked."""
    rules = [line.strip() for line in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    own, examples, venue = (
        rules.index(rule)
        for rule in ("deploy/shows/*.json", f"!deploy/shows/{SHIPPED_PRESETS}", "deploy/shows/*.venue.json")
    )
    # the last matching rule wins: after the exception for the examples, the venue rule takes back the venue file a
    # console writes next to an example that was run as it is
    assert own < examples < venue
    text = show_section()
    assert "`.gitignore`" in text and "`example_`" in text, "step 2 says that an own preset is not committed"
    if shutil.which("git") is None or not (PROJECT_ROOT / ".git").exists():
        return
    names = ["my_show.json", "my_show.venue.json", "example_show.venue.json", "example_show.json", "music/song.wav"]
    ignored = {
        name
        for name in names
        if subprocess.run(
            ["git", "check-ignore", "--quiet", "--no-index", f"deploy/shows/{name}"], cwd=PROJECT_ROOT, check=False
        ).returncode
        == 0
    }
    assert ignored == set(names) - {"example_show.json"}


def test_show_option_tables_match_the_parsers(show_code):
    _, programs = show_code
    text = show_section()
    for program, markers in SHOW_OPTION_TABLES.items():
        rows = {cells[0]: cells[1] for cells in marked_rows(text, markers)}
        actions = {
            action.option_strings[0]: action
            for action in programs[program].build_parser()._actions
            if action.option_strings and action.dest != "help"
        }
        assert set(rows) == {f"`{flag}`" for flag in actions}, f"{program}: one row for each of its options"
        for flag, action in actions.items():
            documented = rows[f"`{flag}`"]
            if action.default is False:
                assert documented == "끔", f"{program} {flag}: a switch that is off by default"
            elif action.default is not None:
                assert documented == f"`{action.default}`", f"{program} {flag} defaults to {action.default}"
            else:
                assert documented in ("(필수)", "(없음)"), f"{program} {flag} has no default"


def test_show_time_table_states_the_code_values(show_code):
    sources, _ = show_code
    rows = marked_rows(show_section(), SHOW_TIMES_TABLE)
    seen = set()
    for cells in rows:
        source, value = (re.fullmatch(r"`([^`]+)`", cell) for cell in cells[1:3])
        assert source and value, f"time table: write the code and its value in backticks: {cells}"
        owner, _, name = source.group(1).partition(".")
        assert owner in sources, f"time table: no rule to read {source.group(1)} from the code"
        assert source.group(1) not in seen, f"time table: {source.group(1)} has two rows"
        seen.add(source.group(1))
        code = getattr(sources[owner], name)
        assert value.group(1) == f"{code:g}", f"time table row {source.group(1)}: the code has {code:g}"
    # every time of the wire protocol an operator can meet has its row
    protocol = sources["show_protocol"]
    times = {
        f"show_protocol.{name}"
        for name, constant in vars(protocol).items()
        if name.isupper() and isinstance(constant, float) and not name.startswith("_")
    }
    assert times <= seen, f"the time table lacks {sorted(times - seen)}"
    # and the times outside the protocol that the safety rules state in words
    stated = {
        "ConductorTiming.stop_contradiction",
        "show_supervisor.STOP_COMMAND_TIMEOUT",
        "show_console.RELOAD_WINDOW",
        # the limits of the console's requests, the pace and the threads of a stop, the most one round of the rules
        # adds to a robot's silence, and the times of the controlling page's signs of life
        "ConductorTiming.request_timeout",
        "ConductorTiming.poll_timeout",
        "ConductorTiming.go_timeout",
        "ConductorTiming.stop_timeout",
        "ConductorTiming.stop_period",
        "ConductorTiming.stop_workers",
        "ConductorTiming.stop_wait",
        "ConductorTiming.silence_step_limit",
        "show_console.PAGE_SILENCE_LIMIT",
        "show_console.PAGE_CHECK_PERIOD",
        "show_console.PAGE_LONGEST_STEP",
    }
    assert stated <= seen, f"the time table lacks {sorted(stated - seen)}"
    # the option defaults the rows refer to are these constants
    agent = {action.dest: action.default for action in sources["show_agent"].build_parser()._actions}
    assert agent["link_loss_timeout"] == protocol.LINK_LOSS_TIMEOUT_DEFAULT
    assert agent["ready_timeout"] == protocol.READY_TIMEOUT_DEFAULT


def test_show_preset_table_and_text_mode_match_the_code(show_code):
    sources, programs = show_code
    protocol, preset = sources["show_protocol"], sources["show_preset"]
    text = show_section()
    rows = {cells[0].strip("`"): cells[1] for cells in marked_rows(text, SHOW_PRESET_TABLE)}
    # every key of the shipped two-robot example, which writes all of them out
    example = json.loads((DEPLOY_DIR / "shows" / "example_two_robots.json").read_text(encoding="utf-8"))
    keys = {key for key in example if key not in ("comment", "robots")}
    keys |= {f"robots[].{key}" for key in example["robots"][0]}
    assert keys == set(rows), "the preset table has one row per key of a preset"
    assert float(rows["lead_time"]) == protocol.LEAD_TIME_DEFAULT
    assert float(rows["max_clock_uncertainty"]) == protocol.MAX_CLOCK_UNCERTAINTY_DEFAULT
    assert rows["on_robot_stop"] == f"`{preset.ON_ROBOT_STOP_ALL}`"
    assert f"`{preset.ON_ROBOT_STOP_CONTINUE}`" in text
    earliest = protocol.GO_WINDOW_MIN + preset.GO_SEND_ALLOWANCE
    assert f"{earliest:g}–{protocol.GO_WINDOW_MAX:g} s" in text, "the allowed lead_time + start_offset"
    assert f"{protocol.LEAD_TIME_MIN:g}–{protocol.LEAD_TIME_MAX:g}" in text
    assert f"TCP {protocol.AGENT_PORT}" in text and f"`127.0.0.1:{protocol.CONSOLE_PORT}`" in text
    # the typed commands of the text mode
    paragraph = next(part for part in text.split("\n\n") if part.startswith("명령은 "))
    commands = re.findall(r"^  (\w+)", programs["show_console.py"].TEXT_HELP, flags=re.MULTILINE)
    assert len(commands) >= 9
    for command in commands:
        assert re.search(rf"`{command}[ `]", paragraph), f"the text-mode paragraph must name the command {command}"


def test_show_protocol_tables_match_the_wire_protocol(show_code):
    sources, programs = show_code
    protocol, http, console = sources["show_protocol"], sources["show_http"], sources["show_console"]
    timing = sources["ConductorTiming"]
    text = show_section()
    rows = {}
    for cells in marked_rows(text, SHOW_PROTOCOL_TABLE):
        request = re.fullmatch(r"`(GET|POST) (/\w+)(\?[^`]*)?`", cells[0])
        assert request, f"protocol table: write the request as `METHOD /path`: {cells[0]}"
        assert request.group(2) not in rows, f"protocol table: {request.group(2)} has two rows"
        rows[request.group(2)] = (request.group(1), request.group(3), cells[1], cells[2])
    paths = {value for name, value in vars(protocol).items() if name.startswith("PATH_")}
    assert set(rows) == paths, "the protocol table has one row per path of an agent"
    # the methods are the ones the agent routes
    routed = dict(
        (getattr(protocol, name), method)
        for method, name in re.findall(r'\("(GET|POST)", (PATH_\w+),', inspect.getsource(programs["show_agent.py"]))
    )
    assert set(routed) == paths, "the scan of show_agent.py no longer finds the agent's routes"
    refused_without_challenge = requests_refused_without_a_challenge(
        protocol, {path: row[0] for path, row in rows.items()}
    )
    assert set(protocol.CHALLENGE_PATHS) < refused_without_challenge, "a heartbeat needs a challenge too"
    for path, (method, query, signed, challenge) in rows.items():
        assert method == routed[path], f"{path} is a {routed[path]} request"
        # what the agent's verifier does with a request that carries none, not a list of paths
        assert challenge.startswith("필요") == (path in refused_without_challenge), f"{path}: its challenge"
        assert challenge.startswith("필요") or challenge == "없음", f"{path}: write 필요 or 없음"
        # the clock exchange is the one request without signature headers; its answer is what is signed
        assert signed.startswith("있음") == (path != protocol.PATH_TIME), f"{path}: whether the request is signed"
        # the clock exchange is the one question whose answer is signed for a random text of the question; every
        # other answer, a status too, is tied to its request by the answer's signature
        assert (query is not None) == (path == protocol.PATH_TIME)
    assert rows[protocol.PATH_TIME][1].startswith(f"?{protocol.QUERY_TIME_NONCE}=")
    assert "`mac`" in rows[protocol.PATH_TIME][2], "the answer of the clock exchange carries the MAC"
    assert rows[protocol.PATH_STATUS][2] == "있음", "a status question is a signed request like any other"
    assert "가진 것을 실음" in rows[protocol.PATH_HEARTBEAT][3], "a console asks for no challenge before a heartbeat"
    assert protocol.PATH_HEARTBEAT not in protocol.CHALLENGE_PATHS, "the paths a console asks a challenge for first"
    for header in (
        protocol.HEADER_MAC,
        protocol.HEADER_SESSION,
        protocol.HEADER_COUNTER,
        protocol.HEADER_ANSWER_MAC,
        protocol.HEADER_PROTOCOL,
    ):
        assert f"`{header}`" in text
    for field in (protocol.FIELD_CHALLENGE, protocol.FIELD_CONSOLE_NONCE, protocol.FIELD_NONCE):
        assert f"`{field}`" in text
    # what the status signature and the random text of a status question were is gone from code and chapter
    for name in ("HEADER_STATUS_MAC", "QUERY_STATUS_NONCE", "status_mac", "status_nonce"):
        assert not hasattr(protocol, name), f"show_protocol.{name} is back: the chapter says it was taken out"
    assert "X-Show-Status-Mac" not in text and "/status?" not in text and "상태 MAC" not in text
    # every refusal of the protocol with its HTTP status
    refusals = {
        (error.status, error.code)
        for error in vars(protocol).values()
        if inspect.isclass(error) and issubclass(error, protocol.ProtocolError)
    }
    codes = {value for name, value in vars(protocol).items() if name.startswith("ERROR_")}
    assert {code for _, code in refusals} == codes
    for status, code in refusals:
        assert f"| {status} | `{code}` |" in text, f"the refusal table must have the row {status} {code}"
    # the times and limits the paragraphs around the table state in words
    lifetime = f"{protocol.CHALLENGE_LIFETIME:g}"
    statements = (
        f"({protocol.CHALLENGE_PERIOD:g}초마다 새것)",
        f"에이전트가 {protocol.CHALLENGE_LIFETIME:g}초 안에 낸 것이 아니면",
        f"본문이 {protocol.MAX_REQUEST_BYTES}바이트를 넘음",
        f"헤더가 {http.MAX_HEADER_COUNT}줄 또는 {http.MAX_HEAD_BYTES}바이트를 넘음",
        f"전체 {http.MAX_CONNECTIONS}개, 주소 하나에서 {http.MAX_CONNECTIONS_PER_PEER}개까지",
        f"연결을 연 뒤 {http.HEAD_TIMEOUT:g}초 안에",
        f"{http.IDLE_TIMEOUT:g}초 조용한 연결은 닫습니다",
        f"({http.OPEN_FILE_LIMIT}까지)",
        f"{console.TOO_MANY_PAGES_STATUS}와 `code: {console.ERROR_TOO_MANY_PAGES}`",
        # the chain of the heartbeats
        f"낸 때부터 {protocol.CHALLENGE_LIFETIME:g}초까지만 콘솔이 있다는 표시로 셉니다",
        f"{lifetime}초가 넘은 챌린지면 그 {lifetime}초가 끝난 때(이미 지난 때)까지만 세고",
        f"{challenge_memory(protocol):g}초가 넘어 잊은 챌린지",
        # what a page tells the console of itself, and the refusal inside a stream that had begun
        f"자기 id(`{console.CLIENT_QUERY}`",
        f"그 id(`{console.PREVIOUS_QUERY}`)도",
        f"`{console.EVENT_REFUSED}` 이벤트 하나로",
    )
    for statement in statements:
        assert statement in text, f"the protocol paragraphs must say: {statement}"
    assert http.MAX_BODY_BYTES == protocol.MAX_REQUEST_BYTES
    # the stop side of the protocol takes no challenge, and the paragraph no longer says a heartbeat takes none
    assert "정지 쪽 요청(`/stop`, `/disarm`, `/cancel`)에는 챌린지가 없습니다" in text
    assert "하트비트에는 챌린지가 없" not in text
    # the answers an agent signs: the two MACs are what the paragraph says they are
    key, agent, request_mac, body = bytes(range(32)), "robot1", "ab" * 32, b'{"state":"IDLE"}'
    digest = hashlib.sha256(body).hexdigest()

    def mac(*parts: str) -> str:
        return hmac.new(key, "\n".join(parts).encode("utf-8"), hashlib.sha256).hexdigest()

    signed_text = (
        "`answer`, 로봇 이름, 그 요청의 `X-Show-Mac`, 응답의 상태 코드, 응답 본문의 sha256, 응답이 헤더에 실은 프로토콜"
        " 버전을 줄바꿈으로 이은 것"
    )
    assert f"서명하는 글은 {signed_text}" in one_line(text)
    own = str(protocol.PROTOCOL_VERSION)
    assert protocol.answer_mac(key, agent, request_mac, 409, body) == mac(
        "answer", agent, request_mac, "409", digest, own
    )
    assert protocol.answer_mac(key, agent, request_mac, 409, body, 7) == mac(
        "answer", agent, request_mac, "409", digest, "7"
    )
    # the request's signed text and the clock answer's end with the version too
    request_text = "메서드, 경로, **로봇 이름**, 세션 id, 카운터, 본문의 sha256, 프로토콜 버전을 줄바꿈으로 이은 것"
    assert f"서명하는 글은 {request_text}" in one_line(text)
    assert protocol.canonical_string("post", "/arm", agent, "s1", 3, body, version=7) == "\n".join(
        ["POST", "/arm", agent, "s1", "3", digest, "7"]
    )
    assert protocol.time_mac(key, agent, "ab" * 16, 1.5, 2.5, version=7) == mac(
        "time", agent, "ab" * 16, repr(1.5), repr(2.5), "7"
    )
    assert "`mac`은 `time`, 로봇 이름, `n`, 두 시각, 응답이 실은 프로토콜 버전에 대한 HMAC |" in text
    signed_refusals = re.search(r"받아들였든 거부했든\(([\d, ]+)도\)", text)
    assert signed_refusals, "the paragraph names the refusals an agent signs"
    named = signed_refusals.group(1).split(", ")
    assert str(protocol.BadMacError.status) not in named, "a wrong MAC gets no signed answer"
    assert str(protocol.ProtocolVersionError.status) in named, "the refusal of another version is signed"
    verifier = protocol.RequestVerifier(key, agent=agent)
    signer = protocol.RequestSigner(key, agent=agent)
    stop_headers, stop_body = signer.stop_request()
    version = {protocol.HEADER_PROTOCOL: str(protocol.PROTOCOL_VERSION)}
    for status in (200, *map(int, named)):
        signed = verifier.answer_headers("POST", protocol.PATH_STOP, stop_headers, stop_body, status, body)
        assert set(signed) == {protocol.HEADER_PROTOCOL, protocol.HEADER_ANSWER_MAC}, f"{status}: a signed answer"
        assert signer.check_answer("POST", protocol.PATH_STOP, stop_headers, status, signed, body)
        assert not signer.check_answer("POST", protocol.PATH_STOP, stop_headers, status, version, body)
    wrong = {**stop_headers, protocol.HEADER_MAC: request_mac}
    unsigned = verifier.answer_headers("POST", protocol.PATH_STOP, wrong, stop_body, 401, body)
    assert unsigned == version, "401 is not signed, and names the agent's version all the same"
    # the refusals of a server that could not read the request leave without the request, so nothing can sign them
    unread = set(re.findall(r"self\._send\(\s*(\d{3}),(?:(?!request=)[^)])*close=True", inspect.getsource(http)))
    listed = re.search(r"요청을 읽기 전의 거부\(([\d, ]+)\)", text)
    assert listed and unread == set(listed.group(1).split(", ")), f"unsigned refusals of the server: {sorted(unread)}"
    # a status question is a signed request of the session, so the answer's MAC ties a status to its question:
    # the answer to one status question is none to the next
    assert "상태 질문 `GET /status`도 세션의 서명한 요청이므로(카운터가 물을 때마다 다름)" in one_line(text)
    session_headers, session_body = signer.session_request(verifier.challenge())
    opened = verifier.open_session("POST", protocol.PATH_SESSION, session_headers, session_body, agent_idle=True)
    signer.adopt({protocol.FIELD_SESSION: opened.session})
    first, second = (signer.headers("GET", protocol.PATH_STATUS) for _ in range(2))
    answered = verifier.answer_headers("GET", protocol.PATH_STATUS, first, b"", 200, body)
    assert signer.check_answer("GET", protocol.PATH_STATUS, first, 200, answered, body)
    assert not signer.check_answer("GET", protocol.PATH_STATUS, second, 200, answered, body), "a recorded status"
    conductor = sources["show_conductor"]
    assert conductor.NOT_THE_AGENTS_ANSWER.startswith("an answer came that its agent did not sign")
    assert "`an answer came that its agent did not sign`" in text
    assert conductor.unsigned_refusal_text(409).startswith("HTTP status 409, not signed by the agent (")
    assert "`HTTP status N, not signed by the agent (...)`" in one_line(text)
    assert "서명 없는 `stale`로는 명령을 다시 보내지 않습니다" in one_line(text)
    # the version: its header, who is version 0, what an agent answers another version, what the stop does
    version_statements = (
        f"헤더 `{protocol.HEADER_PROTOCOL}: {protocol.PROTOCOL_VERSION}`을 싣습니다",
        "보내는 쪽은 자기 버전을 헤더에 적고 그 값을 서명하는 글의 마지막 줄에 넣습니다",
        "받는 쪽은 그 메시지가 헤더에 실은 버전으로 MAC을 확인합니다",
        "(`01`, 열 자리 수, 숫자가 아닌 글, 한 줄에 값이 둘 실린 `1, 1`) 버전 0으로 세고 MAC도 0으로 확인합니다",
        f"버전이 자기와 다르면 {protocol.ProtocolVersionError.status} `{protocol.ERROR_PROTOCOL}`로 거부하고",
        f"(본문의 `{protocol.FIELD_PROTOCOL}`이 에이전트의 버전, 응답은 서명함)",
        "헤더가 바뀐 요청은 MAC이 틀린 요청이라 서명 없는"
        f" {protocol.BadMacError.status} `{protocol.ERROR_BAD_MAC}`을 받고",
        f"`POST {protocol.PATH_STOP}`은 버전을 보지 않고 따릅니다",
        "MAC이 맞아도 버전이 다른 응답은 측정에 쓰지 않습니다",
        f"`{protocol.version_mismatch_text('N')}`",
        "버전은 `show_protocol.PROTOCOL_VERSION`이며",
        # the body of a heartbeat refused as stale
        f"하트비트의 `{protocol.ERROR_STALE}` 거부는 본문에 에이전트의 상태(`{protocol.FIELD_STATUS}`:",
        # the console's time limits bound a whole exchange
        f"(아래 시간 표의 값: 명령 {timing.request_timeout:g}초, 하트비트·상태·시계 교환 {timing.poll_timeout:g}초,"
        f" 정지 {timing.stop_timeout:g}초)",
    )
    for statement in version_statements:
        assert statement in one_line(text), f"the protocol paragraphs must say: {statement}"
    # what counts as no version, as the paragraph lists it
    assert protocol.protocol_version(version) == protocol.PROTOCOL_VERSION
    for no_version in (None, "01", "1234567890", "x1", "1, 1"):
        headers = {} if no_version is None else {protocol.HEADER_PROTOCOL: no_version}
        assert protocol.protocol_version(headers) == 0, f"{no_version!r} is no version"
    assert protocol.protocol_version({protocol.HEADER_PROTOCOL: "123456789"}) == 123456789
    # A request whose version header was taken out on the way is one nobody signed: no signed 426, nothing used
    # up, and a stop of that kind is not followed either, while the same stop as it was signed is.
    stripped = {name: value for name, value in signer.headers("GET", protocol.PATH_STATUS).items()}
    del stripped[protocol.HEADER_PROTOCOL]
    with pytest.raises(protocol.BadMacError):
        verifier.verify("GET", protocol.PATH_STATUS, stripped)
    stripped_stop = {name: value for name, value in stop_headers.items() if name != protocol.HEADER_PROTOCOL}
    with pytest.raises(protocol.BadMacError):
        verifier.verify_stop("POST", protocol.PATH_STOP, stripped_stop, stop_body)
    assert verifier.verify_stop("POST", protocol.PATH_STOP, stop_headers, stop_body).session is None
    # a console that really speaks another version signed for it: the signed 426 names the agent's version
    other = protocol.PROTOCOL_VERSION + 1
    status_headers = signer.headers("GET", protocol.PATH_STATUS)
    spoken = {
        **status_headers,
        protocol.HEADER_PROTOCOL: str(other),
        protocol.HEADER_MAC: protocol.sign(
            key,
            "GET",
            protocol.PATH_STATUS,
            agent,
            status_headers[protocol.HEADER_SESSION],
            int(status_headers[protocol.HEADER_COUNTER]),
            version=other,
        ),
    }
    with pytest.raises(protocol.ProtocolVersionError) as refusal:
        verifier.verify("GET", protocol.PATH_STATUS, spoken)
    assert refusal.value.reply()[protocol.FIELD_PROTOCOL] == protocol.PROTOCOL_VERSION
    # the page's signs of life, as the paragraph on the page's requests states them
    page = SHOW_PAGE_SCRIPT.read_text(encoding="utf-8")
    period = int(re.search(r"^  const ALIVE_PERIOD_MS = (\d+);$", page, flags=re.MULTILINE).group(1)) / 1000
    console_source = inspect.getsource(console)
    assert 'route("POST", "/api/alive", self._alive)' in console_source and 'fetch("/api/alive"' in page
    assert f"{period:g}초마다 `POST /api/alive`(토큰과 페이지 id의 헤더 `{console.CLIENT_HEADER}`" in one_line(text)
    assert (
        '"silenced": self.pages.alive(' in console_source
        and '"silence_limit": self.pages.silence_limit' in console_source
    )
    assert f"`silenced`와 `silence_limit`({console.PAGE_SILENCE_LIMIT:g})이 있습니다" in one_line(text)


def test_show_section_states_the_stop_mark_as_the_code_has_it(show_code):
    """A start command that a stop of its console overtook: the keys, the refusal and what the agent remembers."""
    sources, _ = show_code
    protocol, supervisor = sources["show_protocol"], sources["show_supervisor"]
    text = one_line(show_section())
    # a refusal the agent's table of other answers does not list is a 409
    status = sources["show_agent"]._REFUSAL_STATUS.get(supervisor.REFUSED_STOPPED, 409)
    assert status == 409
    mark = protocol.StopMark("0123456789abcdef", 3)
    assert set(mark.fields()) == {protocol.FIELD_CONSOLE, protocol.FIELD_STOPS}
    # a console that runs signs one command at most four times (two session requests, the command, the command
    # again after `stale`) and asks the status before each of the last two
    timing = sources["show_conductor"].ConductorTiming()
    gave_up = 4 * timing.request_timeout + 2 * timing.poll_timeout
    for statement in (
        f"본문에 `{protocol.FIELD_CONSOLE}`(콘솔이 시작할 때 만든 무작위 id)과"
        f" `{protocol.FIELD_STOPS}`(콘솔이 지금까지 요청한 정지의 수)를 싣습니다",
        "명령은 운영자가 그 명령을 누른 때의 수를, 정지는 자신을 포함한 수를 싣습니다",
        f"(메모리에만. 콘솔이 {supervisor.MAX_STOP_CONSOLES}개를 넘으면"
        f" 정지한 지 {supervisor.STOP_COUNT_LIFETIME:g}초가 지난 것부터 잊음)",
        f"에이전트는 그 횟수를 적어도 {supervisor.STOP_COUNT_LIFETIME:g}초 동안 기억함",
        "녹화해 둔 다른 콘솔의 정지를 아무리 많이 다시 보내도 그동안은 밀려나지 않음",
        "그 콘솔의 정지에 실려 온 가장 큰 `stops`보다 작음",
        "둘째 콘솔에서 눌렀으면 몇 초 동안 로봇을 지켜보고",
        f"새 세션·정지 요청을 {protocol.MAX_NONCES}개 더 받아들이면",
        f"요청 {protocol.MAX_NONCES}개가 더 쌓인 뒤의 녹화된 정지",
        f"돌고 있는 콘솔은 정지 횟수를 본 뒤 약 {gave_up:g}초 안에 그만두므로",
        "제어하는 콘솔이 이미 보낸 명령을 막지 않습니다",
        "이 경우에는 하트비트가 끊겨도 로봇이 스스로 멈추리라고 기대할 수 없습니다",
        f"그보다 작은 수를 실은 시작 쪽 명령을 {status} `{supervisor.REFUSED_STOPPED}`로 거부합니다",
        "(하트비트가 되풀이하는 GO는 받지 않을 뿐이고, 그 하트비트에는 200으로 답함)",
        "정지의 수는 정지를 처리 순서에 넣기 전에 적으므로",
        "`/disarm`과 `/cancel`은 막지 않습니다",
        f"| {status} | `{supervisor.REFUSED_STOPPED}` |"
        " 콘솔이 이 명령을 만든 뒤에 요청한 정지를 에이전트가 이미 받았음",
        f"에이전트는 자기가 받은 정지보다 먼저 만든 명령을 {status} `{supervisor.REFUSED_STOPPED}`로 거부합니다"
        '(아래 "콘솔과 에이전트 사이의 프로토콜"의 "정지 표식")',
    ):
        assert statement in text, statement
    # the sentence the operator reads when a stop overtook an Arm or a GO is the agent's own
    refusal = "This console asked for a stop after it made this command; the command was not carried out."
    assert refusal in inspect.getsource(supervisor.Supervisor._carry_out) and refusal in text
    # the paragraph and the bullet that safety rule 2 points to are there
    raw = show_section()
    assert "\n**콘솔과 에이전트 사이의 프로토콜" in raw and "\n- **정지 표식:**" in raw
    # a count stays far longer than a command made before its stop can still be taken
    assert supervisor.STOP_COUNT_LIFETIME >= 10 * protocol.CHALLENGE_LIFETIME
    # the last of those requests leaves one command limit before the console gives up, is taken while its
    # challenge lasts and waits for its turn
    last_carried_out = gave_up - timing.request_timeout + protocol.CHALLENGE_LIFETIME + supervisor.COMMAND_TIMEOUT
    assert last_carried_out < supervisor.STOP_COUNT_LIFETIME
    # the commands the rule names are the ones the agent holds against a stop, and no others
    assert supervisor.Supervisor.START_COMMANDS == ("check", "prepare", "arm", "go", "rebroadcast")
    assert "시작 쪽 명령(`/check`, `/prepare`, `/arm`, `/go`, 하트비트가 되풀이하는 GO)과 정지는" in text
    # the count is noted before the stop is queued, and held against a command when its turn has come
    submit = inspect.getsource(supervisor.Supervisor.submit)
    assert submit.index("self._remember_stop(name, mark)") < submit.index("self._commands.put(slot)")
    assert "self._followed_stops.came_after(mark)" in inspect.getsource(supervisor.Supervisor._carry_out)
    # the console writes into a start command the count its call took, not the count of the moment it is sent
    conductor = sources["show_conductor"].ShowConductor
    for method in (conductor._idle_command, conductor.arm, conductor.go):
        source = inspect.getsource(method)
        assert "stops_before = self._stops_so_far()" in source and source.count("self._made_at(stops_before)") == 1
        assert "self._made_at(self." not in source
    assert "_made_at" not in inspect.getsource(conductor._send_command)


def test_show_safety_rules_state_what_the_code_does(show_code):
    sources, _ = show_code
    protocol, http, console = sources["show_protocol"], sources["show_http"], sources["show_console"]
    timing, safety = sources["ConductorTiming"], sources["DanceSafetyConfig"]
    text = show_section()
    rules = safety_rules(text)
    assert sorted(rules) == list(range(1, 9))
    # 2: a stop is not given up after a number of attempts, and an unconfirmed one ends the heartbeats
    assert not hasattr(timing, "stop_attempts") and "세 번까지" not in text
    stop = rules[2]
    assert "정지는 확인될 때까지 계속 보냅니다" in stop
    assert (
        f"{timing.stop_period:g}초 간격으로 다시 보내고(시도마다 {timing.stop_timeout:g}초까지 기다림, 횟수 제한 없음)"
        in stop
    )
    assert f"버튼은 {timing.stop_wait:g}초 안에 돌아오고" in stop
    assert "정지가 확인되지 않은 로봇에는 하트비트를 보내지 않습니다" in stop
    assert "`--on-link-loss continue`로 시작했으면 이 대비책이 없습니다" in stop
    # what ends a stop loop: the agent's own answer, a status without a dance process, the end of the console. A
    # Check or Prepare no longer does: it is refused while the stop is open
    conductor, supervisor = sources["show_conductor"], sources["show_supervisor"]
    assert "새 점검·준비를 보내 받아들여지거나" not in text and "_release_stop" not in inspect.getsource(conductor)
    refusal = inspect.getsource(conductor.ShowConductor._idle_command)
    assert "self._stop_problem(loop)" in refusal and "was not sent." in refusal
    problems = inspect.getsource(conductor.ShowConductor._stop_problem)
    assert "STOP_OPEN_AGAIN" in problems and "STOP_NOT_CONFIRMED" in problems
    assert "그 로봇의 점검과 준비도 보내지 않고 거부합니다" in stop
    assert "확인으로 치는 것은 에이전트가 서명한 응답뿐입니다" in stop
    assert "서명이 없거나 틀린 `200`은 응답이 없는 것과 똑같이 다룹니다" in stop
    # the console's log lines of a stop, as the code writes them
    for line in (
        "NO ANSWER TO THE STOP YET",
        "THE STOP WAS REFUSED",
        "THE STOP IS OPEN AGAIN",
    ):
        assert line in inspect.getsource(conductor) and f"`{line}`" in stop, f"rule 2 quotes the log line: {line}"
    assert "THE STOP DID NOT REACH THE AGENT" not in inspect.getsource(conductor)
    # a refusal nobody signed is no refusal of the agent
    assert "서명 없는 거부는 누가 보냈는지 알 수 없으므로 답이 없는 것으로 적습니다" in stop
    assert "refused = error.verified" in inspect.getsource(conductor.ShowConductor._stop_request)
    # a new attempt begins on its pace and ends at its limit, whatever its request does
    assert "새 시도는 앞 시도의 요청이 끝났든 아니든 제 간격에 시작하고" in stop
    assert f"{timing.stop_timeout:g}초 안에 답이 없는 시도는 그 요청이 무엇을 하고 있든" in stop
    assert "no answer within {self.timing.stop_timeout:g} s" in inspect.getsource(conductor)
    # pressing STOP ALL again begins no attempt of its own, and the row says "beyond its time limit" only when true
    assert "전체 정지를 여러 번 눌러도 시도의 간격은 그대로입니다" in stop
    assert f"새 정지의 첫 시도는 곧바로 나가고 그 뒤로는 {timing.stop_period:g}초마다 하나입니다" in stop
    round_code = inspect.getsource(conductor.ShowConductor._stop_round)
    assert "begin = last or now >= loop.next_attempt" in round_code and "pressed" not in round_code
    held_up = (
        "no further stop can be sent for now: every request sent so far is still under way, the oldest beyond its"
        f" time limit of {timing.stop_timeout:g} s"
    )
    begin_code = inspect.getsource(conductor.ShowConductor._begin_stop_attempt)
    assert "the oldest" in begin_code and "min(crew.under_way, default=now) >= self.timing.stop_timeout" in begin_code
    assert f"가장 오래된 요청이 시한 {timing.stop_timeout:g}초를 넘겼을 때만 카드에 `{held_up}`가 나옵니다" in stop
    # a command that was called before a stop is not sent after it; what was on its way is followed by the stop
    assert "정지 전에 누른 명령은 정지 뒤에 나가지 않습니다" in stop
    source = inspect.getsource(conductor)
    assert 'subject = f"{name}: a stop arrived" if name else "A stop arrived"' in source
    assert 'raise ConductorError(f"{subject}; the {what} was not sent.")' in source
    for what, method in (("Check", "_idle_command"), ("Prepare", "_idle_command"), ("Arm", "arm"), ("GO", "go")):
        code = inspect.getsource(getattr(conductor.ShowConductor, method))
        assert "stops_before = self._stops_so_far()" in code.split("with self._command_lock:")[0], (
            f"{method} takes the stop count before it waits for its turn"
        )
        assert "self._refuse_after_stop(stops_before, " in code
        robot = "<로봇>: a" if method == "_idle_command" else "A"
        assert f"`{robot} stop arrived; the {what} was not sent.`" in stop, f"rule 2 quotes the refusal of a {what}"
    taken_back = "A stop arrived while the Arm was sent: no show is armed."
    assert taken_back in source and f"`{taken_back}`" in stop
    assert "Every robot was sent the stop again." in source and "Every robot was sent the stop again.`" in stop
    assert "시작 취소와 ARM 해제는 정지 뒤에도 보냅니다" in stop
    for still_sent in ("cancel", "disarm"):
        assert "_refuse_after_stop" not in inspect.getsource(getattr(conductor.ShowConductor, still_sent))
    # the threads of a stop exist from the console's start: per robot the loop, the workers, the session's one
    assert "정지에 쓰는 스레드는 콘솔이 시작할 때 모두 만들어 둡니다" in stop
    threads_per_robot = 1 + timing.stop_workers + 1
    assert (
        f"로봇마다 {SMALL_NUMBERS[threads_per_robot]} 개입니다: 시도를 시작하고 시한을 세는 스레드 하나, 새 연결로"
        f" 보내는 스레드 {SMALL_NUMBERS[timing.stop_workers]}, 세션의 연결로 보내는 스레드 하나" in stop
    )
    started = inspect.getsource(conductor.ShowConductor.start)
    for target in ("self._stop_loop", "self._stop_worker", "range(1, self.timing.stop_workers + 1)"):
        assert target in started, f"ShowConductor.start no longer makes the stop threads: {target}"
    stop_path = "".join(
        inspect.getsource(getattr(conductor.ShowConductor, name))
        for name in ("stop_all", "_stop_round", "_begin_stop_attempt", "_end_late_stop_attempts")
    )
    assert "threading.Thread(" not in stop_path, "a stop starts no thread"
    assert "스레드를 새로 만들지 않고 이 스레드들을 깨우기만 하므로" in stop
    assert "이 스레드를 하나라도 시작하지 못한 콘솔은 뜨지 않습니다" in stop
    cannot_start = "The console cannot start: "
    assert cannot_start in started and f"(`error: {cannot_start}...`, 종료 코드 1)" in stop
    assert "시작한 뒤 콘솔이 스레드를 새로 만드는 것은 GO를 보낼 때뿐이고" in stop
    assert "콘솔의 페이지 서버가 그 연결을 받을 스레드를 만들 수 있어야 합니다" in stop
    assert "class _Server(ThreadingHTTPServer)" in inspect.getsource(http), "one thread per connection"
    # the line removed with the threads that were started at a stop
    assert "NO THREAD COULD BE STARTED" not in inspect.getsource(conductor) and "NO THREAD COULD BE STARTED" not in text
    # the direct stop of the agent's request thread says what it did
    direct = inspect.getsource(supervisor.Supervisor._stop_directly)
    assert "no signal was sent" in direct and "The stop is kept and applied" in direct
    assert "신호는 보내지 않고 정지를 기억해 두었다가" in stop
    # an answered stop that the status contradicts is opened again
    grace = timing.stop_contradiction - protocol.STOP_KILL_AFTER
    assert grace > 0.0
    assert f"{timing.stop_contradiction:g}초(강제 종료의 {protocol.STOP_KILL_AFTER:g}초 + {grace:g}초)가 지나도" in stop
    # only the dance process the answer showed is watched; a reopened stop is named differently on the card
    assert "그 에이전트의 상태가 **같은** 댄스 프로세스가 남아 있다고 하면 콘솔은 그 정지를 다시 엽니다" in stop
    assert "응답에 댄스 프로세스가 없었던 정지(쉬는 로봇에 누른 정지)는 지켜보지 않습니다" in stop
    watch = inspect.getsource(conductor.ShowConductor._hold_stop_answer_to_the_status)
    assert "_dance_process(status) != loop.watched" in watch and "protocol.FIELD_CONTROLLER) is False" in watch
    assert "still reports the same dance process" in watch
    assert "`its agent answered the stop N s ago and still reports the same dance process (...)`" in stop
    assert conductor.STOP_OPEN_AGAIN.startswith("its stop is open again: ") and "`its stop is open again: ...`" in stop
    assert f"{protocol.STOP_KILL_AFTER:g}초 뒤 강제로 끝냅니다(SIGKILL)" in stop
    # the agent's request thread signals itself before a console gives the request up
    assert timing.stop_timeout > supervisor.STOP_COMMAND_TIMEOUT
    assert f"주 스레드가 {supervisor.STOP_COMMAND_TIMEOUT:g}초 안에 정지를 넘겨받지 못하면" in stop
    assert f"챌린지의 유효 시간 {protocol.CHALLENGE_LIFETIME:g}초가 더해질 뿐입니다" in stop
    default = f"{protocol.LINK_LOSS_TIMEOUT_DEFAULT:.1f}초"
    assert f"춤추는 중과 준비(자세 이동) 중에는 기본 {default} 뒤" in stop
    assert f"카운트다운 중에는 {protocol.PRE_START_SILENCE_LIMIT:.1f}초 뒤" in stop
    # 3: the posture move of a Prepare is under the link rule whatever the option says; the option gives the
    # software fallback up, also for a stop that cannot arrive
    link = rules[3]
    assert f"준비의 시작 자세 이동 중에는 `--link-loss-timeout`({default}) 조용하면 이동을 멈추고" in link
    assert "점검(드라이런)과 READY로 서 있는 동안은 이 규칙에 들지 않습니다" in link
    assert "이 옵션은 춤에만 해당하고" in link
    assert "정지 요청이 닿지 않는 로봇도 하트비트가 끊겨서 멈추지 않습니다" in link
    assert f"그 페이지가 {console.PAGE_SILENCE_LIMIT:g}초 넘게 멈추거나, 운영 PC가 잠들어도 로봇이 멈춥니다" in link
    assert "같은 탭에서 새로 고치는 것은 끊긴 것으로 보지 않습니다" in link
    assert f"새 페이지가 붙은 뒤 {console.RELOAD_WINDOW:g}초 안에 이전 페이지가 닫힌 경우" in link
    # a heartbeat vouches for its console no longer than its challenge lasts
    bound = protocol.CHALLENGE_LIFETIME + protocol.LINK_LOSS_TIMEOUT_DEFAULT
    assert "하트비트는 에이전트의 응답이 콘솔에 닿고 있어야 세어집니다" in link
    assert f"{protocol.CHALLENGE_LIFETIME:g}초 + `--link-loss-timeout` (기본 {bound:g}초) 안에 춤이 멈춥니다" in link
    assert f"{timing.robot_silence_limit:g}초 동안 응답이 없는 그 로봇을 잃은 것으로 보고" in link
    # a heartbeat refused as stale is the agent's signed answer and counts as one
    stale = f"({protocol.StaleChallengeError.status} `{protocol.ERROR_STALE}`)"
    assert f"챌린지가 오래되어 거부된 하트비트의 응답{stale}도 에이전트가 서명한 응답이고" in link
    assert "서명한 응답이고 상태와 새 챌린지를 싣습니다" in link
    assert callable(protocol.stale_heartbeat_status)
    # the exceptions of a reload (the page paragraph has the detail)
    for statement in (
        "페이지가 이미 세 개 열려 있을 때의 새로 고침은 이어받기가 아니어서",
        "콘솔이 이전 페이지가 닫힌 것을 먼저 알아챈 새로 고침도 ARMED에서 Arm을 풀 수 있으며",
        "탭의 값을 간직하지 못하는 브라우저(제어하는 페이지가 배너로 알림)에서는 새로 고침이 탭을 닫은 것과 같습니다",
        f"복제한 탭이 붙은 지 {console.RELOAD_WINDOW:g}초 안에 원래 탭이 닫히면 콘솔은 그것을 새로 고침으로 보고",
    ):
        assert statement in link, f"rule 3 must name the exception of a reload: {statement}"
    # 4: a robot is lost by its silence, counted in the time the console itself ran
    lost = rules[4]
    assert f"{timing.robot_silence_limit:g}초 동안 응답하지 않으면 콘솔이 나머지 로봇과 음악을 멈춥니다" in lost
    assert "이 침묵은 콘솔이 깨어 있던 시간으로 셉니다" in lost
    assert f"규칙을 볼 때마다({timing.tick_period:g}초 간격)" in lost
    assert f"지난번에 본 뒤로 흐른 시간을 {timing.silence_step_limit:g}초까지만 더합니다" in lost
    assert f"아무리 길어도 {timing.silence_step_limit:g}초로만 세고" in lost
    stalls = int(timing.robot_silence_limit / timing.silence_step_limit) + 1
    assert f"자꾸 멈추는 콘솔도 {SMALL_NUMBERS[stalls]} 번 멈춘 뒤에는 알아챕니다" in lost
    assert timing.silence_step_limit == 2 * protocol.HEARTBEAT_PERIOD < timing.robot_silence_limit
    assert not hasattr(timing, "sleep_limit") and "돌지 못한 것으로 앎" not in text
    count = inspect.getsource(conductor.ShowConductor._count_silence)
    assert "min(max(gap, 0.0), self.timing.silence_step_limit)" in count and "robot.silence += step" in count
    for rule in ("_follow_show", "_arm_lost"):
        assert "robot.silence > self.timing.robot_silence_limit" in inspect.getsource(
            getattr(conductor.ShowConductor, rule)
        ), f"{rule} no longer reads the counted silence"
    assert "ARMED의 쇼도 같은 침묵으로 로봇을 잃으면 Arm이 풀립니다" in lost
    # 6: every way a GO fails ends in a stop of every robot
    go = rules[6]
    assert f"{timing.go_timeout:g}초 안에 답이 없거나" in go and "그 GO를 보낼 스레드를 만들지 못했거나" in go
    assert timing.go_timeout == timing.request_timeout + timing.poll_timeout
    go_code = inspect.getsource(conductor.ShowConductor.go)
    assert 'raise ConductorError(f"GO failed ({problem}). Every robot was sent a stop.")' in go_code
    assert "self.stop_all(STOP_GO_FAILED, problem)" in go_code
    assert "`GO failed (...). Every robot was sent a stop.`" in go
    # 5: what a scheduled start guarantees, and what it does not
    start = rules[5]
    assert "늦게 시작하는 일은 없습니다" not in text
    assert "춤 명령은 시작 시각 전에 나가지 않고" in start
    assert f"{1000 * safety.max_start_delay:g} ms 넘게 늦게 시작하면(`--max-start-delay`)" in start
    assert "`first_command_delay_s`" in start and "잃은 시간은 따라잡지 않습니다" in start
    assert f"슬립 한계(기본 {1000 * safety.schedule_slip_limit():g} ms)" in start
    # 8: no more than the protocol gives. What a device on the path cannot do, and each thing it still can
    network = rules[8]
    assert "서명하지 않습니다" not in network.split("할 수 있는 것")[0], "the clock answers are signed now"
    cannot, can = network.split("**할 수 없는 것:**")[1].split("**할 수 있는 것:**")
    for statement in (
        "요청을 지어내기",
        "다른 로봇이 따르게 하기",
        f"{protocol.CHALLENGE_LIFETIME:g}초가 넘은 뒤에 따르게 하기",
        "같은 요청을 두 번 따르게 하기",
        "그 측정이 밝힌 불확도보다 크게 옮기기",
        f"{protocol.CLOCK_EXCHANGES}번 중 {protocol.CLOCK_MIN_VALID}번이 남지 않으면",
        "에이전트 대신 답하기",
        "맞지 않는 `200`을 응답이 없는 것으로 봄",
        "정지를 확인된 것으로 만들거나",
        "녹화해 둔 상태를 대신 넘길 수 없음",
        "붙잡아 둔 하트비트로 콘솔이 조용해진 뒤에도 로봇을 계속 춤추게 하기",
        f"낸 때부터 {protocol.CHALLENGE_LIFETIME:g}초까지만 콘솔이 있는 것으로 셈",
        f"{protocol.CHALLENGE_LIFETIME:g}초 + `--link-loss-timeout`, 기본 {bound:g}초 안에 춤이 멈춤",
        # the version is signed: a changed header is a wrong MAC, not another version
        f'버전 헤더(`{protocol.HEADER_PROTOCOL}`)를 바꾸거나 떼어 "버전이 다름"을 지어내기',
        "버전은 요청, 응답, 시계 응답의 서명에 들어감",
        f"에이전트가 따르지 않고 서명 없는 {protocol.BadMacError.status}로 답하며",
        "에이전트가 따른 명령에 대해 에이전트가 서명한 거부를 받아 내거나, 카드에 버전 문구를 띄울 수 없음",
    ):
        assert statement in cannot, f"rule 8 must say what the signing prevents: {statement}"
    for statement in (
        "통신을 막기",
        "늦추기",
        "서명 없는 거부로 바꾸기",
        "`replay` 거부를 원래 응답 대신 넘기기",
        "녹화된 정지 요청이 같은 로봇에 한 번 더",
        "암호화하지 않으므로",
        # what an answer nobody signed can still do; a changed version header is a blocked message, a stop included
        "콘솔은 서명 없는 응답에서 상태 코드만 받고",
        "명령을 다시 보내라는 말도 받지 않음",
        "버전 헤더를 바꾸거나 떼는 것은 그 메시지를 막는 것과 같습니다",
        f"정지 요청도 그 시도는 따르지 않고(서명 없는 {protocol.BadMacError.status})",
        "**응답을 잃은 명령은 실행되지 않은 명령이 아닙니다**",
        "응답 없음이나 서명 없는 거부를 봅니다",
        "조금 전까지 응답하던 로봇에 이 문구가 뜨면 망 안의 기기를 의심하고 로봇과 다음 상태를 봅니다",
        "응답을 한 바이트씩 흘려도 콘솔의 요청마다 전체 시한이 있어",
    ):
        assert statement in can, f"rule 8 must name the limit: {statement}"
    assert "서명에 들어 있지 않음" not in text and "서명하는 글에 들어 있지 않습니다" not in text
    # the version is the last line of every signed text: the request's, the answer's and the clock answer's
    assert list(inspect.signature(protocol.canonical_string).parameters) == [
        *("method", "path", "agent", "session_id", "counter", "body", "version")
    ]
    assert list(inspect.signature(protocol.answer_mac).parameters) == [
        *("key", "agent", "request_mac", "status", "body", "version")
    ]
    assert list(inspect.signature(protocol.time_mac).parameters)[-1] == "version"
    # the console's words for an unsigned 401 on a command, whatever the agent did with the request
    send = inspect.getsource(conductor.ShowConductor._send_command)
    assert "if error.status == protocol.BadMacError.status:" in send and "NOT_THIS_CONSOLES_ROBOT" in send
    # limits the section stated before the protocol closed them are not listed as something a device can do
    for closed in (
        "늦게 넘겨진 하트비트는 그대로 받아들여집니다",
        "에이전트의 응답은 서명하지 않으므로",
        "거짓 상태를 보일 수 있습니다",
    ):
        assert closed not in text, f"the show subsection still states a limit that is gone: {closed}"
    assert "전용 유선망은 그대로 필요합니다" in network
    # a stop takes no challenge; a heartbeat without a current one is refused (the protocol table's test sends one)
    assert protocol.PATH_STOP not in protocol.CHALLENGE_PATHS
    # the page limit and the reason for it
    assert f"**{'세'} 개까지**" in text and console.PAGE_LIMIT == 3
    assert http.MAX_CONNECTIONS_PER_PEER > 2 * console.PAGE_LIMIT, "a browser's six connections fit the limit"


def test_show_subsection_quotes_the_page_as_it_is(show_code):
    sources, _ = show_code
    page = re.sub(r'"\s*\+\s*"', "", SHOW_PAGE_SCRIPT.read_text(encoding="utf-8"))
    text = one_line(show_section())
    lifetime = f"{sources['show_protocol'].CHALLENGE_LIFETIME:g}"
    for sentence in PAGE_TEXTS_QUOTED:
        assert sentence in page, f"the page no longer says: {sentence}"
        # the page fills the time in; the subsection quotes the sentence with the protocol's value
        quoted = sentence.replace("{seconds}", lifetime)
        assert quoted in text, f"the show subsection must quote the page: {quoted}"
    # the console's own lines the subsection quotes in English
    console = (DEPLOY_DIR / "show_console.py").read_text(encoding="utf-8")
    conductor = (DEPLOY_DIR / RUNTIME_PACKAGE / "show_conductor.py").read_text(encoding="utf-8")
    exit_line = "NO ANSWER TO THE STOP FROM"
    assert exit_line in console and f"`{exit_line} <로봇>, and the console sends none after it ended." in text
    assert "THE STOP DID NOT REACH" not in console and "THE STOP DID NOT REACH" not in text
    # the line and the wait before it belong to a console that is interrupted, in both modes; a quit has neither
    program = sources["show_console"]
    assert "    except KeyboardInterrupt:\n        _stop_and_report(conductor)\n" in inspect.getsource(program.main)
    assert "_stop_and_report" not in inspect.getsource(program.run_text_console)
    assert f"{program.EXIT_WAIT:g}초까지 더 시도한 뒤 `{exit_line}" in text
    assert "텍스트 모드의 `quit`과 입력의 끝은 이 3초와 이 줄 없이 끝납니다" in text
    # the refusal of a command names which of the two an open stop is
    assert "its stop is open again" in conductor and "다시 연 정지는 `... its stop is open again ...`" in text
    assert "agent speaks protocol" in protocol_source()
    assert "`agent speaks protocol N, this console 1: update both`" in text
    assert "GO failed (" in conductor and "`GO failed (...). Every robot was sent a stop.`" in text
    assert "it may still be carried out" in conductor and "it may still be carried out" in text
    assert "its stop is not confirmed" in conductor and "its stop is not confirmed" in text
    assert "was not sent." in conductor and "The Check was not sent." in text


def test_show_page_paragraph_states_the_reload_rule_of_the_console(show_code):
    """The controller's place goes to the same tab loaded again and to no other page."""
    sources, _ = show_code
    console = sources["show_console"]
    text = one_line(show_section())
    page = SHOW_PAGE_SCRIPT.read_text(encoding="utf-8")
    assert "sessionStorage" in page and "`sessionStorage`" in text
    for statement in (
        "**같은 탭에서 새로 고치면**",
        f"붙은 지 {console.RELOAD_WINDOW:g}초 안이면 자리를 넘깁니다",
        "**다른 탭은 이어받지 않습니다.**",
        "**복제한 탭은 별개의 페이지입니다.**",
        f"복제한 탭이 붙은 지 {console.RELOAD_WINDOW:g}초 안에 원래 탭이 닫힌 경우만",
        f"새 페이지가 붙은 뒤 {console.RELOAD_WINDOW:g}초가 넘도록 이전 페이지가 닫히지 않았거나",
        "ARMED에서는 그 사이에 Arm이 풀릴 수 있습니다",
    ):
        assert statement in text, f"the page paragraph must say: {statement}"
    assert "1초 안에 다시 붙은 그 페이지가 제어를 이어받고" not in text, (
        "the rule of before: any page that came in time"
    )

    def pages(now: list[float], attached: list[bool]):
        return console.PageRegistry(attached.append, now=lambda: now[0])

    # another tab that opened a moment before the controlling page closed: nobody controls
    now, attached = [100.0], []
    registry = pages(now, attached)
    registry.attach("controller-1")
    now[0] += 0.5 * console.RELOAD_WINDOW
    registry.attach("another-tab-1")
    registry.detach("controller-1")
    assert not registry.is_controller("another-tab-1") and attached == [True, False]
    # the same tab loaded again names the page it was, and takes its place without the operator ever leaving
    now, attached = [100.0], []
    registry = pages(now, attached)
    registry.attach("controller-1")
    now[0] += 0.5 * console.RELOAD_WINDOW
    registry.attach("reloaded-1", "controller-1")
    registry.detach("controller-1")
    assert registry.is_controller("reloaded-1") and attached == [True]
    # a copy of the tab that has been open for longer than the window is not a reload
    now, attached = [100.0], []
    registry = pages(now, attached)
    registry.attach("controller-1")
    registry.attach("duplicate-1", "controller-1")
    now[0] += 1.5 * console.RELOAD_WINDOW
    registry.detach("controller-1")
    assert not registry.is_controller("duplicate-1") and attached == [True, False]


def test_show_page_paragraph_states_the_signs_of_life_of_the_controlling_page(show_code):
    """A controlling page that stands still counts as closed, although its stream stays open."""
    sources, _ = show_code
    console = sources["show_console"]
    text = one_line(show_section())
    page = re.sub(r'"\s*\+\s*"', "", SHOW_PAGE_SCRIPT.read_text(encoding="utf-8"))
    period = int(re.search(r"^  const ALIVE_PERIOD_MS = (\d+);$", page, flags=re.MULTILINE).group(1)) / 1000
    limit = console.PAGE_SILENCE_LIMIT
    assert "setInterval(sendAlive, ALIVE_PERIOD_MS)" in page, "the signs come from a timer of the page's own thread"
    for statement in (
        "**제어하는 페이지는 살아 있다는 표시를 보내야 합니다.**",
        f"자기 주 스레드에서 {period:g}초마다 콘솔에 표시를 보내고 (`POST /api/alive`)",
        f"콘솔은 {console.PAGE_CHECK_PERIOD:g}초마다 그 표시가 언제 왔는지 봅니다",
        f"제어하는 페이지의 표시가 {limit:g}초 넘게 없으면 콘솔은 그 페이지를 **닫힌 페이지와 똑같이** 다룹니다",
        "보기만 하는 페이지는 표시를 보내지 않으며 이 규칙에 들지 않습니다",
        "텍스트 모드에는 페이지가 없으므로 이 규칙도 없습니다",
        f"(콘솔이 한 번 볼 때 {console.PAGE_LONGEST_STEP:g}초까지만 더함)",
        f"제어를 막 넘겨받은 페이지는 첫 표시까지 {limit:g}초를 온전히 받습니다",
        "닫힌 것으로 본 페이지는 표시를 다시 보내기 전에는 자리를 받지 못합니다",
        "**쇼 동안 제어하는 탭을 열어 두고 맨 앞에 둡니다.**",
        f"가려진 탭의 타이머를 {limit:g}초 넘게 늦추는 브라우저에서는",
        f"이벤트 스트림만 여는 스크립트는 {limit:g}초 뒤 자리를 잃습니다",
    ):
        assert statement in text, f"the page paragraph must say: {statement}"
    assert "멈춘 페이지는 콘솔이 알아채지 못합니다" not in text
    # the line the console prints, and the banner of the page that comes back
    source = inspect.getsource(console)
    printed = "gave no sign of life for {self.pages.silence_limit:g} s"
    assert printed in source and 'print(f"page: {line}")' in source
    assert f"`page: the controlling page (<id>) gave no sign of life for {limit:g} s (...): it counts as closed" in text
    banner = "이 페이지가 {limit} s 넘게 멈춰 있었습니다({time}에 확인)."
    assert banner in page and banner.format(limit=f"{limit:g}", time="…") in text

    # the rule itself, on a clock of the test
    def pages(now: list[float], attached: list[bool]):
        return console.PageRegistry(attached.append, now=lambda: now[0])

    def looks(registry, now: list[float], seconds: float) -> list[str]:
        dropped = []
        for _ in range(round(seconds / console.PAGE_CHECK_PERIOD)):
            now[0] += console.PAGE_CHECK_PERIOD
            dropped.append(registry.check())
        return [page for page in dropped if page is not None]

    # a controller without signs is taken for closed after the limit, not before; a watcher never is
    now, attached = [100.0], []
    registry = pages(now, attached)
    registry.attach("controller-1")
    registry.attach("watcher-1")
    assert looks(registry, now, limit) == [] and attached == [True]
    assert looks(registry, now, 2 * console.PAGE_CHECK_PERIOD) == ["controller-1"] and attached == [True, False]
    assert registry.is_silenced("controller-1") and not registry.is_controller("controller-1")
    assert looks(registry, now, 3 * limit) == [], "a page that watches gives no signs and is not dropped"
    # no free place for the page that stood still until it gave a sign of life again
    registry.promote(idle=True)
    assert registry.is_controller("watcher-1")
    # signs of life keep the place, and a console that stood still itself finds no living page silent
    now, attached = [100.0], []
    registry = pages(now, attached)
    registry.attach("controller-1")
    for _ in range(round(3 * limit / period)):
        now[0] += period
        registry.alive("controller-1")
        assert registry.check() is None
    now[0] += 10 * limit
    assert registry.check() is None and registry.is_controller("controller-1") and attached == [True]


def test_show_agent_start_paragraph_names_the_refusals_of_the_code(show_code):
    """An agent holds its dance options to the runtime's own check before anybody is asked anything."""
    sources, programs = show_code
    agent = programs["show_agent.py"]
    text = one_line(show_section())
    # one source of truth: the runtime's check, of the options run_dance.py makes of the same command line
    agent_check = inspect.getsource(agent.check_dance_options)
    assert "session.check_options(run_dance.dance_options(args), state_rate=args.state_rate)" in agent_check
    session = inspect.getsource(sources["dance_session"].DanceSession.check_options)
    for quoted in ("--speed-scale must be between 0.05 and 1.", "is not a number."):
        assert quoted in session and quoted in text, f"the runtime's refusal the paragraph quotes: {quoted}"
    assert "`--max-start-delay is not a number.`" in text
    # the rules on values with which no run can succeed are the runtime's too: the agent holds no copy
    assert "must be" not in agent_check, "the agent has a rule of its own on a dance option again"
    for rule in (
        "--posture-duration must be more than 0 and finite.",
        "--stage-half-size must be more than 0 in x and y.",
        "--state-rate must be more than 0 and finite.",
        "--lead-time must be at least 0 and finite.",
    ):
        assert rule in session and f"`{rule}`" in text, f"the runtime's rule the paragraph quotes: {rule}"
    for name in ("max-loop-delay", "max-state-age"):
        # the two share one line of the check, which writes the option's name from the field's
        assert f"`--{name} must be more than 0.`" in text and f'"{name.replace("-", "_")}"' in session
    assert "\"--{name.replace('_', '-')} must be more than 0.\"" in session
    assert "`run_dance.py`를 직접 실행해도 같은 문장과 종료 코드 2로 끝납니다" in text
    assert (
        "댄스 옵션에 대한 에이전트만의 규칙은 바로 위의 거부 (`--yes`, `--audio`와 그 옵션, `--` 앞에 없이 뒤에만 쓴"
        " `--enable-motion`)뿐입니다" in text
    )
    own = inspect.getsource(agent.resolve_dance_arguments)
    assert own.count("raise ValueError(") == 3 and "if parsed.enable_motion and not enable_motion:" in own
    assert "이 두 값을 받습니다" not in text, "run_dance.py no longer takes what the agent refused alone"
    assert "춤이 남지 않는 옵션도" not in text, "the interim checks of the agent are gone"
    assert "정책 없는 번들의 `--mode control`은 종료 코드 1입니다" in text


def test_show_records_name_the_keys_the_runtime_writes(show_code):
    sources, _ = show_code
    recorder = importlib.import_module(f"{RUNTIME_PACKAGE}.state_recorder")
    section = dance_section()
    # the five phase names of a state record, the countdown of a show among them
    for phase in recorder.PHASES:
        assert f"`{phase}`" in section, f"the record paragraph must name the phase {phase}"
    session = inspect.getsource(sources["dance_session"])
    conductor = inspect.getsource(sources["show_conductor"])
    for key in ("first_command_delay_s", "step0_delay_s", "stream_opened_before_s"):
        assert f'"{key}"' in session and f"`{key}`" in section, f"schedule block: {key}"
    for key in ("first_command_delay_s", "max_slip_s", "carried_s", "output_latency_s", "scheduled_minus_target_s"):
        assert f'"{key}"' in conductor and key in show_section(), f"sync table: {key}"
    tool = (DEPLOY_DIR / "tools" / "analyze_dance_run.py").read_text(encoding="utf-8")
    assert '"start_delay"' in tool and "start_delay" in section
