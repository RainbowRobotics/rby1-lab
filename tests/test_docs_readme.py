# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The README names every registered task, and the relative links of the README and the project documents resolve.

The task table is the external developer's index of the project: a task registered without a row is invisible to
them, and a row without a registration points them at nothing. A link must name an existing file or directory, and
its ``#anchor``, where it points into a Markdown file, must name a heading of that file by GitHub's anchor rule.
"""

import re
import unicodedata
from pathlib import Path
from urllib.parse import unquote

import pytest

pytestmark = pytest.mark.unit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
README = PROJECT_ROOT / "README.md"

TASK_TABLE_HEADER = "| 태스크 ID | 내용 |"
TASK_PREFIX = "Rby1Lab-"

CI_WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
DEPLOY_TESTS = PROJECT_ROOT / "deploy" / "tests"
SHOW_TESTS = "test_show_*.py"
"""The show tests of the runtime suite (``deploy/tests``)."""
BUNDLE_MODE_VARIABLE = "RBY1_REACH_BUNDLE_MODE"
BUNDLE_MODE_FIXTURES = (
    "bundle_dir",
    "contract",
    "trace",
    "workspace",
    "policy",
    "dynamics",
    "kinematics",
    "position_bundle",
)
"""Fixtures of ``deploy/tests/conftest.py`` that read the Reach bundle, which is what the bundle mode chooses."""

LINKED_DOCUMENTS = (
    README,
    PROJECT_ROOT / "docs" / "mdp.md",
    PROJECT_ROOT / "docs" / "reach_implementation.md",
    PROJECT_ROOT / "docs" / "urdf_update_plan.md",
)
"""Documents whose relative links must resolve: the README and the documents maintained with it."""

_FENCED_BLOCK = re.compile(r"^```.*?^```", re.DOTALL | re.MULTILINE)
_INLINE_CODE = re.compile(r"`[^`\n]*`")
_MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
_HTML_SOURCE = re.compile(r"<(?:img|a)\b[^>]*?\b(?:src|href)=\"([^\"]+)\"")
_URL_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_HEADING = re.compile(r"^#{1,6}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$", re.MULTILINE)
_LINK_TEXT = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")


def readme_task_ids(text: str) -> list[str]:
    """Task ids in the first column of the README's task table, in row order."""
    lines = text.splitlines()
    start = lines.index(TASK_TABLE_HEADER)
    ids = []
    # the separator row follows the header; the table ends at the first line that is not a row
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        first_cell = line.split("|")[1].strip()
        match = re.fullmatch(r"`([^`]+)`", first_cell)
        assert match, f"README task table row without a task id in backticks: {line!r}"
        ids.append(match.group(1))
    return ids


def relative_links(text: str) -> list[tuple[str, str]]:
    """``(path, anchor)`` of the Markdown and HTML links in ``text`` that point into the repository.

    ``path`` is empty for an in-page link and ``anchor`` is empty without one. Code blocks and inline code are left
    out: paths there are commands, not links.
    """
    text = _INLINE_CODE.sub("", _FENCED_BLOCK.sub("", text))
    targets = _MARKDOWN_LINK.findall(text) + _HTML_SOURCE.findall(text)
    path_and_anchor = (target.partition("#") for target in targets if not _URL_SCHEME.match(target))
    return [(path, unquote(anchor)) for path, _, anchor in path_and_anchor]


def relative_link_targets(text: str) -> list[str]:
    """Files and directories the links of ``text`` name, without their anchors and without in-page links."""
    return [path for path, _ in relative_links(text) if path]


def github_anchor(heading: str) -> str:
    """Anchor GitHub gives a heading.

    GitHub lower-cases the rendered heading, keeps only letters, marks, numbers, ``_``, ``-`` and spaces, and turns each
    space into ``-``. The rendered heading keeps the text of inline code and the text of a link.
    """
    rendered = _LINK_TEXT.sub(r"\1", heading).lower()
    kept = (char for char in rendered if char in " -" or unicodedata.category(char)[0] in "LMN" or char == "_")
    return "".join(kept).replace(" ", "-")


def heading_anchors(text: str) -> set[str]:
    """Anchors of the headings of a Markdown text; a repeated anchor is numbered from ``-1``, as GitHub does."""
    anchors: set[str] = set()
    for match in _HEADING.finditer(_FENCED_BLOCK.sub("", text)):
        base = anchor = github_anchor(match.group(1))
        repeat = 0
        while anchor in anchors:
            repeat += 1
            anchor = f"{base}-{repeat}"
        anchors.add(anchor)
    return anchors


def test_readme_lists_every_registered_task():
    """The README task table holds exactly the registered tasks, each once."""
    import gymnasium as gym

    import rby1_lab.tasks  # noqa: F401

    registered = {task_id for task_id in gym.registry if task_id.startswith(TASK_PREFIX)}
    documented = readme_task_ids(README.read_text(encoding="utf-8"))
    duplicates = sorted({task_id for task_id in documented if documented.count(task_id) > 1})
    assert not duplicates, f"README task table lists {duplicates} more than once."
    lacking, unregistered = sorted(registered - set(documented)), sorted(set(documented) - registered)
    assert not lacking, f"README task table lacks the registered tasks {lacking}."
    assert not unregistered, f"README task table lists tasks that are not registered: {unregistered}."


@pytest.mark.parametrize("document", LINKED_DOCUMENTS, ids=lambda path: path.relative_to(PROJECT_ROOT).as_posix())
def test_relative_links_resolve(document):
    """Every relative link of the document names a file or directory of the repository."""
    targets = relative_link_targets(document.read_text(encoding="utf-8"))
    assert targets, f"{document.name} has no relative links: the link pattern no longer matches it."
    missing = [target for target in targets if not (document.parent / target).exists()]
    assert not missing, f"{document.relative_to(PROJECT_ROOT)} links to missing files: {missing}"


@pytest.mark.parametrize("document", LINKED_DOCUMENTS, ids=lambda path: path.relative_to(PROJECT_ROOT).as_posix())
def test_link_anchors_name_headings(document):
    """Every ``#anchor`` of the document's links into Markdown files names a heading there, so renaming one fails."""
    broken = []
    for path, anchor in relative_links(document.read_text(encoding="utf-8")):
        target = (document.parent / path) if path else document
        if not anchor or target.suffix != ".md" or not target.is_file():
            continue
        if anchor not in heading_anchors(target.read_text(encoding="utf-8")):
            broken.append(f"{path}#{anchor}")
    assert not broken, f"{document.relative_to(PROJECT_ROOT)} links to anchors that no heading has: {broken}"


def test_link_scan_skips_code_and_urls():
    """Paths in code, external URLs and in-page anchors are not links into the repository."""
    text = (
        '[a](docs/a.md#part) ![b](figures/b.png) <img src="c.png" width="9">\n'
        "[web](https://example.com/x.md) [anchor](#section) `[not](code.md)`\n"
        "```bash\n[also not](fenced.md)\n```\n"
    )
    assert relative_link_targets(text) == ["docs/a.md", "figures/b.png", "c.png"]
    assert relative_links(text) == [("docs/a.md", "part"), ("figures/b.png", ""), ("", "section"), ("c.png", "")]


def test_heading_anchors_follow_github():
    """Punctuation and code marks drop out, spaces become hyphens, a repeated heading is numbered, code is skipped."""
    text = (
        "# 1. Reach\n## 엔드 이펙터(EE)의 위치\n## 임피던스 제어 경로 (`Rby1Lab-Deploy-Reach`)\n"
        "### Joint velocity\n### Joint velocity\n## [링크](x.md) 제목 ##\n```bash\n# not a heading\n```\n"
    )
    assert heading_anchors(text) == {
        "1-reach",
        "엔드-이펙터ee의-위치",
        "임피던스-제어-경로-rby1lab-deploy-reach",
        "joint-velocity",
        "joint-velocity-1",
        "링크-제목",
    }


def test_ci_runs_the_show_tests_once_for_each_python():
    """The second run of the runtime suite differs from the first by the Reach bundle alone, which no show test
    reads: repeating them there doubles the job's time for nothing, so that step leaves them out."""
    steps = re.split(r"^      - ", CI_WORKFLOW.read_text(encoding="utf-8"), flags=re.MULTILINE)
    runs = [step for step in steps if re.search(r"^\s+run: uv run pytest\b", step, flags=re.MULTILINE)]
    assert len(runs) == 2, "the runtime job runs the suite once for each Reach bundle mode"
    first, second = (re.search(r"run: (uv run pytest.*)$", step, flags=re.MULTILINE).group(1) for step in runs)
    assert BUNDLE_MODE_VARIABLE not in runs[0] and first == "uv run pytest", "the first run is the whole suite"
    assert f"{BUNDLE_MODE_VARIABLE}: impedance" in runs[1]
    assert second == f"uv run pytest --ignore-glob='tests/{SHOW_TESTS}'"
    # what makes that right: no show test depends on the bundle mode
    show_tests = sorted(DEPLOY_TESTS.glob(SHOW_TESTS))
    assert len(show_tests) >= 11
    for path in show_tests:
        source = path.read_text(encoding="utf-8")
        assert BUNDLE_MODE_VARIABLE not in source, f"{path.name} reads the bundle mode"
        arguments = set(re.findall(r"^def test_\w+\(([^)]*)\)", source, flags=re.MULTILINE))
        used = {name.strip().split(":")[0] for text in arguments for name in text.split(",")}
        assert used.isdisjoint(BUNDLE_MODE_FIXTURES), f"{path.name} uses a fixture of the Reach bundle"
    readme = README.read_text(encoding="utf-8")
    assert f"`--ignore-glob='tests/{SHOW_TESTS}'`" in readme, "the README says what the CI's second run leaves out"
