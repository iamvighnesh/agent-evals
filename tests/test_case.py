from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_evals.case import AnswerMatches, Criterion, load_case
from tests.conftest import CASE_1, ROOT

VALID = """\
id: demo/case-one
agent: demo
description: A demo case.
question: Why?
scenario: default
checks:
  - id: says-why
    type: answer_matches
    criterion: accuracy
    description: Says why.
    patterns: ['because']
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "case.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_case_parses_checks_by_type(tmp_path: Path) -> None:
    case = load_case(write(tmp_path, VALID))

    [check] = case.checks
    assert isinstance(check, AnswerMatches)
    assert check.criterion is Criterion.ACCURACY
    assert check.scope == "answer"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("type: answer_matches", "type: answer_contains"),
        ("criterion: accuracy", "criterion: style"),
        ("patterns: ['because']", "patterns: []"),
        ("patterns: ['because']", "patterns: ['because']\n    scop: answer"),
        ("id: says-why", "id: Says Why"),
    ],
)
def test_load_case_rejects_invalid_checks(tmp_path: Path, old: str, new: str) -> None:
    with pytest.raises(ValidationError):
        load_case(write(tmp_path, VALID.replace(old, new)))


def test_load_case_rejects_duplicate_check_ids(tmp_path: Path) -> None:
    checks = VALID.split("checks:\n", 1)[1]

    with pytest.raises(ValueError, match="duplicate check ids: says-why"):
        load_case(write(tmp_path, VALID + checks))


def test_case_1_is_valid() -> None:
    case = load_case(CASE_1)

    assert case.id == "hpc-ops-agent/rl-sweep-1-pending"
    assert {c.criterion for c in case.checks} == set(Criterion) - {Criterion.SCOPE}


@pytest.mark.parametrize(
    ("versions", "agent_version", "covered"),
    [
        ("", None, True),
        ("", "0.1.0", True),
        ("<0.2.0", "0.1.0", True),
        ("<0.2.0", "0.2.0", False),
        (">=0.2.0", "0.3.0", True),
        (">=0.2.0", None, False),
        (">=0.2.0", "not-a-version", False),
    ],
)
def test_case_covers_agent_versions(
    tmp_path: Path, versions: str, agent_version: str | None, covered: bool
) -> None:
    case = load_case(write(tmp_path, VALID + f"agent_versions: '{versions}'\n"))

    assert case.covers(agent_version) is covered


def test_load_case_rejects_an_invalid_version_range(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="not a valid version specifier"):
        load_case(write(tmp_path, VALID + "agent_versions: 'about 0.2'\n"))


@pytest.mark.parametrize("path", sorted((ROOT / "cases").glob("*/*.yaml")), ids=lambda p: p.stem)
def test_every_case_file_loads(path: Path) -> None:
    case = load_case(path)

    assert case.id == f"{path.parent.name}/{path.stem}"
