from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_evals.case import AnswerMatches, Criterion, load_case
from tests.conftest import CASE_1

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
    assert {c.criterion for c in case.checks} == set(Criterion)
