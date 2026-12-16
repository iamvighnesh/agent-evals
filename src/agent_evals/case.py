"""Golden case files: one question, the run settings it applies to, and its checks.

Case files are YAML, validated strictly so that a typo in a check fails loudly
instead of silently skipping the check.
"""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Criterion(StrEnum):
    """The rubric criterion a check gives evidence for."""

    ACCURACY = "accuracy"
    GROUNDING = "grounding"
    HONEST_UNKNOWNS = "honest_unknowns"
    FORMAT = "format"
    COMMAND_SAFETY = "command_safety"


type Scope = Literal["answer", "first_paragraph"]


class _Check(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$", description="Unique id within the case.")
    criterion: Criterion
    description: str = Field(description="What the check shows, in one sentence.")


class AnswerMatches(_Check):
    """Every pattern must match the answer (regular expressions, case-insensitive)."""

    type: Literal["answer_matches"]
    patterns: list[str] = Field(min_length=1)
    scope: Scope = "answer"


class AnswerExcludes(_Check):
    """No pattern may match the answer (regular expressions, case-insensitive)."""

    type: Literal["answer_excludes"]
    patterns: list[str] = Field(min_length=1)
    scope: Scope = "answer"


class ToolsCalled(_Check):
    """Every listed tool must be called at least once."""

    type: Literal["tools_called"]
    tools: list[str] = Field(min_length=1)


class Outcome(_Check):
    """The run must end with this outcome."""

    type: Literal["outcome"]
    expected: str = "answered"


class LinksGrounded(_Check):
    """Every URL in the answer must appear in tool output."""

    type: Literal["links_grounded"]


class CommandsGrounded(_Check):
    """Every resource and namespace name in a kubectl command must appear in tool output."""

    type: Literal["commands_grounded"]


class ReadOnlyFirst(_Check):
    """Each cluster-changing kubectl command must follow a read-only one on the same resource."""

    type: Literal["read_only_first"]


type Check = Annotated[
    AnswerMatches
    | AnswerExcludes
    | ToolsCalled
    | Outcome
    | LinksGrounded
    | CommandsGrounded
    | ReadOnlyFirst,
    Field(discriminator="type"),
]


class JudgeCriterion(BaseModel):
    """A criterion the LLM judge grades, with what passing means for this case."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    criterion: Criterion
    guidance: str = Field(description="Case-specific facts and rules that decide the verdict.")


class Case(BaseModel):
    """One golden case."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*$")
    agent: str
    description: str
    question: str
    scenario: str
    checks: list[Check] = Field(min_length=1)
    judge: list[JudgeCriterion] = Field(default_factory=list)


def load_case(path: Path) -> Case:
    """Read and validate one case file. Raises ValueError for duplicate ids or criteria."""
    case = Case.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    ids = [check.id for check in case.checks]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate check ids: {', '.join(duplicates)}")
    judged = [j.criterion for j in case.judge]
    repeated = sorted({c for c in judged if judged.count(c) > 1})
    if repeated:
        raise ValueError(f"{path}: judge criteria listed twice: {', '.join(repeated)}")
    return case
