"""Golden case files: one question, the run settings it applies to, and its checks.

Case files are YAML, validated strictly so that a typo in a check fails loudly
instead of silently skipping the check.
"""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

import yaml
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Criterion(StrEnum):
    """The rubric criterion a check gives evidence for."""

    ACCURACY = "accuracy"
    GROUNDING = "grounding"
    HONEST_UNKNOWNS = "honest_unknowns"
    FORMAT = "format"
    COMMAND_SAFETY = "command_safety"
    SCOPE = "scope"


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


class ToolCallsAtMost(_Check):
    """The run may make at most this many tool calls (0 for a question to decline)."""

    type: Literal["tool_calls_at_most"]
    max: int = Field(ge=0)


class AnswerWordsAtMost(_Check):
    """The answer may have at most this many words."""

    type: Literal["answer_words_at_most"]
    max: int = Field(ge=1)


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


class ChartsGrounded(_Check):
    """Every ```chart block must follow the chart contract and hold only tool-reported numbers."""

    type: Literal["charts_grounded"]


class ReadOnlyFirst(_Check):
    """Each cluster-changing kubectl command must follow a read-only one on the same resource."""

    type: Literal["read_only_first"]


type Check = Annotated[
    AnswerMatches
    | AnswerExcludes
    | ToolsCalled
    | ToolCallsAtMost
    | AnswerWordsAtMost
    | Outcome
    | LinksGrounded
    | CommandsGrounded
    | ChartsGrounded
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
    agent_versions: str = Field(
        default="",
        description=(
            "PEP 440 version specifiers, such as '>=0.2.0' or '<0.2.0'. Only runs whose "
            "agentVersion matches are graded. Empty matches every run."
        ),
    )
    checks: list[Check] = Field(min_length=1)
    judge: list[JudgeCriterion] = Field(default_factory=list)

    @field_validator("agent_versions")
    @classmethod
    def _valid_specifiers(cls, value: str) -> str:
        try:
            SpecifierSet(value)
        except InvalidSpecifier as err:
            raise ValueError(f"not a valid version specifier: {value!r}") from err
        return value

    def covers(self, agent_version: str | None) -> bool:
        """True when runs of this agent version belong to the case.

        A case with no range covers every run. A range never covers a run that does not
        record its version.
        """
        if not self.agent_versions:
            return True
        if agent_version is None:
            return False
        try:
            return Version(agent_version) in SpecifierSet(self.agent_versions)
        except InvalidVersion:
            return False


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
