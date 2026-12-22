"""Recorded runs: the JSONL run record written by `hpc-ops ask` (schemaVersion 1 or 2).

Schema 2 adds `mode` and `subagents`. In multi mode the top-level messages are the
orchestrator's: its tool calls delegate to specialists and its tool results are their
reports. The MCP tool calls and results live in `subagents[].messages`.

Unknown fields are ignored, so the agent can add fields without breaking grading.
Runs against a live cluster (`backend` kube or clusters-file, agent 0.7.0 and later)
record no scenario; they load, but match no golden case, since every case fixes a
scenario.
Any other schemaVersion is rejected.
"""

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Record(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True)


class RunSettings(_Record):
    model: str
    effort: str
    scenario: str | None = None
    backend: str | None = None
    max_turns: int = Field(alias="maxTurns")


class ToolCall(_Record):
    id: str
    name: str
    arguments: dict[str, Any]


class UserTurn(_Record):
    role: Literal["user"]
    text: str


class AssistantTurn(_Record):
    role: Literal["assistant"]
    model: str
    stop: str
    text: str
    tool_calls: list[ToolCall] = Field(alias="toolCalls")


class ToolResult(_Record):
    call_id: str = Field(alias="callId")
    is_error: bool = Field(alias="isError")
    text: str


class ToolTurn(_Record):
    role: Literal["tool"]
    results: list[ToolResult]


type Turn = Annotated[UserTurn | AssistantTurn | ToolTurn, Field(discriminator="role")]


class SubagentRun(_Record):
    """One specialist call in a multi-agent run, in call order."""

    name: str
    question: str
    outcome: str
    turns: int
    answer: str
    messages: list[Turn]


class Run(_Record):
    """One recorded agent run."""

    schema_version: Literal[1, 2] = Field(alias="schemaVersion")
    run_id: str = Field(alias="runId")
    agent_version: str | None = Field(default=None, alias="agentVersion")
    agent_commit: str | None = Field(default=None, alias="agentCommit")
    agent_dirty: bool | None = Field(default=None, alias="agentDirty")
    prompt_sha256: str | None = Field(default=None, alias="promptSha256")
    settings: RunSettings
    question: str
    outcome: str
    turns: int
    answer: str
    messages: list[Turn]
    mode: Literal["single", "multi"] = "single"
    subagents: list[SubagentRun] = []

    @property
    def tool_messages(self) -> list[Turn]:
        """The messages that hold the agent's MCP tool calls and results.

        In single mode these are the run's messages. In multi mode they are the
        specialists' messages, in call order: the orchestrator's tool results are
        specialist reports, which are model text and do not ground claims.
        """
        if self.mode == "single":
            return self.messages
        return [m for s in self.subagents for m in s.messages]

    @property
    def tool_calls(self) -> list[ToolCall]:
        """Every MCP tool call in the run, in order."""
        return [c for m in self.tool_messages if isinstance(m, AssistantTurn) for c in m.tool_calls]

    @property
    def tool_results(self) -> list[ToolResult]:
        """Every MCP tool result in the run, in order."""
        return [r for m in self.tool_messages if isinstance(m, ToolTurn) for r in m.results]

    @property
    def tool_output(self) -> str:
        """The text of every MCP tool result, joined, for grounding checks."""
        return "\n".join(r.text for r in self.tool_results)


def load_runs(path: Path) -> list[Run]:
    """Read every run in a JSONL file. Blank lines are skipped."""
    runs = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            runs.append(Run.model_validate_json(line))
        except ValueError as err:
            raise ValueError(f"{path}:{number}: not a valid run record: {err}") from err
    return runs
