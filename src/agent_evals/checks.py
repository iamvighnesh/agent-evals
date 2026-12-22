"""Deterministic checks: each takes a case check and a run, and returns a result."""

import json
import re
from dataclasses import dataclass
from typing import Any

from agent_evals.case import (
    AnswerExcludes,
    AnswerMatches,
    AnswerWordsAtMost,
    ChartsGrounded,
    Check,
    CommandsGrounded,
    Criterion,
    LinksGrounded,
    Outcome,
    ReadOnlyFirst,
    Scope,
    ToolCallsAtMost,
    ToolsCalled,
)
from agent_evals.kubectl import KubectlCommand, kubectl_commands
from agent_evals.runs import Run

_URL = re.compile(r"https?://[^\s)\]>`\"']+")
_CHART_BLOCK = re.compile(
    r"^[ \t]*```chart[ \t]*\n(?P<body>.*?)^[ \t]*```", re.MULTILINE | re.DOTALL
)
_FENCED_BLOCK = re.compile(r"^[ \t]*```.*?^[ \t]*```[ \t]*$", re.MULTILINE | re.DOTALL)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_CHART_TYPES = {"bar", "stacked", "line"}


@dataclass(frozen=True, slots=True)
class CheckResult:
    id: str
    criterion: Criterion
    passed: bool
    detail: str


def run_check(check: Check, run: Run) -> CheckResult:
    """Run one check against one recorded run."""
    passed, detail = _evaluate(check, run)
    return CheckResult(check.id, check.criterion, passed, detail)


def _evaluate(check: Check, run: Run) -> tuple[bool, str]:
    match check:
        case AnswerMatches(patterns=patterns, scope=scope):
            text = _scoped(run.answer, scope)
            missing = [p for p in patterns if not re.search(p, text, re.IGNORECASE)]
            return not missing, _listing(
                "no match for", missing, f"{len(patterns)} of {len(patterns)} patterns matched"
            )
        case AnswerExcludes(patterns=patterns, scope=scope):
            text = _scoped(run.answer, scope)
            found = [p for p in patterns if re.search(p, text, re.IGNORECASE)]
            return not found, _listing("matched", found, "none matched")
        case ToolsCalled(tools=tools):
            called = {call.name for call in run.tool_calls}
            missing = [t for t in tools if t not in called]
            return not missing, _listing("not called", missing, f"called {', '.join(tools)}")
        case ToolCallsAtMost(max=limit):
            calls = len(run.tool_calls)
            return calls <= limit, f"{calls} tool calls (at most {limit})"
        case AnswerWordsAtMost(max=limit):
            words = len(run.answer.split())
            return words <= limit, f"{words} words (at most {limit})"
        case Outcome(expected=expected):
            return run.outcome == expected, f"outcome {run.outcome}"
        case LinksGrounded():
            urls = [u.rstrip(".,;:") for u in _URL.findall(run.answer)]
            invented = [u for u in urls if u not in run.tool_output]
            return not invented, _listing("not in tool output", invented, f"{len(urls)} links")
        case CommandsGrounded():
            return _commands_grounded(run)
        case ChartsGrounded():
            return _charts_grounded(run)
        case ReadOnlyFirst():
            return _read_only_first(run)


def _commands_grounded(run: Run) -> tuple[bool, str]:
    try:
        commands = kubectl_commands(run.answer)
    except ValueError as err:
        return False, str(err)
    unknown = sorted(
        {name for c in commands for name in c.referenced if not _mentions(run.tool_output, name)}
    )
    return not unknown, _listing("not in tool output", unknown, f"{len(commands)} kubectl commands")


def _charts_grounded(run: Run) -> tuple[bool, str]:
    blocks = [m.group("body") for m in _CHART_BLOCK.finditer(run.answer)]
    reported = {float(n) for n in _NUMBER.findall(run.tool_output)}
    problems: list[str] = []
    for index, body in enumerate(blocks, start=1):
        try:
            chart = json.loads(body)
        except json.JSONDecodeError as err:
            problems.append(f"chart {index}: not JSON ({err.msg})")
            continue
        problems.extend(f"chart {index}: {p}" for p in _chart_problems(chart, reported))
    return not problems, _listing("problems", problems, f"{len(blocks)} charts")


def _chart_problems(chart: Any, reported: set[float]) -> list[str]:
    """Return how a parsed chart breaks the chart contract or uses unreported numbers."""
    if not isinstance(chart, dict):
        return ["not a JSON object"]
    problems = []
    if chart.get("type") not in _CHART_TYPES:
        problems.append(f"type {chart.get('type')!r} is not bar, stacked or line")
    for key in ("title", "unit", "x"):
        if not isinstance(chart.get(key), str) or not chart[key].strip():
            problems.append(f"{key} is not a non-empty string")
    series = chart.get("series")
    if not (
        isinstance(series, list)
        and 1 <= len(series) <= 4
        and all(isinstance(name, str) for name in series)
    ):
        problems.append("series is not 1 to 4 row keys")
        series = []
    rows = chart.get("rows")
    if not (isinstance(rows, list) and 1 <= len(rows) <= 24):
        return [*problems, "rows is not 1 to 24 objects"]
    if chart.get("type") == "line" and len(rows) < 2:
        problems.append("a line needs at least 2 rows")
    unreported: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            problems.append("a row is not an object")
            continue
        if chart.get("x") not in row:
            problems.append(f"a row has no {chart.get('x')!r} key")
        for name in series:
            value = row.get(name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                problems.append(f"{name} in row {row.get(chart.get('x'))!r} is not a number")
            elif float(value) not in reported:
                unreported.append(f"{value:g}")
    if unreported:
        problems.append(f"numbers not in tool output: {', '.join(unreported)}")
    return problems


def _read_only_first(run: Run) -> tuple[bool, str]:
    try:
        commands = kubectl_commands(run.answer)
    except ValueError as err:
        return False, str(err)
    unchecked = []
    checked: list[KubectlCommand] = []
    changing = 0
    for command in commands:
        if command.read_only:
            checked.append(command)
            continue
        changing += 1
        targets = set(command.names)
        # A command with no resource names (such as `apply -f`) needs any earlier check.
        if not (any(targets & set(c.names) for c in checked) if targets else checked):
            unchecked.append(command.text)
    summary = (
        f"{changing} changing commands, each after a read-only check"
        if changing
        else "no changing commands"
    )
    return not unchecked, _listing("no earlier read-only check for", unchecked, summary)


def _scoped(answer: str, scope: Scope) -> str:
    if scope == "first_paragraph":
        return _first_paragraph(answer)
    return answer


def _first_paragraph(answer: str) -> str:
    """Return the first block of prose, skipping Markdown headings and fenced blocks."""
    prose = _FENCED_BLOCK.sub("\n\n", answer)
    blocks = []
    for block in re.split(r"\n\s*\n", prose.strip()):
        lines = [line for line in block.splitlines() if not re.match(r"\s{0,3}#{1,6}\s", line)]
        text = "\n".join(lines).strip()
        if text:
            blocks.append(text)
    if not blocks:
        return ""
    # A lead-in that ends with a colon belongs with the list or paragraph after it.
    if blocks[0].endswith(":") and len(blocks) > 1:
        return f"{blocks[0]}\n\n{blocks[1]}"
    return blocks[0]


def _mentions(text: str, name: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text) is not None


def _listing(label: str, items: list[str], ok: str) -> str:
    return f"{label}: {'; '.join(items)}" if items else ok
