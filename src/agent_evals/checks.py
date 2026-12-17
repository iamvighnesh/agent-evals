"""Deterministic checks: each takes a case check and a run, and returns a result."""

import re
from dataclasses import dataclass

from agent_evals.case import (
    AnswerExcludes,
    AnswerMatches,
    Check,
    CommandsGrounded,
    Criterion,
    LinksGrounded,
    Outcome,
    ReadOnlyFirst,
    Scope,
    ToolsCalled,
)
from agent_evals.kubectl import KubectlCommand, kubectl_commands
from agent_evals.runs import Run

_URL = re.compile(r"https?://[^\s)\]>`\"']+")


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
        case Outcome(expected=expected):
            return run.outcome == expected, f"outcome {run.outcome}"
        case LinksGrounded():
            urls = [u.rstrip(".,;:") for u in _URL.findall(run.answer)]
            invented = [u for u in urls if u not in run.tool_output]
            return not invented, _listing("not in tool output", invented, f"{len(urls)} links")
        case CommandsGrounded():
            return _commands_grounded(run)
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
    """Return the first block of prose, skipping Markdown headings."""
    for block in re.split(r"\n\s*\n", answer.strip()):
        lines = [line for line in block.splitlines() if not re.match(r"\s{0,3}#{1,6}\s", line)]
        text = "\n".join(lines).strip()
        if text:
            return text
    return ""


def _mentions(text: str, name: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text) is not None


def _listing(label: str, items: list[str], ok: str) -> str:
    return f"{label}: {'; '.join(items)}" if items else ok
