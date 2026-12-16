"""Grade recorded runs against a golden case."""

from collections.abc import Sequence
from dataclasses import dataclass

from agent_evals.case import Case
from agent_evals.checks import CheckResult, run_check
from agent_evals.runs import Run


@dataclass(frozen=True, slots=True)
class RunGrade:
    """The results of every check in a case for one run."""

    case_id: str
    run: Run
    results: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def passed_count(self) -> int:
        return sum(r.passed for r in self.results)


def matching_runs(case: Case, runs: Sequence[Run]) -> list[Run]:
    """Return the runs with the case's question and scenario, at an agent version it covers."""
    question = case.question.strip()
    return [
        r
        for r in runs
        if r.question.strip() == question
        and r.settings.scenario == case.scenario
        and case.covers(r.agent_version)
    ]


def grade_run(case: Case, run: Run) -> RunGrade:
    """Run every check in the case against one run."""
    return RunGrade(case.id, run, tuple(run_check(check, run) for check in case.checks))
