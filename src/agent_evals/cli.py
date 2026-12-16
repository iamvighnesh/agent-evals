"""Command-line entry point for agent-evals."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from agent_evals import __version__
from agent_evals.case import Case, load_case
from agent_evals.grade import RunGrade, grade_run, matching_runs
from agent_evals.runs import load_runs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-evals",
        description="Grade recorded agent runs against golden cases.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")

    grade = commands.add_parser("grade", help="grade recorded runs against one case")
    grade.add_argument("case", type=Path, help="case file (YAML)")
    grade.add_argument("runs", type=Path, help="run records (JSONL from hpc-ops ask)")
    grade.add_argument("--run-id", help="grade only this run")

    commands.add_parser("schema", help="print the JSON Schema for case files")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    match args.command:
        case "grade":
            return _grade(args.case, args.runs, args.run_id)
        case "schema":
            print(json.dumps(Case.model_json_schema(), indent=2))
            return 0
        case _:
            parser.print_help()
            return 0


def _grade(case_path: Path, runs_path: Path, run_id: str | None) -> int:
    try:
        case = load_case(case_path)
        runs = load_runs(runs_path)
    except (OSError, ValueError, ValidationError) as err:
        print(f"agent-evals: {err}", file=sys.stderr)
        return 2

    selected = matching_runs(case, runs)
    if run_id is not None:
        selected = [r for r in selected if r.run_id == run_id]
    if not selected:
        print(f"agent-evals: no runs in {runs_path} match case {case.id}", file=sys.stderr)
        return 2

    grades = [grade_run(case, run) for run in selected]
    for grade in grades:
        _print_grade(grade)
    failed = sum(not g.passed for g in grades)
    print(f"{len(grades) - failed} of {len(grades)} runs passed {case.id}")
    return 1 if failed else 0


def _print_grade(grade: RunGrade) -> None:
    settings = grade.run.settings
    status = "PASS" if grade.passed else "FAIL"
    print(
        f"{status} {grade.case_id} run {grade.run.run_id} "
        f"({settings.model}, effort {settings.effort}): "
        f"{grade.passed_count}/{len(grade.results)} checks"
    )
    for result in grade.results:
        mark = "pass" if result.passed else "FAIL"
        print(f"  {mark}  {result.criterion:<16} {result.id}: {result.detail}")
