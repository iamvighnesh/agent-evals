"""Command-line entry point for agent-evals."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import get_args

import anthropic
from pydantic import ValidationError

from agent_evals import __version__
from agent_evals.case import Case, load_case
from agent_evals.grade import RunGrade, grade_run, matching_runs
from agent_evals.judge import (
    DEFAULT_JUDGE_EFFORT,
    DEFAULT_JUDGE_MODEL,
    PROMPT_SHA256,
    Effort,
    JudgeError,
    anthropic_ask,
    guidance_sha256,
    judge_run,
)
from agent_evals.judgements import (
    Calibration,
    append_judgement,
    calibrate,
    load_judgements,
    load_labels,
)
from agent_evals.runs import Run, load_runs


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

    judge = commands.add_parser(
        "judge", help="ask the LLM judge for verdicts and append them (calls the Claude API)"
    )
    judge.add_argument("case", type=Path, help="case file (YAML)")
    judge.add_argument("runs", type=Path, help="run records (JSONL from hpc-ops ask)")
    judge.add_argument("--out", type=Path, required=True, help="judgements file (JSONL)")
    judge.add_argument("--run-id", help="judge only this run")
    judge.add_argument("--model", default=DEFAULT_JUDGE_MODEL, help="Claude model id")
    judge.add_argument("--effort", default=DEFAULT_JUDGE_EFFORT, choices=get_args(Effort.__value__))
    judge.add_argument(
        "--samples",
        type=int,
        default=1,
        help="judge each run this many times; calibrate takes the majority (default: 1)",
    )

    cal = commands.add_parser("calibrate", help="compare recorded verdicts with approved labels")
    cal.add_argument("case", type=Path, help="case file (YAML)")
    cal.add_argument("labels", type=Path, help="approved labels (YAML)")
    cal.add_argument("judgements", type=Path, help="recorded judgements (JSONL)")
    cal.add_argument("--judge-model", help="use only verdicts from this requested model")
    cal.add_argument(
        "--min-agreement",
        type=float,
        default=1.0,
        help="fail below this share of labels agreed (default: 1.0)",
    )

    commands.add_parser("schema", help="print the JSON Schema for case files")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    match args.command:
        case "grade":
            return _grade(args.case, args.runs, args.run_id)
        case "judge":
            return _judge(args)
        case "calibrate":
            return _calibrate(args)
        case "schema":
            print(json.dumps(Case.model_json_schema(), indent=2))
            return 0
        case _:
            parser.print_help()
            return 0


def _load(case_path: Path, runs_path: Path, run_id: str | None) -> tuple[Case, list[Run]]:
    """Load a case and the runs that match it. Raises ValueError when none match."""
    case = load_case(case_path)
    selected = matching_runs(case, load_runs(runs_path))
    if run_id is not None:
        selected = [r for r in selected if r.run_id == run_id]
    if not selected:
        raise ValueError(f"no runs in {runs_path} match case {case.id}")
    return case, selected


def _grade(case_path: Path, runs_path: Path, run_id: str | None) -> int:
    try:
        case, selected = _load(case_path, runs_path, run_id)
    except (OSError, ValueError, ValidationError) as err:
        print(f"agent-evals: {err}", file=sys.stderr)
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


def _judge(args: argparse.Namespace) -> int:
    try:
        case, selected = _load(args.case, args.runs, args.run_id)
    except (OSError, ValueError, ValidationError) as err:
        print(f"agent-evals: {err}", file=sys.stderr)
        return 2

    if args.samples < 1:
        print("agent-evals: --samples must be at least 1", file=sys.stderr)
        return 2

    ask = anthropic_ask(args.model, args.effort)
    judged = 0
    for run in selected:
        for _ in range(args.samples):
            try:
                judgement = judge_run(
                    case, run, ask, requested_model=args.model, effort=args.effort
                )
            except (JudgeError, anthropic.AnthropicError) as err:
                print(f"agent-evals: judging run {run.run_id} failed: {err}", file=sys.stderr)
                return 2
            append_judgement(args.out, judgement)
            judged += 1
            verdicts = ", ".join(
                f"{v.criterion} {'pass' if v.passed else 'FAIL'}"
                + ("" if v.evidence_found else " (quote not found)")
                for v in judgement.verdicts
            )
            usage = judgement.usage
            print(
                f"{run.run_id} ({judgement.judge_model}): {verdicts}; "
                f"{usage.input_tokens} input and {usage.output_tokens} output tokens"
            )
    print(f"agent-evals: {judged} judgements appended to {args.out}")
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    try:
        case = load_case(args.case)
        labels = load_labels(args.labels)
        judgements = load_judgements(args.judgements)
    except (OSError, ValueError, ValidationError) as err:
        print(f"agent-evals: {err}", file=sys.stderr)
        return 2
    if labels.case != case.id:
        print(f"agent-evals: labels are for {labels.case}, not {case.id}", file=sys.stderr)
        return 2

    result = calibrate(
        labels,
        judgements,
        args.judge_model,
        prompt_sha256=PROMPT_SHA256,
        guidance_sha256=guidance_sha256(case),
    )
    _print_calibration(result)
    return 0 if result.agreement >= args.min_agreement else 1


def _print_calibration(result: Calibration) -> None:
    for comparison in result.comparisons:
        label, example = comparison.label, comparison.example
        expected = "pass" if label.passed else "fail"
        votes = [("pass" if v.passed else "fail") for v in comparison.verdicts]
        judged = ", ".join(votes) if votes else "-"
        flag = "" if comparison.stable else "  (samples disagree)"
        print(
            f"  {comparison.outcome:<9} {label.run[:8]} {label.criterion:<16} "
            f"label {expected}, judge {judged}{flag}"
        )
        if example is not None and comparison.outcome != "agree":
            print(f"            judge quoted: {example.evidence!r}")
            print(f"            judge reason: {example.reason}")
    if any(c.outcome == "missing" for c in result.comparisons):
        print(
            "missing verdicts: re-run agent-evals judge for those runs "
            "(verdicts from another judge prompt or case guidance are ignored)"
        )
    samples = sum(len(c.verdicts) for c in result.comparisons)
    agreed = sum(c.outcome == "agree" for c in result.comparisons)
    print(
        f"judge agrees with {agreed} of {len(result.comparisons)} labels ({result.agreement:.0%}) "
        f"by majority of {samples} verdicts; {len(result.unstable)} labels with disagreeing samples"
    )
