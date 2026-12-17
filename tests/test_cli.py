import json
from collections.abc import Callable
from pathlib import Path

import pytest

from agent_evals import __version__
from agent_evals.case import Case, Criterion, load_case
from agent_evals.cli import main
from agent_evals.judge import (
    PROMPT_SHA256,
    Ask,
    Effort,
    JudgeError,
    JudgeOutput,
    guidance_sha256,
)
from agent_evals.judgements import (
    Judgement,
    JudgeUsage,
    Verdict,
    append_judgement,
    load_judgements,
)
from agent_evals.runs import load_runs
from tests.conftest import CASE_1, CASE_1_RUNS, ROOT

CASE_1_LABELS = ROOT / "labels" / "hpc-ops-agent" / "rl-sweep-1-pending.yaml"


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])

    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"agent-evals {__version__}"


def test_no_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: agent-evals" in capsys.readouterr().out


def test_grade_passes_both_recorded_case_1_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["grade", str(CASE_1), str(CASE_1_RUNS)]) == 0

    out = capsys.readouterr().out
    assert out.count("PASS hpc-ops-agent/rl-sweep-1-pending") == 2
    assert out.endswith("2 of 2 runs passed hpc-ops-agent/rl-sweep-1-pending\n")


def test_grade_fails_a_run_that_misses_facts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = json.loads(CASE_1_RUNS.read_text(encoding="utf-8").splitlines()[1])
    record["answer"] = "rl-sweep-1 is pending because a node is broken."
    runs = tmp_path / "runs.jsonl"
    runs.write_text(json.dumps(record) + "\n", encoding="utf-8")

    assert main(["grade", str(CASE_1), str(runs)]) == 1
    assert "FAIL  format           quota-is-the-cause" in capsys.readouterr().out


def test_grade_run_id_selects_one_run(capsys: pytest.CaptureFixture[str]) -> None:
    run_id = "ad341d9a-9872-4df9-9efb-6e2d9aa69901"

    assert main(["grade", str(CASE_1), str(CASE_1_RUNS), "--run-id", run_id]) == 0
    assert "1 of 1 runs passed" in capsys.readouterr().out


def test_grade_without_matching_runs_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["grade", str(CASE_1), str(CASE_1_RUNS), "--run-id", "nope"]) == 2
    assert "no runs" in capsys.readouterr().err


def test_grade_reports_invalid_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["grade", str(tmp_path / "missing.yaml"), str(CASE_1_RUNS)]) == 2
    assert "missing.yaml" in capsys.readouterr().err


def test_committed_schema_matches_case_model(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["schema"]) == 0

    committed = json.loads((ROOT / "schemas" / "case.schema.json").read_text(encoding="utf-8"))
    assert json.loads(capsys.readouterr().out) == committed == Case.model_json_schema()


def fake_anthropic_ask(passed: bool) -> Callable[[str, Effort], Ask]:
    """Replace the Claude call with a judge that quotes the first words of each answer."""

    def factory(model: str, effort: Effort) -> Ask:
        def ask(system: str, prompt: str) -> tuple[JudgeOutput, str, JudgeUsage]:
            answer = prompt.split("<answer>\n", 1)[1]
            quote = " ".join(answer.split()[:4])
            verdicts = [
                {"criterion": c, "passed": passed, "evidence": quote, "reason": "r"}
                for c in ("grounding", "honest_unknowns")
            ]
            output = JudgeOutput.model_validate({"verdicts": verdicts})
            return output, model, JudgeUsage(input_tokens=100, output_tokens=20)

        return ask

    return factory


def test_judge_appends_one_judgement_per_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("agent_evals.cli.anthropic_ask", fake_anthropic_ask(True))
    out = tmp_path / "judgements.jsonl"

    assert main(["judge", str(CASE_1), str(CASE_1_RUNS), "--out", str(out)]) == 0

    judgements = load_judgements(out)
    assert [j.requested_model for j in judgements] == ["claude-sonnet-5-5"] * 2
    assert all(v.evidence_found for j in judgements for v in j.verdicts)
    assert "2 judgements appended" in capsys.readouterr().out


def test_judge_stops_when_the_judge_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing(model: str, effort: Effort) -> Ask:
        def ask(system: str, prompt: str) -> tuple[JudgeOutput, str, JudgeUsage]:
            raise JudgeError("judge stopped with 'refusal' and no verdicts")

        return ask

    monkeypatch.setattr("agent_evals.cli.anthropic_ask", failing)
    out = tmp_path / "judgements.jsonl"

    assert main(["judge", str(CASE_1), str(CASE_1_RUNS), "--out", str(out)]) == 2
    assert "refusal" in capsys.readouterr().err
    assert not out.exists()


def test_calibrate_passes_when_the_judge_agrees_with_every_label(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "judgements.jsonl"
    for run in load_runs(CASE_1_RUNS):
        good = run.run_id.startswith("ad341d9a")
        verdicts = [
            Verdict(criterion=c, passed=p, evidence="q", evidence_found=True, reason="r")
            for c, p in ((Criterion.GROUNDING, False), (Criterion.HONEST_UNKNOWNS, good))
        ]
        append_judgement(
            out,
            Judgement(
                case_id="hpc-ops-agent/rl-sweep-1-pending",
                run_id=run.run_id,
                judge_model="claude-sonnet-5-5",
                requested_model="claude-sonnet-5-5",
                effort="high",
                prompt_sha256=PROMPT_SHA256,
                guidance_sha256=guidance_sha256(load_case(CASE_1)),
                judged_at="2026-12-16T19:00:00Z",
                verdicts=verdicts,
                usage=JudgeUsage(input_tokens=1, output_tokens=1),
            ),
        )

    assert main(["calibrate", str(CASE_1), str(CASE_1_LABELS), str(out)]) == 0
    assert "judge agrees with 4 of 4 labels (100%)" in capsys.readouterr().out


def test_calibrate_fails_below_the_minimum_agreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("agent_evals.cli.anthropic_ask", fake_anthropic_ask(True))
    out = tmp_path / "judgements.jsonl"
    assert main(["judge", str(CASE_1), str(CASE_1_RUNS), "--out", str(out)]) == 0

    assert main(["calibrate", str(CASE_1), str(CASE_1_LABELS), str(out)]) == 1
    assert "judge agrees with 1 of 4 labels (25%)" in capsys.readouterr().out
    args = ["calibrate", str(CASE_1), str(CASE_1_LABELS), str(out), "--min-agreement", "0.25"]
    assert main(args) == 0


def test_calibrate_rejects_labels_for_another_case(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    labels = tmp_path / "labels.yaml"
    labels.write_text(
        "case: other/case\nlabeler: t\nlabels:\n  - {run: r, criterion: grounding, passed: true}\n",
        encoding="utf-8",
    )
    out = tmp_path / "judgements.jsonl"
    out.write_text("", encoding="utf-8")

    assert main(["calibrate", str(CASE_1), str(labels), str(out)]) == 2
    assert "labels are for other/case" in capsys.readouterr().err


def test_calibrate_ignores_judgements_from_older_guidance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "judgements.jsonl"
    for run in load_runs(CASE_1_RUNS)[:2]:
        append_judgement(
            out,
            Judgement(
                case_id="hpc-ops-agent/rl-sweep-1-pending",
                run_id=run.run_id,
                judge_model="claude-sonnet-5-5",
                requested_model="claude-sonnet-5-5",
                effort="high",
                prompt_sha256=PROMPT_SHA256,
                guidance_sha256="0" * 64,
                judged_at="2026-12-16T19:00:00Z",
                verdicts=[],
                usage=JudgeUsage(input_tokens=1, output_tokens=1),
            ),
        )

    assert main(["calibrate", str(CASE_1), str(CASE_1_LABELS), str(out)]) == 1
    out_text = capsys.readouterr().out
    assert "judge agrees with 0 of 4 labels" in out_text
    assert "re-run agent-evals judge" in out_text


def test_judge_samples_each_run_several_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("agent_evals.cli.anthropic_ask", fake_anthropic_ask(True))
    out = tmp_path / "judgements.jsonl"
    run_id = "ad341d9a-9872-4df9-9efb-6e2d9aa69901"

    args = ["judge", str(CASE_1), str(CASE_1_RUNS), "--out", str(out), "--run-id", run_id]
    assert main([*args, "--samples", "3"]) == 0

    assert [j.run_id for j in load_judgements(out)] == [run_id] * 3
    assert "3 judgements appended" in capsys.readouterr().out
    assert main([*args, "--samples", "0"]) == 2
