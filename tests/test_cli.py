import json
from pathlib import Path

import pytest

from agent_evals import __version__
from agent_evals.case import Case
from agent_evals.cli import main
from tests.conftest import CASE_1, CASE_1_RUNS, ROOT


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
