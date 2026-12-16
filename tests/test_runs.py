from pathlib import Path

import pytest

from agent_evals.runs import load_runs
from tests.conftest import CASE_1_RUNS


def test_load_runs_reads_recorded_hpc_ops_runs() -> None:
    runs = load_runs(CASE_1_RUNS)

    assert [r.run_id[:8] for r in runs] == ["931a172a", "ad341d9a"]
    second = runs[1]
    assert second.settings.max_turns == 10
    assert [c.name for c in second.tool_calls] == [
        "get_job_queue",
        "get_nodepool_status",
        "get_gpu_utilization",
        "get_spot_eviction_risk",
    ]
    assert '"gpuQuota":64' in second.tool_output


def test_load_runs_rejects_other_schema_versions(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    path.write_text('{"schemaVersion": 2}\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"runs.jsonl:1: not a valid run record"):
        load_runs(path)


def test_load_runs_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    path.write_text("\n" + CASE_1_RUNS.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")

    assert len(load_runs(path)) == 2
