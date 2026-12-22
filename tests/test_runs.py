import json
from pathlib import Path

import pytest

from agent_evals.runs import AssistantTurn, load_runs
from tests.conftest import CASE_1_RUNS, RUN_V2_MULTI, RUN_V2_SINGLE


def test_load_runs_reads_recorded_hpc_ops_runs() -> None:
    runs = load_runs(CASE_1_RUNS)

    assert [r.run_id[:8] for r in runs] == [
        "931a172a",
        "ad341d9a",
        "4fb35500",
        "ed0df1fd",
        "d82d57b0",
        "18fd6c9f",
        "4d65edea",
        "ca496927",
        "5d81a16f",
        "19f5eb00",
        "787982d2",
        "ea16abba",
        "c92d1462",
        "fa26478b",
        "283442d5",
        "a586f39f",
        "32a704e8",
        "86f631eb",
        "093f8425",
        "0329a210",
        "158b6759",
        "cd436245",
    ]
    assert [r.agent_version for r in runs] == (
        ["0.1.0"] * 2 + ["0.2.0"] + ["0.3.0"] * 7 + ["0.4.0"] * 3 + ["0.12.0"] * 3 + ["0.13.0"] * 6
    )
    assert (runs[0].agent_commit, runs[2].agent_commit) == (None, "fec5652")
    assert runs[3].agent_dirty is False
    models = [r.settings.model for r in runs[16:]]
    assert models == ["claude-opus-5-5"] * 3 + ["claude-opus-5-6"] * 3
    assert runs[3].prompt_sha256 is not None and runs[3].prompt_sha256.startswith("2e36ed33")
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
    path.write_text('{"schemaVersion": 3}\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"runs.jsonl:1: not a valid run record"):
        load_runs(path)


def test_load_runs_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    path.write_text("\n" + CASE_1_RUNS.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")

    assert len(load_runs(path)) == 22


def test_schema_2_single_mode_reads_like_schema_1() -> None:
    [run] = load_runs(RUN_V2_SINGLE)

    assert (run.schema_version, run.mode, run.subagents) == (2, "single", [])
    assert [c.name for c in run.tool_calls] == ["get_job_queue"]
    assert '"gpuQuota":64' in run.tool_output


def test_schema_2_multi_mode_grounds_on_specialist_tool_results_only() -> None:
    [run] = load_runs(RUN_V2_MULTI)

    assert (run.mode, [s.name for s in run.subagents]) == ("multi", ["workload-and-cost"])
    # The orchestrator's delegation call and its report are not MCP tool use.
    assert [c.name for c in run.tool_calls] == ["get_job_queue", "get_gpu_utilization"]
    assert '"gpuQuota":64' in run.tool_output
    assert "(sample report)" not in run.tool_output
    final = run.messages[-1]
    assert isinstance(final, AssistantTurn) and run.answer == final.text


def test_load_runs_reads_live_cluster_runs_without_a_scenario(tmp_path: Path) -> None:
    record = json.loads(CASE_1_RUNS.read_text(encoding="utf-8").splitlines()[-1])
    record["settings"] = {
        "model": "claude-opus-5-5",
        "effort": "high",
        "promptCache": True,
        "backend": "clusters-file",
        "scenario": None,
        "clusterName": None,
        "clusters": ["research-eastus"],
        "maxTurns": 10,
    }
    path = tmp_path / "runs.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    [run] = load_runs(path)
    assert (run.settings.scenario, run.settings.backend) == (None, "clusters-file")
