from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agent_evals.runs import Run

ROOT = Path(__file__).parent.parent
CASE_1 = ROOT / "cases" / "hpc-ops-agent" / "rl-sweep-1-pending.yaml"
# Runs of both case 1 versions; each case keeps the runs whose agentVersion it covers.
CASE_1_RUNS = ROOT / "runs" / "hpc-ops-agent" / "rl-sweep-1-pending.jsonl"
CASE_1_V2 = ROOT / "cases" / "hpc-ops-agent" / "rl-sweep-1-pending-v2.yaml"
CASE_1_V3 = ROOT / "cases" / "hpc-ops-agent" / "rl-sweep-1-pending-v3.yaml"
CASE_2 = ROOT / "cases" / "hpc-ops-agent" / "gpu-waste.yaml"
CASE_2_RUNS = ROOT / "runs" / "hpc-ops-agent" / "gpu-waste.jsonl"
# Schema 2 records from hpc-ops-agent 0.5.0, made with a scripted model against the real
# MCP server: the tool output is real, the answers and specialist reports are placeholders.
RUN_V2_SINGLE = ROOT / "tests" / "data" / "run-v2-single.jsonl"
RUN_V2_MULTI = ROOT / "tests" / "data" / "run-v2-multi.jsonl"

type MakeRun = Callable[..., Run]


@pytest.fixture
def make_run() -> MakeRun:
    """Build a schemaVersion 1 run with one tool call, overriding any top-level field."""

    def make(answer: str = "", tool_output: str = "", **fields: Any) -> Run:
        record: dict[str, Any] = {
            "schemaVersion": 1,
            "runId": "run-1",
            "settings": {
                "model": "test-model",
                "effort": "high",
                "scenario": "default",
                "maxTurns": 10,
            },
            "question": "Why is rl-sweep-1 still pending?",
            "outcome": "answered",
            "turns": 2,
            "answer": answer,
            "messages": [
                {"role": "user", "text": "Why is rl-sweep-1 still pending?"},
                {
                    "role": "assistant",
                    "model": "test-model",
                    "stop": "tool_use",
                    "text": "",
                    "toolCalls": [{"id": "c1", "name": "get_job_queue", "arguments": {}}],
                    "usage": {"inputTokens": 1, "outputTokens": 1},
                },
                {
                    "role": "tool",
                    "results": [{"callId": "c1", "isError": False, "text": tool_output}],
                },
                {
                    "role": "assistant",
                    "model": "test-model",
                    "stop": "end_turn",
                    "text": answer,
                    "toolCalls": [],
                    "usage": {"inputTokens": 1, "outputTokens": 1},
                },
            ],
        }
        record.update(fields)
        return Run.model_validate(record)

    return make
