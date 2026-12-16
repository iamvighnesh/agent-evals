# agent-evals

Golden cases and graders for evaluating AI agents. The first agent under test is [hpc-ops-agent](https://github.com/iamvighnesh/hpc-ops-agent), which answers operations questions about HPC and GPU clusters.

> **Status:** early development. The first golden case and deterministic graders are being built.

## Approach

| Decision | Choice | Reason |
| --- | --- | --- |
| What is graded | Recorded runs (`runs.jsonl` from `hpc-ops ask`), offline | Grading is free and repeatable, and grader bugs stay separate from model variance |
| First graders | Deterministic checks | Required facts, tool calls, command safety and links are checked in code |
| Next graders | LLM judge, calibrated against hand labels | Grounding and honest handling of unknowns need judgement |

Planned rubric criteria: accuracy, grounding, honest unknowns, format and command safety.

## Development

Prerequisites: [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```

## License

MIT. See [LICENSE](LICENSE).
