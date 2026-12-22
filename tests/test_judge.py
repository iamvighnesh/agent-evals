import json
from typing import Any

import httpx2
import pytest
from anthropic import Anthropic

from agent_evals import judge
from agent_evals.case import Case, Criterion, JudgeCriterion, load_case
from agent_evals.judge import (
    PROMPT_SHA256,
    JudgeError,
    JudgeOutput,
    anthropic_ask,
    build_prompt,
    guidance_sha256,
    judge_run,
    quote_in,
)
from agent_evals.judgements import JudgeUsage
from agent_evals.runs import Run, load_runs
from tests.conftest import CASE_1, CASE_1_RUNS, RUN_V2_MULTI


@pytest.fixture
def case() -> Case:
    return load_case(CASE_1)


@pytest.fixture
def run() -> Run:
    return load_runs(CASE_1_RUNS)[1]


def output(*verdicts: tuple[Criterion, bool, str]) -> JudgeOutput:
    return JudgeOutput.model_validate(
        {
            "verdicts": [
                {"criterion": c, "passed": p, "evidence": e, "reason": "because"}
                for c, p, e in verdicts
            ]
        }
    )


def fixed_ask(result: JudgeOutput) -> Any:
    def ask(system: str, prompt: str) -> tuple[JudgeOutput, str, JudgeUsage]:
        return result, "claude-sonnet-5-5", JudgeUsage(input_tokens=100, output_tokens=20)

    return ask


def test_build_prompt_includes_tools_answer_and_guidance(case: Case, run: Run) -> None:
    prompt = build_prompt(case, run)

    assert "<question>Why is rl-sweep-1 still pending?</question>" in prompt
    assert "<tool_result name=\"get_job_queue\" arguments='{}'>" in prompt
    assert '"gpuQuota":64' in prompt
    assert run.answer in prompt
    assert '<criterion name="honest_unknowns">' in prompt
    assert "finetune-f (8 GPUs" in prompt


def test_judge_run_records_verdicts_and_checks_quotes(case: Case, run: Run) -> None:
    ask = fixed_ask(
        output(
            (Criterion.GROUNDING, True, "It needs **16 GPUs**, but only **8 of the 64-GPU quota**"),
            (Criterion.HONEST_UNKNOWNS, True, "A quote the answer does not contain"),
        )
    )

    judgement = judge_run(case, run, ask, requested_model="claude-sonnet-5-5", effort="high")

    assert judgement.run_id == run.run_id
    assert judgement.prompt_sha256 == PROMPT_SHA256
    assert [v.evidence_found for v in judgement.verdicts] == [True, False]


def test_judge_run_rejects_missing_criteria(case: Case, run: Run) -> None:
    ask = fixed_ask(output((Criterion.GROUNDING, True, "x")))

    with pytest.raises(JudgeError, match="expected"):
        judge_run(case, run, ask, requested_model="m", effort="high")


def test_judge_run_needs_judge_criteria(case: Case, run: Run) -> None:
    bare = case.model_copy(update={"judge": []})

    with pytest.raises(JudgeError, match="no judge criteria"):
        judge_run(bare, run, fixed_ask(output()), requested_model="m", effort="high")


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        ("only **8 of the 64-GPU quota** are free", True),
        ("only 8 of the 64-GPU   quota are free", True),
        ("only 9 of the 64-GPU quota are free", False),
        ("   ", False),
    ],
)
def test_quote_in_ignores_whitespace_and_emphasis(quote: str, found: bool) -> None:
    answer = "It needs **16 GPUs**, but\nonly **8 of the 64-GPU quota** are free."

    assert quote_in(quote, answer) is found


class FakeApi:
    """An httpx transport that records the request and returns one Messages response."""

    def __init__(self, text: str, stop_reason: str = "end_turn") -> None:
        self.text = text
        self.stop_reason = stop_reason
        self.request: dict[str, Any] = {}
        self.headers: httpx2.Headers | None = None

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.request = json.loads(request.content)
        self.headers = request.headers
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": self.text}],
                "stop_reason": self.stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 1200, "output_tokens": 300},
            },
        )

    def client(self) -> Anthropic:
        return Anthropic(
            api_key="test-key",
            http_client=httpx2.Client(transport=httpx2.MockTransport(self.handle)),
        )


def test_anthropic_ask_sends_structured_request_with_fallback() -> None:
    reply = output((Criterion.GROUNDING, False, "quote")).model_dump_json()
    api = FakeApi(reply)

    result, served, usage = anthropic_ask("claude-sonnet-5-5", "high", api.client())(
        "system text", "prompt text"
    )

    sent = api.request
    assert sent["model"] == "claude-sonnet-5-5"
    assert sent["system"] == "system text"
    assert sent["thinking"] == {"type": "adaptive"}
    assert sent["output_config"]["effort"] == "high"
    assert sent["output_config"]["format"]["type"] == "json_schema"
    assert sent["fallbacks"] == "default"
    assert api.headers is not None
    assert "server-side-fallback-2026-07-01" in api.headers["anthropic-beta"]
    assert result.verdicts[0].passed is False
    assert (served, usage.input_tokens, usage.output_tokens) == ("claude-sonnet-5-5", 1200, 300)


def test_anthropic_ask_raises_when_the_reply_does_not_parse() -> None:
    api = FakeApi("", stop_reason="refusal")

    with pytest.raises(JudgeError, match="no valid verdicts"):
        anthropic_ask("claude-sonnet-5-5", "high", api.client())("s", "p")


def test_anthropic_ask_raises_when_the_judge_does_not_finish() -> None:
    reply = output((Criterion.GROUNDING, True, "quote")).model_dump_json()
    api = FakeApi(reply, stop_reason="max_tokens")

    with pytest.raises(JudgeError, match="max_tokens"):
        anthropic_ask("claude-sonnet-5-5", "high", api.client())("s", "p")


def test_case_1_judges_grounding_and_honest_unknowns(case: Case) -> None:
    assert [j.criterion for j in case.judge] == [Criterion.GROUNDING, Criterion.HONEST_UNKNOWNS]
    assert all(isinstance(j, JudgeCriterion) and j.guidance for j in case.judge)


def test_guidance_hash_changes_with_the_guidance(case: Case) -> None:
    changed = case.model_copy(
        update={"judge": [case.judge[0].model_copy(update={"guidance": "other"}), *case.judge[1:]]}
    )

    assert guidance_sha256(case) == guidance_sha256(load_case(CASE_1))
    assert guidance_sha256(changed) != guidance_sha256(case)


def test_judge_run_records_the_guidance_hash(case: Case, run: Run) -> None:
    def ask(system: str, prompt: str) -> tuple[JudgeOutput, str, JudgeUsage]:
        quote = run.answer.split("\n")[0][:40]
        verdicts = [(j.criterion, True, quote) for j in case.judge]
        return output(*verdicts), "claude-sonnet-5-5", JudgeUsage(input_tokens=1, output_tokens=1)

    judgement = judge_run(case, run, ask, requested_model="claude-sonnet-5-5", effort="high")

    assert judgement.guidance_sha256 == guidance_sha256(case)


def test_build_prompt_shows_specialist_tool_results_for_multi_agent_runs(case: Case) -> None:
    [run] = load_runs(RUN_V2_MULTI)

    prompt = build_prompt(case, run)

    assert '<tool_result name="get_job_queue"' in prompt
    assert '<tool_result name="get_gpu_utilization"' in prompt
    assert "ask_workload_and_cost" not in prompt
    assert "(sample report)" not in prompt


def test_adding_the_scope_criterion_keeps_recorded_judgements_valid(case: Case) -> None:
    # The hash every judgement up to round 6 was recorded with.
    assert PROMPT_SHA256.startswith("08775749a623")
    scoped = case.model_copy(
        update={"judge": [JudgeCriterion(criterion=Criterion.SCOPE, guidance="Decline.")]}
    )
    original = guidance_sha256(scoped)

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(judge.CRITERION_DEFINITIONS, Criterion.SCOPE, "Another definition.")
        assert guidance_sha256(scoped) != original
        assert guidance_sha256(case) == guidance_sha256(load_case(CASE_1))
