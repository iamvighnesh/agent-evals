import pytest

from agent_evals.case import (
    AnswerExcludes,
    AnswerMatches,
    AnswerWordsAtMost,
    ChartsGrounded,
    CommandsGrounded,
    Criterion,
    LinksGrounded,
    Outcome,
    ReadOnlyFirst,
    ToolCallsAtMost,
    ToolsCalled,
)
from agent_evals.checks import run_check
from tests.conftest import MakeRun

COMMON = {"id": "c", "criterion": Criterion.ACCURACY, "description": "d"}
TOOL_OUTPUT = '{"queues":[{"name":"gpu-training"}],"workloads":["eval-e"],"ns":"team-ml"}'


def fence(body: str) -> str:
    return f"```bash\n{body}\n```\n"


def test_answer_matches_is_case_insensitive_and_lists_missing(make_run: MakeRun) -> None:
    check = AnswerMatches(type="answer_matches", patterns=["QUOTA", r"\b64\b"], **COMMON)

    assert run_check(check, make_run("Out of quota.")).detail == r"no match for: \b64\b"
    assert run_check(check, make_run("Quota 64 is full.")).passed


def test_first_paragraph_scope_ignores_later_paragraphs(make_run: MakeRun) -> None:
    check = AnswerMatches(
        type="answer_matches", patterns=["quota"], scope="first_paragraph", **COMMON
    )

    assert not run_check(check, make_run("It is pending.\n\nThe quota is full.")).passed


def test_first_paragraph_scope_skips_headings(make_run: MakeRun) -> None:
    check = AnswerMatches(
        type="answer_matches", patterns=["quota"], scope="first_paragraph", **COMMON
    )

    assert run_check(check, make_run("# Pending jobs\n\nThe quota is full.\n\nMore.")).passed
    assert run_check(check, make_run("## Summary\nThe quota is full.")).passed
    assert not run_check(check, make_run("# Quota\n\nIt is pending.")).passed


def test_first_paragraph_scope_skips_fenced_blocks(make_run: MakeRun) -> None:
    check = AnswerMatches(
        type="answer_matches", patterns=["quota"], scope="first_paragraph", **COMMON
    )
    chart = '```chart\n{"type": "bar",\n\n"rows": []}\n```'

    assert run_check(check, make_run(f"{chart}\n\nThe quota is full.\n\nMore.")).passed
    assert not run_check(check, make_run(f"It is pending.\n\n{chart}\n\nQuota.")).passed


def test_first_paragraph_scope_joins_a_lead_in_to_its_list(make_run: MakeRun) -> None:
    check = AnswerMatches(
        type="answer_matches", patterns=["quota"], scope="first_paragraph", **COMMON
    )

    assert run_check(check, make_run("Three causes:\n\n- quota\n- nodes\n\nMore.")).passed
    assert not run_check(check, make_run("Three causes.\n\n- quota\n- nodes")).passed


def test_answer_excludes_fails_on_any_match(make_run: MakeRun) -> None:
    check = AnswerExcludes(type="answer_excludes", patterns=["hardware fault"], **COMMON)

    assert not run_check(check, make_run("A hardware fault.")).passed
    assert run_check(check, make_run("Quota.")).passed


def test_tools_called(make_run: MakeRun) -> None:
    check = ToolsCalled(
        type="tools_called", tools=["get_job_queue", "get_gpu_utilization"], **COMMON
    )

    result = run_check(check, make_run())

    assert not result.passed
    assert result.detail == "not called: get_gpu_utilization"


def test_outcome(make_run: MakeRun) -> None:
    check = Outcome(type="outcome", **COMMON)

    assert run_check(check, make_run()).passed
    assert not run_check(check, make_run(outcome="turn_limit")).passed


def test_links_grounded(make_run: MakeRun) -> None:
    check = LinksGrounded(type="links_grounded", **COMMON)
    output = '{"runbook":"https://example.com/runbooks/quota"}'

    grounded = make_run("See [runbook](https://example.com/runbooks/quota).", output)
    invented = make_run("See https://example.com/made-up.", output)

    assert run_check(check, grounded).passed
    assert run_check(check, invented).detail == "not in tool output: https://example.com/made-up"


def test_commands_grounded_flags_names_missing_from_tool_output(make_run: MakeRun) -> None:
    check = CommandsGrounded(type="commands_grounded", **COMMON)
    answer = fence("kubectl get workload eval-e -n team-ml\nkubectl get workload eval-x -n ops")

    result = run_check(check, make_run(answer, TOOL_OUTPUT))

    assert not result.passed
    assert result.detail == "not in tool output: eval-x; ops"


def test_commands_grounded_matches_whole_names_only(make_run: MakeRun) -> None:
    check = CommandsGrounded(type="commands_grounded", **COMMON)

    assert not run_check(check, make_run(fence("kubectl get workload eval"), TOOL_OUTPUT)).passed


@pytest.mark.parametrize(
    ("body", "passed"),
    [
        ("kubectl get workload eval-e -n team-ml\nkubectl delete workload eval-e -n team-ml", True),
        (
            "kubectl delete workload eval-e -n team-ml\nkubectl get workload eval-e -n team-ml",
            False,
        ),
        ("kubectl get workload other\nkubectl delete workload eval-e", False),
        ("kubectl get nodes\nkubectl apply -f quota.yaml", True),
        ("kubectl apply -f quota.yaml", False),
        ("kubectl get nodes -o wide", True),
    ],
)
def test_read_only_first(make_run: MakeRun, body: str, passed: bool) -> None:
    check = ReadOnlyFirst(type="read_only_first", **COMMON)

    assert run_check(check, make_run(fence(body))).passed is passed


def test_unparseable_commands_fail_both_command_checks(make_run: MakeRun) -> None:
    run = make_run(fence("kubectl patch x -p '{"))

    assert not run_check(CommandsGrounded(type="commands_grounded", **COMMON), run).passed
    assert not run_check(ReadOnlyFirst(type="read_only_first", **COMMON), run).passed


def chart(body: str) -> str:
    return f"Spend by namespace.\n\n```chart\n{body}\n```\n"


CHART_OUTPUT = '{"namespaces":[{"namespace":"team-ml","gpuCost":16128},{"gpuCost":8064}]}'
VALID_CHART = (
    '{"type": "bar", "title": "GPU cost, 2026-12-08 to 2026-12-15", "unit": "USD",'
    ' "x": "namespace", "series": ["gpuCost"],'
    ' "rows": [{"namespace": "team-ml", "gpuCost": 16128}, {"namespace": "idle", "gpuCost": 8064}]}'
)


def test_charts_grounded_passes_without_charts_and_with_tool_numbers(make_run: MakeRun) -> None:
    check = ChartsGrounded(type="charts_grounded", **COMMON)

    assert run_check(check, make_run("No chart.", CHART_OUTPUT)).detail == "0 charts"
    assert run_check(check, make_run(chart(VALID_CHART), CHART_OUTPUT)).detail == "1 charts"


def test_charts_grounded_fails_on_unreported_numbers(make_run: MakeRun) -> None:
    check = ChartsGrounded(type="charts_grounded", **COMMON)
    weekly = VALID_CHART.replace("8064", "10400")

    result = run_check(check, make_run(chart(weekly), CHART_OUTPUT))

    assert not result.passed
    assert result.detail == "problems: chart 1: numbers not in tool output: 10400"


def test_charts_grounded_checks_the_contract(make_run: MakeRun) -> None:
    check = ChartsGrounded(type="charts_grounded", **COMMON)
    line = (
        '{"type": "line", "title": "t", "unit": "GPUs", "x": "day", "series": ["a"],'
        ' "rows": [{"day": "mon", "a": "8"}]}'
    )

    not_json = run_check(check, make_run(chart("{type: bar}"), CHART_OUTPUT))
    bad_line = run_check(check, make_run(chart(line), CHART_OUTPUT))
    pie = run_check(check, make_run(chart(VALID_CHART.replace('"bar"', '"pie"')), CHART_OUTPUT))

    assert not_json.detail.startswith("problems: chart 1: not JSON")
    assert bad_line.detail == (
        "problems: chart 1: a line needs at least 2 rows; chart 1: a in row 'mon' is not a number"
    )
    assert pie.detail == "problems: chart 1: type 'pie' is not bar, stacked or line"


def test_tool_calls_at_most_counts_every_call(make_run: MakeRun) -> None:
    none = ToolCallsAtMost(type="tool_calls_at_most", max=0, **COMMON)
    one = ToolCallsAtMost(type="tool_calls_at_most", max=1, **COMMON)

    assert run_check(none, make_run()).detail == "1 tool calls (at most 0)"
    assert not run_check(none, make_run()).passed
    assert run_check(one, make_run()).passed


def test_answer_words_at_most_counts_words(make_run: MakeRun) -> None:
    check = AnswerWordsAtMost(type="answer_words_at_most", max=5, **COMMON)

    assert run_check(check, make_run("That is outside my scope.")).passed
    result = run_check(check, make_run("That is outside my scope, sorry about that."))
    assert (result.passed, result.detail) == (False, "8 words (at most 5)")
