import pytest

from agent_evals.case import (
    AnswerExcludes,
    AnswerMatches,
    CommandsGrounded,
    Criterion,
    LinksGrounded,
    Outcome,
    ReadOnlyFirst,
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
