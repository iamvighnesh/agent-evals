from agent_evals.case import load_case
from agent_evals.grade import grade_run, matching_runs
from agent_evals.runs import load_runs
from tests.conftest import CASE_1, CASE_1_RUNS, CASE_1_V2


def test_each_case_version_grades_only_the_runs_it_covers() -> None:
    runs = load_runs(CASE_1_RUNS)

    v1 = [r.run_id[:8] for r in matching_runs(load_case(CASE_1), runs)]
    v2 = [r.run_id[:8] for r in matching_runs(load_case(CASE_1_V2), runs)]

    assert v1 == ["931a172a", "ad341d9a"]
    assert v2 == [
        "4fb35500",
        "ed0df1fd",
        "d82d57b0",
        "18fd6c9f",
        "4d65edea",
        "ca496927",
        "5d81a16f",
        "19f5eb00",
    ]


def test_case_1_v2_fails_the_0_2_0_run_on_utilisation_only() -> None:
    # 4fb35500 is a known-bad run: it never read GPU utilisation, so it misses that
    # eval-e runs at 12%. CI grades only passing runs; this test pins the bad one.
    case = load_case(CASE_1_V2)
    runs = {r.run_id[:8]: r for r in matching_runs(case, load_runs(CASE_1_RUNS))}

    failed = [r.id for r in grade_run(case, runs["4fb35500"]).results if not r.passed]

    assert failed == ["queue-nodes-and-utilisation-tools", "idle-eval-e"]
    assert all(
        grade_run(case, runs[r]).passed for r in ("ed0df1fd", "d82d57b0", "18fd6c9f", "4d65edea")
    )
