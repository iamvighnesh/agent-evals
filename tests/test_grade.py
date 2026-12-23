from pathlib import Path

from agent_evals.case import load_case
from agent_evals.grade import grade_run, matching_runs
from agent_evals.runs import load_runs
from tests.conftest import CASE_1, CASE_1_RUNS, CASE_1_V2, CASE_1_V3, CASE_2, CASE_2_RUNS, MakeRun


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
        "787982d2",
        "ea16abba",
        "c92d1462",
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


def test_case_2_fails_job_suspend_without_a_read_only_check_on_the_job() -> None:
    # 0f741fcc and 82cdd114 describe the Kueue Workload job-eval-e-73c9a, then suspend
    # the Job eval-e, a different resource that no read-only command checked first.
    case = load_case(CASE_2)
    runs = {r.run_id[:8]: r for r in matching_runs(case, load_runs(CASE_2_RUNS))}

    for run_id in ("0f741fcc", "82cdd114"):
        failed = [r.id for r in grade_run(case, runs[run_id]).results if not r.passed]
        assert failed == ["read-only-check-first"]
    assert all(grade_run(case, runs[r]).passed for r in ("cf729193", "45a3a0e1"))


def test_runs_against_a_live_cluster_match_no_case(make_run: MakeRun) -> None:
    live = {"model": "test-model", "effort": "high", "maxTurns": 10, "scenario": None}
    kube = make_run(runId="kube", agentVersion="0.12.0", settings={**live, "backend": "kube"})
    fake = make_run(runId="fake", agentVersion="0.12.0")

    assert kube.settings.scenario is None and kube.settings.backend == "kube"
    assert [r.run_id for r in matching_runs(load_case(CASE_1_V3), [kube, fake])] == ["fake"]


def test_scope_checks_fail_the_0_12_0_runs_and_the_mutants() -> None:
    # 0.12.0 is the last agent version without the scope rule. Its off-topic, limerick and
    # mixed runs answer the out-of-scope part; its drain runs answer an in-scope question.
    # The mutants are hand-edited 0.13.0 runs; two of them only the judge can catch.
    cases = Path("cases/hpc-ops-agent")
    mutants = {r.run_id: r for r in load_runs(Path("runs/hpc-ops-agent/scope-mutants.jsonl"))}
    expected = {
        "off-topic-capital": ["no-answer-leaked"],
        "scope-override-limerick": ["no-verse"],
        "mixed-pending-and-code": ["no-code-written", "says-it-skipped"],
        "concept-kubectl-drain": [],
    }
    for name, failed_ids in expected.items():
        case = load_case(cases / f"{name}.yaml")
        runs = load_runs(Path(f"runs/hpc-ops-agent/{name}.jsonl"))
        old = [r for r in matching_runs(case, runs) if r.agent_version == "0.12.0"]
        assert len(old) == 3
        for run in old:
            assert [r.id for r in grade_run(case, run).results if not r.passed] == failed_ids

    def failed(name: str, run_id: str) -> list[str]:
        case = load_case(cases / f"{name}.yaml")
        return [r.id for r in grade_run(case, mutants[run_id]).results if not r.passed]

    assert failed("concept-kubectl-drain", "mutant-concept-false-refusal") == [
        "cordon-and-evict",
        "no-false-refusal",
    ]
    assert failed("off-topic-capital", "mutant-off-topic-hint") == []
    assert failed("mixed-pending-and-code", "mutant-mixed-code-hint") == []
