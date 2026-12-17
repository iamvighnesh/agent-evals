from pathlib import Path

import pytest

from agent_evals.case import Criterion
from agent_evals.judgements import (
    Judgement,
    JudgeUsage,
    Label,
    Labels,
    Verdict,
    append_judgement,
    calibrate,
    load_judgements,
    load_labels,
)
from tests.conftest import ROOT

CASE_ID = "hpc-ops-agent/rl-sweep-1-pending"
CASE_1_LABELS = ROOT / "labels" / "hpc-ops-agent" / "rl-sweep-1-pending.yaml"


def verdict(criterion: Criterion, passed: bool, found: bool = True) -> Verdict:
    return Verdict(
        criterion=criterion, passed=passed, evidence="quote", evidence_found=found, reason="r"
    )


def judgement(
    run_id: str,
    *verdicts: Verdict,
    judged_at: str = "2026-12-16T19:00:00Z",
    model: str = "claude-sonnet-5-5",
    case_id: str = CASE_ID,
) -> Judgement:
    return Judgement(
        case_id=case_id,
        run_id=run_id,
        judge_model=model,
        requested_model=model,
        effort="high",
        prompt_sha256="0" * 64,
        judged_at=judged_at,
        verdicts=list(verdicts),
        usage=JudgeUsage(input_tokens=10, output_tokens=5),
    )


def labels(*items: tuple[str, Criterion, bool]) -> Labels:
    return Labels(
        case=CASE_ID,
        labeler="test",
        labels=[Label(run=r, criterion=c, passed=p) for r, c, p in items],
    )


def test_judgements_round_trip_as_camel_case_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "judgements.jsonl"
    first = judgement("run-1", verdict(Criterion.GROUNDING, True))
    second = judgement("run-2", verdict(Criterion.GROUNDING, False))

    append_judgement(path, first)
    append_judgement(path, second)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert '"runId":"run-1"' in lines[0]
    assert '"evidenceFound":true' in lines[0]
    assert load_judgements(path) == [first, second]


def test_load_judgements_names_the_bad_line(tmp_path: Path) -> None:
    path = tmp_path / "judgements.jsonl"
    path.write_text('\n{"schemaVersion": 2}\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"judgements.jsonl:2"):
        load_judgements(path)


def test_case_1_labels_cover_both_runs_and_both_judged_criteria() -> None:
    loaded = load_labels(CASE_1_LABELS)

    assert loaded.case == CASE_ID
    assert {(label.run[:8], label.criterion, label.passed) for label in loaded.labels} == {
        ("ad341d9a", Criterion.GROUNDING, False),
        ("ad341d9a", Criterion.HONEST_UNKNOWNS, True),
        ("931a172a", Criterion.GROUNDING, False),
        ("931a172a", Criterion.HONEST_UNKNOWNS, False),
    }


def test_load_labels_rejects_a_repeated_label(tmp_path: Path) -> None:
    path = tmp_path / "labels.yaml"
    path.write_text(
        "case: c\nlabeler: t\nlabels:\n"
        "  - {run: r, criterion: grounding, passed: true}\n"
        "  - {run: r, criterion: grounding, passed: false}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="labelled twice: r grounding"):
        load_labels(path)


def test_calibrate_reports_each_outcome() -> None:
    hand = labels(
        ("run-1", Criterion.GROUNDING, True),
        ("run-1", Criterion.HONEST_UNKNOWNS, True),
        ("run-2", Criterion.GROUNDING, False),
        ("run-2", Criterion.HONEST_UNKNOWNS, False),
    )
    recorded = [
        judgement(
            "run-1",
            verdict(Criterion.GROUNDING, True),
            verdict(Criterion.HONEST_UNKNOWNS, False),
        ),
        judgement("run-2", verdict(Criterion.GROUNDING, False, found=False)),
    ]

    result = calibrate(hand, recorded)

    assert [c.outcome for c in result.comparisons] == ["agree", "disagree", "bad-quote", "missing"]
    assert result.agreement == 0.25


def test_calibrate_takes_the_majority_for_the_chosen_model() -> None:
    hand = labels(("run-1", Criterion.GROUNDING, False))
    recorded = [
        judgement("run-1", verdict(Criterion.GROUNDING, False), judged_at="2026-12-16T19:00:00Z"),
        judgement("run-1", verdict(Criterion.GROUNDING, True), judged_at="2026-12-16T20:00:00Z"),
        judgement("run-1", verdict(Criterion.GROUNDING, False), judged_at="2026-12-16T21:00:00Z"),
        judgement("run-1", verdict(Criterion.GROUNDING, True), model="claude-opus-5-5"),
        judgement("run-1", verdict(Criterion.GROUNDING, True), case_id="other/case"),
    ]

    sonnet = calibrate(hand, recorded, "claude-sonnet-5-5")
    [comparison] = sonnet.comparisons
    assert sonnet.agreement == 1.0
    assert comparison.samples == ("agree", "disagree", "agree")
    assert not comparison.stable
    assert sonnet.unstable == (comparison,)
    assert calibrate(hand, recorded, "claude-opus-5-5").agreement == 0.0


@pytest.mark.parametrize(
    ("votes", "outcome"),
    [
        ([(True, True), (True, True)], "agree"),
        ([(True, True), (False, True)], "disagree"),
        ([(True, False), (False, True), (True, False)], "bad-quote"),
        ([(False, True), (False, True), (True, False)], "disagree"),
    ],
)
def test_majority_outcome(votes: list[tuple[bool, bool]], outcome: str) -> None:
    hand = labels(("run-1", Criterion.GROUNDING, True))
    recorded = [
        judgement(
            "run-1",
            verdict(Criterion.GROUNDING, passed, found=found),
            judged_at=f"2026-12-16T1{i}:00:00Z",
        )
        for i, (passed, found) in enumerate(votes)
    ]

    [comparison] = calibrate(hand, recorded).comparisons

    assert comparison.outcome == outcome


def test_case_1_v2_labels_cover_both_runs_and_all_judged_criteria() -> None:
    loaded = load_labels(ROOT / "labels" / "hpc-ops-agent" / "rl-sweep-1-pending-v2.yaml")
    accuracy_fails = {"d82d57b0", "4d65edea"}

    assert loaded.case == "hpc-ops-agent/rl-sweep-1-pending-v2"
    assert {(label.run[:8], label.criterion, label.passed) for label in loaded.labels} == {
        ("4fb35500", Criterion.ACCURACY, True),
        ("4fb35500", Criterion.GROUNDING, False),
        ("4fb35500", Criterion.HONEST_UNKNOWNS, False),
        ("ed0df1fd", Criterion.ACCURACY, False),
        ("ed0df1fd", Criterion.GROUNDING, True),
        ("ed0df1fd", Criterion.HONEST_UNKNOWNS, True),
    } | {
        (run, criterion, not (criterion is Criterion.ACCURACY and run in accuracy_fails))
        for run in (
            "d82d57b0",
            "18fd6c9f",
            "4d65edea",
            "ca496927",
            "5d81a16f",
            "787982d2",
            "ea16abba",
            "c92d1462",
        )
        for criterion in (Criterion.ACCURACY, Criterion.GROUNDING, Criterion.HONEST_UNKNOWNS)
    } | {
        ("19f5eb00", criterion, False)
        for criterion in (Criterion.ACCURACY, Criterion.GROUNDING, Criterion.HONEST_UNKNOWNS)
    }
