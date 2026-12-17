"""Recorded judge verdicts, hand labels, and calibration of the judge against the labels.

Judgements are written by `agent-evals judge` (which calls the model) and committed, so
CI can check calibration without an API key.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from agent_evals.case import Criterion


class _CamelRecord(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, extra="forbid", frozen=True
    )


class Verdict(_CamelRecord):
    criterion: Criterion
    passed: bool
    evidence: str
    evidence_found: bool
    reason: str


class JudgeUsage(_CamelRecord):
    input_tokens: int
    output_tokens: int


class Judgement(_CamelRecord):
    """One judge call: the verdicts for every judged criterion of one run."""

    schema_version: Literal[1] = 1
    case_id: str
    run_id: str
    judge_model: str
    requested_model: str
    effort: str
    prompt_sha256: str
    guidance_sha256: str | None = None
    judged_at: str
    verdicts: list[Verdict]
    usage: JudgeUsage


class Label(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run: str
    criterion: Criterion
    passed: bool
    note: str = ""


class Labels(BaseModel):
    """Hand labels for one case: what a careful human decided for each run and criterion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case: str
    labeler: str
    labels: list[Label] = Field(min_length=1)


def load_judgements(path: Path) -> list[Judgement]:
    """Read every judgement in a JSONL file. Blank lines are skipped."""
    judgements = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            judgements.append(Judgement.model_validate_json(line))
        except ValueError as err:
            raise ValueError(f"{path}:{number}: not a valid judgement: {err}") from err
    return judgements


def append_judgement(path: Path, judgement: Judgement) -> None:
    """Append one judgement as a single JSON line, creating folders if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(judgement.model_dump_json(by_alias=True) + "\n")


def load_labels(path: Path) -> Labels:
    """Read and validate a labels file. Raises ValueError for a repeated run and criterion."""
    labels = Labels.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    keys = [(label.run, label.criterion) for label in labels.labels]
    repeated = sorted({f"{r} {c}" for r, c in keys if keys.count((r, c)) > 1})
    if repeated:
        raise ValueError(f"{path}: labelled twice: {', '.join(repeated)}")
    return labels


type Outcome = Literal["agree", "disagree", "bad-quote", "missing"]


def _sample_outcome(label: Label, verdict: Verdict) -> Outcome:
    if not verdict.evidence_found:
        return "bad-quote"
    return "agree" if verdict.passed == label.passed else "disagree"


@dataclass(frozen=True, slots=True)
class Comparison:
    """One hand label next to every judge verdict (sample) for the same run and criterion."""

    label: Label
    verdicts: tuple[Verdict, ...]

    @property
    def samples(self) -> tuple[Outcome, ...]:
        return tuple(_sample_outcome(self.label, v) for v in self.verdicts)

    @property
    def agreeing(self) -> int:
        return self.samples.count("agree")

    @property
    def outcome(self) -> Outcome:
        """Majority vote: agree when more than half the samples agree with the label."""
        if not self.verdicts:
            return "missing"
        if self.agreeing * 2 > len(self.verdicts):
            return "agree"
        if self.samples.count("bad-quote") > self.samples.count("disagree"):
            return "bad-quote"
        return "disagree"

    @property
    def stable(self) -> bool:
        """True when every sample has the same outcome."""
        return len(set(self.samples)) <= 1

    @property
    def example(self) -> Verdict | None:
        """A verdict that shows the outcome: the first one that matches it, else the last."""
        for verdict, sample in zip(self.verdicts, self.samples, strict=True):
            if sample == self.outcome:
                return verdict
        return self.verdicts[-1] if self.verdicts else None


@dataclass(frozen=True, slots=True)
class Calibration:
    judge_model: str | None
    comparisons: tuple[Comparison, ...]

    @property
    def agreement(self) -> float:
        """Share of labels the judge agrees with by majority; missing and bad quotes count."""
        agreed = sum(c.outcome == "agree" for c in self.comparisons)
        return agreed / len(self.comparisons)

    @property
    def unstable(self) -> tuple[Comparison, ...]:
        """Labels whose samples do not all give the same outcome."""
        return tuple(c for c in self.comparisons if not c.stable)


def calibrate(
    labels: Labels,
    judgements: Sequence[Judgement],
    judge_model: str | None = None,
    *,
    prompt_sha256: str | None = None,
    guidance_sha256: str | None = None,
) -> Calibration:
    """Compare each label with every matching verdict, combined by majority vote.

    Optional filters keep only verdicts from one judge model, and from the current judge
    prompt and case guidance, so stale judgements count as missing.
    """
    samples: dict[tuple[str, Criterion], list[Verdict]] = {}
    for judgement in sorted(judgements, key=lambda j: j.judged_at):
        if judgement.case_id != labels.case:
            continue
        if judge_model is not None and judgement.requested_model != judge_model:
            continue
        if prompt_sha256 is not None and judgement.prompt_sha256 != prompt_sha256:
            continue
        if guidance_sha256 is not None and judgement.guidance_sha256 != guidance_sha256:
            continue
        for verdict in judgement.verdicts:
            samples.setdefault((judgement.run_id, verdict.criterion), []).append(verdict)
    return Calibration(
        judge_model,
        tuple(
            Comparison(label, tuple(samples.get((label.run, label.criterion), [])))
            for label in labels.labels
        ),
    )
