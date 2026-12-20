"""Independent offline answer review. No runtime checker or client dependency."""

from typing import Literal, Protocol

from pydantic import Field

from . import E, read, save
from .dataset import entities
from .metrics import Case, Strict

Verdict = Literal["yes", "no", "uncertain", "not_applicable", "not_evaluated"]


class Finding(Strict):
    verdict: Verdict = "not_evaluated"
    reason: str
    facts: list[str] = Field(default_factory=list)


class Semantic(Strict):
    correctness: Finding
    completeness: Finding
    faithfulness: Finding
    citation_accuracy: Finding
    abstention_quality: Finding
    missing: list[str]
    unsupported: list[str]
    verification_error: Finding


class Answer(Strict):
    text: str
    citations: list[str]
    behavior: Literal["answer", "partial", "abstain", "clarify"]
    visible: dict[str, str]
    quantities: dict[str, str] = Field(default_factory=dict)
    business: dict[str, str] = Field(default_factory=dict)


class Judge(Protocol):
    def review(
        self, case: Case, evidence: dict[str, str], actual: Answer
    ) -> Semantic: ...


class FixtureJudge:
    """A scripted response for a single frozen fixture; no inferred language scores."""

    def __init__(self, fixture):
        self.fixture = fixture

    def review(self, case, evidence, actual):
        if (
            case.id != self.fixture["case"]["id"]
            or actual.model_dump() != self.fixture["answer"]
        ):
            raise ValueError("fixture mismatch")
        return Semantic.model_validate(self.fixture["scripted"])


def evaluate(
    case: Case,
    evidence: dict[str, str],
    actual: Answer,
    judge: Judge | None = None,
    *,
    quantities=None,
    business=None,
):
    unknown = sorted(set(actual.citations) - actual.visible.keys())

    def compare(actual, expected):
        return {
            k: dict(expected=v, observed=actual.get(k), match=actual.get(k) == v)
            for k, v in (expected or {}).items()
        }

    deterministic = dict(
        invalid_citations=unknown,
        citation_validity=not unknown if actual.citations else None,
        behavior_match=actual.behavior == case.expected_behavior,
        quantities=compare(actual.quantities, quantities),
        business=compare(actual.business, business),
        extra_entities=sorted(
            set(entities(actual.text)) - set(entities(case.reference_answer))
        ),
    )
    semantic = None
    if judge:
        result = judge.review(case, evidence, actual)
        semantic = Semantic.model_validate(result).model_dump()
        facts = {c.claim_id for c in case.expected_claims}
        if not set(result.missing) <= {c.claim_id for c in case.required} or any(
            not set(x["facts"]) <= facts
            for x in semantic.values()
            if isinstance(x, dict)
        ):
            raise ValueError("unknown fact")
    return dict(
        deterministic=deterministic,
        semantic=semantic,
        judge=type(judge).__name__ if judge else "not_evaluated",
    )


def fixtures():
    data = read(E / "reviews/answer_fixtures.json")
    results = []
    for row in data:
        case = Case.model_validate(row["case"])
        a = Answer.model_validate(row["answer"])
        results.append(
            dict(
                id=case.id,
                **evaluate(
                    case,
                    row["evidence"],
                    a,
                    FixtureJudge(row),
                    quantities=row.get("quantities"),
                    business=row.get("business"),
                ),
            )
        )
    return results


if __name__ == "__main__":
    save(
        E / "results/answer_fixtures.json",
        dict(mode="scripted_only", api_requests=0, results=fixtures()),
    )
