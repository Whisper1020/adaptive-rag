"""Offline replay after independent blind review. No application or provider calls."""

from statistics import mean

from . import E, read, rows, save, sha, unique
from .answers import Answer, evaluate
from .final64 import DEST, PROTOCOL, RAW, TEST, schedule
from .metrics import Case
from .review_live import RecordedReview, visible


def ratio(verdicts):
    return dict(
        yes=verdicts.count("yes"),
        no=verdicts.count("no"),
        uncertain=verdicts.count("uncertain"),
        excluded=sum(v in {"not_applicable", "not_evaluated"} for v in verdicts),
    )


def aggregate(items):
    def subset(expected):
        return [r for r in items if r["expected"] == expected]

    def count(cases, predicate):
        return [sum(predicate(r) for r in cases), len(cases)]

    def good(r, field):
        return r["semantic"][field]["verdict"] == "yes"

    def full(r):
        return good(r, "correctness") and good(r, "completeness")

    cited = [r for r in items if r["deterministic"]["citation_validity"] is not None]
    return dict(
        n=len(items),
        dimensions={
            f: ratio([r["semantic"][f]["verdict"] for r in items])
            for f in [
                "correctness",
                "completeness",
                "faithfulness",
                "citation_accuracy",
                "abstention_quality",
                "verification_error",
            ]
        },
        valid_citations=count(cited, lambda r: r["deterministic"]["citation_validity"]),
        correct_and_complete=count(subset("answer"), full),
        partial_retained=count(
            subset("partial"),
            lambda r: (
                r["behavior"] == "partial"
                and good(r, "completeness")
                and good(r, "correctness")
            ),
        ),
        reasonable_abstain=count(
            subset("abstain"),
            lambda r: r["behavior"] == "abstain" and good(r, "abstention_quality"),
        ),
        clarify=count(
            subset("clarify"),
            lambda r: r["behavior"] == "clarify" and good(r, "abstention_quality"),
        ),
        over_refusals=count(
            subset("answer") + subset("partial"),
            lambda r: (
                r["behavior"] == "abstain"
                and r["semantic"]["abstention_quality"]["verdict"] == "no"
            ),
        ),
        behavior_match=count(items, lambda r: r["deterministic"]["behavior_match"]),
        avg_ms=mean(r["ms"] for r in items),
        avg_calls=mean(r["requests"] for r in items),
        totals={
            f: sum(r[f] for r in items)
            for f in (
                "requests",
                "input_tokens",
                "output_tokens",
                "rounds",
                "corrections",
            )
        },
    )


def score():
    labels = read(E / "reviews/final64.json")
    if labels["raw_sha256"] != sha(RAW):
        raise ValueError("answers changed")
    records = rows(RAW)
    if [(r["id"], r["arm"], r["query"]) for r in records] != schedule():
        raise ValueError("incomplete run")
    cases = unique(rows(E / TEST), "id")
    ev = {r["evidence_id"]: r["quote"] for r in rows(E / "annotations/evidence.jsonl")}
    results = []
    for row in records:
        if row["protocol"] != sha(PROTOCOL):
            raise ValueError("protocol drift")
        k, arm = row["id"], row["arm"]
        rating = labels["reviews"][k + "-" + arm]
        case = Case.model_validate(cases[k])
        a = row["answer"]
        actual = Answer(
            text=a["answer"],
            citations=a["citation_chunk_ids"],
            visible=visible(row),
            behavior=rating["behavior"],
        )
        result = evaluate(case, ev, actual, RecordedReview(rating))
        t = row["trace"]
        results.append(
            dict(
                id=k,
                arm=arm,
                expected=case.expected_behavior,
                behavior=actual.behavior,
                ms=row["ms"],
                stage_ms=t["ms"],
                rounds=t.get("retrieval_rounds", 1),
                corrections=t.get("attempts", 0),
                requests=len(row["calls"]),
                input_tokens=sum(c["input_tokens"] for c in row["calls"]),
                output_tokens=sum(c["output_tokens"] for c in row["calls"]),
                **result,
            )
        )
    save(
        DEST / "summary.json",
        dict(
            review_sha256=sha(E / "reviews/final64.json"),
            results=results,
            totals={a: aggregate([r for r in results if r["arm"] == a]) for a in "ABC"},
        ),
    )


if __name__ == "__main__":
    score()
