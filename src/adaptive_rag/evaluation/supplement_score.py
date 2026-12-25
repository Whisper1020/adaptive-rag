"""Compute metrics only from complete saved batches and independent assessment records."""

import random
import secrets
from collections import Counter
from statistics import mean
from typing import Literal

from pydantic import Field

from . import E, read, rows, save, sha, unique
from .answers import Answer, evaluate
from .metrics import Strict
from .review_live import visible
from .supplement import charge_totals, complete
from .supplement_plan import DEST, LABELS, RULES, SEED, gold, intents


def ratio(num, den):
    return {"numerator": num, "denominator": den, "value": num / den if den else None}


def percentile(values, p):
    ordered = sorted(values)
    z = (len(values) - 1) * p
    a = int(z)
    return ordered[a] + (ordered[min(a + 1, len(values) - 1)] - ordered[a]) * (z - a)


def intent_metrics(records, labels=LABELS):
    cm = {x: dict.fromkeys(labels, 0) for x in labels}
    for r in records:
        cm[r["expected"]][r["prediction"]] += 1
    metrics = {}
    for k, line in cm.items():
        tp = line[k]
        n = sum(line.values())
        pred = sum(a[k] for a in cm.values())
        metrics[k] = dict(
            support=n,
            predicted=pred,
            tp=tp,
            precision=tp / pred if pred else 0,
            recall=tp / n if n else 0,
            f1=2 * tp / (n + pred) if n + pred else 0,
        )
    ts = [r["ms"] for r in records]
    errors = [r["id"] for r in records if r["prediction"] != r["expected"]]
    fallback = [r for r in records if r["trace"]["initial_source"] == "fallback"]
    sources = Counter(r["trace"]["source"] for r in records)
    changes = [r for r in records if r["trace"]["source"] == "overlay"]
    return dict(
        accuracy=ratio(len(records) - len(errors), len(records)),
        per_label=metrics,
        macro={
            k: mean(v[k] for v in metrics.values())
            for k in ("precision", "recall", "f1")
        },
        matrix_actual_rows=cm,
        errors=errors,
        ms={"mean": mean(ts), "p50": percentile(ts, 0.50), "p95": percentile(ts, 0.95)},
        sources=dict(sources),
        direct=ratio(sum(not x["calls"] for x in records), len(records)),
        fallbacks=dict(Counter(x["trace"]["failure"] for x in fallback)),
        overlay_fixed=[r["id"] for r in changes if r["prediction"] == r["expected"]],
        overlay_harmed=[
            r["id"] for r in changes if r["trace"]["initial"]["label"] == r["expected"]
        ],
        **charge_totals([c for r in records for c in r["calls"]]),
    )


def emit(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError("refuse to overwrite " + str(path))
    else:
        save(path, data)


def score_intent():
    info = intents()
    predictions = {}
    for group in ["rules", "intent"]:
        if group == "intent" and not (DEST / group / "records.jsonl").exists():
            continue
        items = [
            dict(
                **r,
                expected=info[r["id"]]["expected_intent"],
                label_reason=info[r["id"]]["label_reason"],
            )
            for r in complete(group)
        ]
        result = intent_metrics(items)
        predictions[group] = [r["prediction"] == r["expected"] for r in items]
        result["predictions"] = [
            {k: r[k] for k in ("id", "query", "expected", "prediction", "label_reason")}
            for r in items
        ]
        if group == "intent":
            result["paired_vs_rules"] = {
                name: [
                    r["id"]
                    for r, a, b in zip(
                        items, predictions["rules"], predictions["intent"], strict=True
                    )
                    if (a, b) == pair
                ]
                for name, pair in [
                    ("improved", (False, True)),
                    ("regressed", (True, False)),
                    ("both_correct", (True, True)),
                    ("both_wrong", (False, False)),
                ]
            }
        emit(DEST / group / "metrics.json", result)
        print(group, result["accuracy"], result["macro"], result["requests"])


REVIEW = E / "reviews/resume_eval"
RAW = DEST / "generation/records.jsonl"


class Judgment(Strict):
    passed: bool
    reason: str


class Statement(Strict):
    text: str
    correct: bool | None
    support: Literal["supported", "unsupported", "contradicted", "na"]
    evidence: list[str]
    reason: str


class Rating(Strict):
    code: str
    statements: list[Statement] = Field(min_length=1)
    necessary: dict[str, Judgment]
    citations: dict[str, Judgment]
    relevant: Judgment
    behavior: Literal["answer", "partial", "abstain", "clarify"]
    appropriate: Judgment


def blind():
    records = complete("generation")
    cases = gold()
    quotes = {
        r["evidence_id"]: r["quote"] for r in rows(E / "annotations/evidence.jsonl")
    }
    secrets.SystemRandom().shuffle(records)
    mapping = {}
    queue = []
    for i, r in enumerate(records):
        code = f"R{i + 1:03}"
        mapping[code] = [r["id"], r["arm"]]
        c = cases[r["id"]]
        evidence = {
            eid: quotes[eid]
            for fact in c.expected_claims
            for alt in fact.evidence_sets
            for eid in alt
        }
        queue.append(
            dict(
                code=code,
                reference=c.model_dump(),
                evidence=evidence,
                answer=r["answer"],
                visible=visible(r),
            )
        )
    REVIEW.mkdir(parents=True, exist_ok=False)
    save(REVIEW / "key.json", dict(raw=sha(RAW), rubric=sha(RULES), mapping=mapping))
    save(REVIEW / "queue.json", queue)
    save(REVIEW / "schema.json", Rating.model_json_schema())
    save(REVIEW / "second-sample.json", random.Random(SEED).sample(sorted(mapping), 8))


def grade(case, r, rating):
    actual = Answer(
        text=r["answer"]["answer"],
        citations=r["answer"]["citation_chunk_ids"],
        visible=visible(r),
        behavior=rating.behavior,
    )
    if set(rating.necessary) != {x.claim_id for x in case.required} or set(
        rating.citations
    ) != set(actual.citations):
        raise ValueError("unscored facts or citations")
    det = evaluate(case, {}, actual)["deterministic"]
    for s in rating.statements:
        if (
            (s.correct is None) != (s.support == "na")
            or not set(s.evidence) <= actual.visible.keys()
            or (s.support in {"supported", "contradicted"} and not s.evidence)
        ):
            raise ValueError("untraceable statement")
    facts = [s for s in rating.statements if s.support != "na"]
    ok = all(s.correct for s in facts) if facts else None
    n = len(facts)
    supported = sum(s.support == "supported" for s in facts)
    hit = sum(x.passed for x in rating.necessary.values())
    needed = len(rating.necessary)
    if hit and not facts:
        raise ValueError("credit without a factual statement")
    if any(j.passed and k not in actual.visible for k, j in rating.citations.items()):
        raise ValueError("invalid positive citation")
    proper = rating.appropriate.passed and det["behavior_match"]
    calls = charge_totals(r["calls"])
    t = r["trace"]
    return dict(
        id=r["id"],
        arm=r["arm"],
        review=rating.code,
        expected=case.expected_behavior,
        behavior=actual.behavior,
        behavior_ok=proper,
        full=(ok is True and hit == needed and actual.behavior == "answer")
        if case.expected_behavior == "answer"
        else None,
        correct=ok,
        hit=hit,
        required=needed,
        coverage=hit / needed if needed else None,
        statements=n,
        supported=supported,
        unsupported=sum(s.support == "unsupported" for s in facts),
        contradicted=sum(s.support == "contradicted" for s in facts),
        faith=supported / n if n else None,
        any_unsupported=supported < n if n else None,
        relevant=rating.relevant.passed,
        citation_valid=det["citation_validity"],
        citations=len(rating.citations),
        good_citations=sum(x.passed for x in rating.citations.values()),
        overrefusal=needed > 0 and hit == 0 and actual.behavior == "abstain",
        ms=r["ms"],
        route=t.get("strategy", "fixed"),
        rounds=t.get("retrieval_rounds", 1),
        corrections=t.get("attempts", 0),
        failures=t["failures"],
        **calls,
    )


def aggregate(items):
    def average(field):
        values = [r[field] for r in items if r[field] is not None]
        return ratio(sum(values), len(values))

    sums = {
        k: sum(x[k] for x in items)
        for k in [
            "statements",
            "supported",
            "unsupported",
            "contradicted",
            "hit",
            "required",
            "citations",
            "good_citations",
            "requests",
            "tokens",
            "input_tokens",
            "output_tokens",
            "corrections",
        ]
    }
    return dict(
        n=len(items),
        averages={
            k: average(k)
            for k in [
                "full",
                "correct",
                "coverage",
                "faith",
                "any_unsupported",
                "relevant",
                "citation_valid",
                "behavior_ok",
                "ms",
                "requests",
                "tokens",
            ]
        },
        totals=sums,
        statement_support=ratio(sums["supported"], sums["statements"]),
        unsupported_ratio=ratio(
            sums["unsupported"] + sums["contradicted"], sums["statements"]
        ),
        citation_support=ratio(sums["good_citations"], sums["citations"]),
        uncited_factual=sum(
            bool(x["statements"]) and not x["citations"] for x in items
        ),
        overrefusals=sum(x["overrefusal"] for x in items),
        coverage_counts=dict(
            Counter(
                "all" if x["hit"] == x["required"] else "some" if x["hit"] else "none"
                for x in items
                if x["required"]
            )
        ),
        by_behavior={
            k: ratio(
                sum(x["behavior_ok"] for x in items if x["expected"] == k),
                sum(x["expected"] == k for x in items),
            )
            for k in ["answer", "partial", "clarify", "abstain"]
        },
    )


def compare(a, b):
    def dims(x):
        return dict(
            proper=x["behavior_ok"],
            no_error=x["correct"] is not False,
            coverage=x["coverage"],
            unsupported=x["any_unsupported"],
            relevant=x["relevant"],
        )

    left, right = dims(a), dims(b)
    delta = {
        k: (right[k] - v) * (-1 if k == "unsupported" else 1)
        for k, v in left.items()
        if v is not None and right[k] is not None
    }
    plus, minus = any(v > 0 for v in delta.values()), any(v < 0 for v in delta.values())
    return dict(
        id=a["id"],
        effect="tradeoff"
        if plus and minus
        else "improved"
        if plus
        else "regressed"
        if minus
        else "same",
        delta=delta,
        **{k: b[k] - a[k] for k in ("tokens", "requests", "ms")},
    )


def score_generation():
    records = complete("generation")
    keys = read(REVIEW / "key.json")
    mapping = keys["mapping"]
    cases = gold()
    reviews = REVIEW / "ratings.jsonl"
    ratings = unique(rows(reviews), "code")
    if (
        keys["raw"] != sha(RAW)
        or keys["rubric"] != sha(RULES)
        or ratings.keys() != mapping.keys()
        or len(mapping) != 80
    ):
        raise ValueError("incomplete or mismatched review")
    keyed = {(x["id"], x["arm"]): x for x in records}
    if set(map(tuple, mapping.values())) != keyed.keys():
        raise ValueError("pair mismatch")
    result = {}
    for code, (k, arm) in mapping.items():
        result[k, arm] = grade(
            cases[k], keyed[k, arm], Rating.model_validate(ratings[code], strict=True)
        )
    pairs = [compare(result[k, "A"], result[k, "B"]) for k in cases]
    emit(
        DEST / "generation/metrics.json",
        dict(
            raw=sha(RAW),
            ratings=sha(reviews),
            key=sha(REVIEW / "key.json"),
            rows=list(result.values()),
            groups={a: aggregate([result[k, a] for k in cases]) for a in "AB"},
            paired=pairs,
            changes=dict(Counter(x["effect"] for x in pairs)),
        ),
    )
