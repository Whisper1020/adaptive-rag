"""Offline review of saved Dev responses. Never dispatches model requests."""

import argparse
import json
import secrets
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

from adaptive_rag.infra.vector import fingerprint

from . import NEW, E, read, rows, save, sha, unique
from .analyse import sequence
from .answers import Answer, Semantic, evaluate
from .dataset import check, scan
from .live import CAP, IDS, LIMIT, LOCK, OUT, questions
from .metrics import Case, attribute, map_spans, score

BLIND = Path(".cache/phase61-review")
RATINGS = E / "reviews/live61.json"
FIELDS = (
    "correctness",
    "completeness",
    "faithfulness",
    "citation_accuracy",
    "abstention_quality",
    "verification_error",
)


def visible(r):
    if not any(c["generation"] for c in r["calls"]):
        return {}
    return {p["id"]: p["content"] for p in map(json.loads, r["context"].splitlines())}


def load_pairs():
    meta = read(OUT / "meta.json")
    records = rows(OUT / "pairs.jsonl")
    q = dict(questions())
    check(
        meta["limits"] == [LIMIT, CAP] and meta["model"] == "gpt-6.2-sol",
        "protocol limits or model",
    )
    check(meta["lock"] == LOCK and meta["ids"] == list(IDS), "protocol")
    pairs = {(r["id"], r["arm"]): r for r in records}
    check(
        len(records) == len(pairs) == 2 * len(IDS)
        and set(pairs) == {(k, a) for k in IDS for a in ("D", "Adaptive")},
        "pairs",
    )
    calls = [c for r in records for c in r["calls"]]
    check(
        [c["n"] for c in calls] == list(range(1, meta["requests"] + 1))
        and len(calls) <= LIMIT,
        "requests",
    )
    check(sum(c["tokens"] for c in calls) == meta["tokens"] <= CAP, "usage")
    for (k, a), r in pairs.items():
        check(r["query"] == q[k] and r["answer"] is not None, k)
        check(
            r["trace"]["evidence_ids"]
            == [json.loads(s)["id"] for s in r["context"].splitlines()],
            k,
        )
        check(all(type(c["tokens"]) is int and c["tokens"] > 0 for c in r["calls"]), k)
        if a == "Adaptive":
            log = r["trace"]["calls"]
            check(
                len(log) == len(r["calls"])
                and all(
                    c["tokens"] == event["tokens"]
                    and c["generation"] == (event["stage"] == "generate")
                    for c, event in zip(r["calls"], log, strict=True)
                ),
                k,
            )
        if a == "D":
            check(len(r["calls"]) == 1 and r["calls"][0]["generation"], k)
    return pairs


def anonymize(pairs):
    BLIND.mkdir(parents=True, exist_ok=False)
    key = {}
    queue = []
    for k in IDS:
        arms = ["D", "Adaptive"]
        secrets.SystemRandom().shuffle(arms)
        for label, arm in zip("XY", arms, strict=True):
            r = pairs[k, arm]
            code = k + label
            key[code] = arm
            queue.append(
                dict(
                    code=code, query=r["query"], answer=r["answer"], visible=visible(r)
                )
            )
    save(BLIND / "mapping.json", key)
    save(BLIND / "queue.json", queue)


class RecordedReview:
    """Replay one previously recorded assessment, bound to a frozen pair."""

    def __init__(self, rating):
        self.rating = rating

    def review(self, case, evidence, actual):
        return Semantic.model_validate(self.rating["semantic"])


def summarize(items):
    ms = [r["ms"] for r in items]
    return dict(
        rounds=len(items),
        requests=sum(r["requests"] for r in items),
        tokens=sum(r["tokens"] for r in items),
        latency_ms=dict(
            mean=mean(ms), median=median(ms), p95_linear=float(np.percentile(ms, 95))
        ),
        refused=sum(r["refused"] for r in items),
        behavior_matches=sum(r["deterministic"]["behavior_match"] for r in items),
        citation_validity=Counter(
            str(r["deterministic"]["citation_validity"]) for r in items
        ),
        dimensions={
            f: Counter(r["semantic"][f]["verdict"] for r in items) for f in FIELDS
        },
    )


def retrieval_steps(record, case, ev, spans):
    """Measure each ranking separately and compare with cumulative context."""
    trace = record["trace"]
    rounds = trace.get("rounds")
    if rounds is None:
        rounds = [dict(number=1, retrieval=trace, evidence_ids=trace["evidence_ids"])]
    result = []
    for row in rounds:
        stages = sequence(row["retrieval"])
        stages["context"] = row["evidence_ids"]
        scores = {k: score(case, ids, ev, spans) for k, ids in stages.items()}
        result.append(
            dict(
                number=row["number"],
                grade=row.get("grade_status", "not_run"),
                stages=scores,
                changes=attribute(scores),
            )
        )
    return result


def replay(pairs):
    ratings = read(RATINGS)
    check(ratings["pairs_sha256"] == sha(OUT / "pairs.jsonl"), "different answers")
    cases = unique(rows(E / "datasets/development/cases.jsonl"), "id")
    corpus, _, _, ev, sections = scan(NEW, read(E / "source/links.json"))
    check(
        fingerprint(corpus) == read(E / "manifests/lock.json")["fingerprint"], "corpus"
    )

    spans = map_spans(ev, sections, corpus)
    results = []
    labels = ratings["reviews"]
    check(set(labels) == {k + suffix for k in IDS for suffix in "XY"}, "review ids")
    check(
        {(code[:-1], r["arm"]) for code, r in labels.items()} == set(pairs),
        "review arms",
    )
    for code, rating in labels.items():
        k, arm = code[:-1], rating["arm"]
        r = pairs[k, arm]
        case = Case.model_validate(cases[k])
        a = r["answer"]
        actual = Answer(
            text=a["answer"],
            citations=a["citation_chunk_ids"],
            behavior=rating["behavior"],
            visible=visible(r),
        )
        result = evaluate(
            case, {i: v["quote"] for i, v in ev.items()}, actual, RecordedReview(rating)
        )
        results.append(
            dict(
                code=code,
                id=k,
                arm=arm,
                behavior=actual.behavior,
                expected=case.expected_behavior,
                refused=a["refused"],
                ms=r["ms"],
                requests=len(r["calls"]),
                tokens=sum(c["tokens"] for c in r["calls"]),
                retrieval_steps=retrieval_steps(r, case, ev, spans),
                retrieved=score(case, r["trace"]["evidence_ids"], ev, spans),
                generator=score(case, actual.visible, ev, spans)
                if actual.visible
                else None,
                cited=score(case, actual.citations, ev, spans),
                **result,
            )
        )
    totals = {
        arm: summarize([r for r in results if r["arm"] == arm])
        for arm in ("D", "Adaptive")
    }
    save(
        OUT / "summary.json",
        dict(review_sha256=sha(RATINGS), totals=totals, results=results),
    )
    print(json.dumps(totals, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blind", action="store_true")
    if parser.parse_args().blind:
        anonymize(load_pairs())
    else:
        replay(load_pairs())
