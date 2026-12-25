"""Check overlap before running either classifier (reference file required only to rebuild)."""

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from . import E, read, rows, save, sha

ROOT = E / "datasets/intent_independent"
CASES = ROOT / "cases.jsonl"
AUDIT = ROOT / "overlap.json"


def normalize(q):
    return re.sub(r"[^\w]+", "", re.sub(r"ord[-_]?\d+", "ord", q.lower()))


def extract(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if (
                k in {"query", "question", "user_query", "q", "message"}
                and isinstance(v, str)
                and len(v) < 180
            ):
                yield v
            else:
                yield from extract(v)
    if isinstance(obj, list):
        for v in obj:
            yield from extract(v)


def similar(a, b):
    return max(
        SequenceMatcher(None, a, b, autojunk=False).ratio(),
        SequenceMatcher(None, b, a, autojunk=False).ratio(),
    )


def check_overlap(reference):
    old = rows(reference)
    if len(old) != 100:
        raise ValueError("intent reference size")
    prior_ids = {
        r["id"] for r in read(Path("docs/phase3/intent-initial.json"))["I-B"]["rows"]
    }
    if len(prior_ids) != 14 or not prior_ids <= {r["id"] for r in old}:
        raise ValueError("missing live intent")
    patterns = [
        "docs/**/*.json",
        "eval/results/final64/business-v1.json",
        "eval/results/final64/samples.jsonl",
        "eval/results/live61/pairs.jsonl",
        "eval/results/final64/dev-live.jsonl",
        "eval/datasets/development/cases.jsonl",
        "eval/datasets/test/cases.jsonl",
        "eval/datasets/regression/*.jsonl",
    ]
    pool = {normalize(r["query"]) for r in old}
    sources = {}
    for path in sorted(p for g in patterns for p in Path(".").glob(g)):
        found = set(extract(read(path) if path.suffix == ".json" else rows(path)))
        if found:
            sources[path.as_posix()] = dict(n=len(found), sha=sha(path))
        pool.update(map(normalize, found))
    data = rows(CASES)
    result = dict(
        dataset=sha(CASES),
        upstream_sha=sha(reference),
        upstream=len(old),
        live_subset=sorted(prior_ids),
        other_sources=sources,
        unique_history=len(pool),
        internal_pairs=len(data) * (len(data) - 1) // 2,
        threshold=0.70,
    )
    for key in ["historical", "internal"]:
        matches = []
        highest = 0.0
        for i, x in enumerate(data):
            a = normalize(x["query"])
            for b in (
                pool
                if key == "historical"
                else [normalize(p["query"]) for p in data[:i]]
            ):
                if (
                    2 * min(len(a), len(b)) / (len(a) + len(b)) <= highest
                    and highest < 0.70
                ):
                    continue
                ratio = similar(a, b)
                highest = max(highest, ratio)
                if ratio >= 0.70:
                    matches.append(x["case_id"])
        result[key] = dict(flagged=sorted(set(matches)), max_ratio=highest)
        if matches:
            raise ValueError(result[key])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("intent_100", type=Path)
    args = parser.parse_args()
    report = check_overlap(args.intent_100)
    if AUDIT.exists():
        if read(AUDIT) != report:
            raise ValueError("changed overlap")
    else:
        save(AUDIT, report)
    print(
        json.dumps({k: report[k] for k in ["internal", "historical", "unique_history"]})
    )
