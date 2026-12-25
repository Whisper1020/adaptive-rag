"""Freeze only the new evaluation; no predictions or ranking files enter sampling."""

import random
from collections import Counter
from pathlib import Path

from adaptive_rag.agents.intent import IntentLabel

from . import ROOT, E, read, rows, save, sha, unique
from .final64 import PROTOCOL as PREVIOUS
from .final64 import TEST, configuration
from .metrics import Case
from .supplement_data import AUDIT, CASES, normalize

DEST = E / "results/resume_eval"
RULES = E / "reviews/resume-rubric.md"
PLAN = DEST / "protocol.json"
SAMPLE = DEST / "sample.json"
SEED = 6425
QUOTAS = dict(
    single=8,
    multi_clause=10,
    cross_document=8,
    scope=8,
    partial=2,
    abstain=2,
    clarify=2,
)
CAPS = {"generation": (300, 300000), "intent": (150, 50000)}
LABELS = [x.value for x in IntentLabel]


def intents():
    data = rows(CASES)
    if Counter(r["expected_intent"] for r in data) != Counter(
        dict.fromkeys(LABELS, 10)
    ):
        raise ValueError("class balance")
    if len(set(normalize(r["query"]) for r in data)) != 140:
        raise ValueError("duplicate query")
    for r in data:
        if (
            set(r)
            != {"case_id", "query", "expected_intent", "label_reason", "difficulty"}
            or not all(isinstance(v, str) and v.strip() for v in r.values())
            or r["difficulty"] not in {"easy", "medium", "hard"}
        ):
            raise ValueError("invalid intent case")
    if sha(CASES) != read(AUDIT)["dataset"]:
        raise ValueError("overlap audit stale")
    return unique(data, "case_id")


def sample():
    data = unique(rows(E / TEST), "id")
    old = set(sum(read(PREVIOUS)["sample"].values(), []))
    if len(old) != 12 or len(data) != 200 or not old <= data.keys():
        raise ValueError("prior IDs")
    # No Test ID outside the prior twelve documented as a targeted tuning case.
    pool = {key: [] for key in QUOTAS}
    for k in sorted(data.keys() - old):
        c = data[k]
        key = (
            c["primary_type"]
            if c["expected_behavior"] == "answer"
            else c["expected_behavior"]
        )
        pool[key].append(k)
    rng = random.Random(SEED)
    selected = {k: rng.sample(pool[k], n) for k, n in QUOTAS.items()}
    order = sum(selected.values(), [])
    rng.shuffle(order)
    return dict(
        seed=SEED,
        excluded=sorted(old),
        eligible={k: len(v) for k, v in pool.items()},
        strata=selected,
        order=order,
        prior_offline=True,
    )


def frozen():
    cfg = configuration()
    if cfg != {k: v for k, v in read(PREVIOUS).items() if k != "sample"}:
        raise ValueError("baseline drift")
    if read(SAMPLE) != sample():
        raise ValueError("sample drift")
    intents()
    files = [
        CASES,
        AUDIT,
        E / TEST,
        PREVIOUS,
        RULES,
        SAMPLE,
        E / "annotations/evidence.jsonl",
        *sorted(Path(__file__).parent.glob("*.py")),
    ]
    return dict(
        baseline="1f1a31226eefd5999b2df4b58261b24bc9322391",
        version=cfg["version"],
        fingerprint=cfg["fingerprint"],
        shared=cfg["shared"],
        model=cfg["model"],
        effort=cfg["effort"],
        max_output_tokens=cfg["max_output_tokens"],
        embedding=cfg["embedding"],
        reranker=cfg["reranker"],
        cache=False,
        arms={
            "A": cfg["arms"]["B"],
            "B": cfg["arms"]["C"],
            "I-A": "rules",
            "I-B": "hybrid",
        },
        order="alternating AB then BA",
        limits={k: list(v) for k, v in CAPS.items()},
        files={p.resolve().relative_to(ROOT).as_posix(): sha(p) for p in files},
    )


def freeze():
    if PLAN.exists():
        raise FileExistsError(PLAN)
    if not SAMPLE.exists():
        save(SAMPLE, sample())
    save(PLAN, frozen())


def verify():
    if read(PLAN) != frozen():
        raise ValueError("frozen files changed")


def tasks(group):
    verify()
    if group in ("rules", "intent"):
        arm = "I-A" if group == "rules" else "I-B"
        return [(k, arm, x["query"]) for k, x in intents().items()]
    if group != "generation":
        raise ValueError("unknown group")
    data = unique(rows(E / TEST), "id")
    return [
        (k, arm, data[k]["query"])
        for i, k in enumerate(read(SAMPLE)["order"])
        for arm in ("BA" if i % 2 else "AB")
    ]


def gold():
    return {
        x["id"]: Case.model_validate(x)
        for x in rows(E / TEST)
        if x["id"] in read(SAMPLE)["order"]
    }
