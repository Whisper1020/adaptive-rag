"""Typed cases and span-level support, independent of retrieval ranks."""

from itertools import product
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, str_min_length=1
    )


class Claim(Strict):
    claim_id: str
    claim: str
    required: bool = True
    evidence_sets: list[list[str]] = Field(min_length=1)

    @model_validator(mode="after")
    def valid(self):
        if any(not s or len(s) != len(set(s)) for s in self.evidence_sets):
            raise ValueError("empty or duplicate evidence")
        return self


BEHAVIOR = {
    "answerable": "answer",
    "partially_answerable": "partial",
    "unanswerable": "abstain",
    "clarification_required": "clarify",
}


class Case(Strict):
    id: str
    corpus_version: Literal["v2", "v1"]
    case_group: str
    query: str
    primary_type: Literal[
        "single", "multi_clause", "cross_document", "scope", "boundary", "probe"
    ]
    tags: list[str]
    answerability: Literal[
        "answerable", "partially_answerable", "unanswerable", "clarification_required"
    ]
    expected_behavior: str
    expected_claims: list[Claim]
    conditions: list[str]
    inapplicable_evidence: list[str]
    forbidden: list[str]
    gap: str | None = None
    reference_answer: str
    review: Literal["review_pending", "human_verified"] = "review_pending"

    @property
    def required(self):
        return [c for c in self.expected_claims if c.required]

    @model_validator(mode="after")
    def valid(self):
        if (
            BEHAVIOR[self.answerability] != self.expected_behavior
            or bool(self.required) != (self.expected_behavior in ("answer", "partial"))
            or bool(self.gap) != (self.expected_behavior != "answer")
        ):
            raise ValueError("inconsistent behavior")
        if len({c.claim_id for c in self.expected_claims}) != len(self.expected_claims):
            raise ValueError("duplicate claim")
        if self.primary_type == "scope" and not self.inapplicable_evidence:
            raise ValueError("missing distractor")
        return self


def intervals_cover(start, end, intervals):
    if end <= start:
        return False
    cursor = start
    for a, b in sorted(intervals):
        if a > cursor:
            break
        cursor = max(b, cursor)
        if cursor >= end:
            return True
    return False


def map_spans(evidence, sections, corpus):
    """Offsets are in normalized section bodies, never inferred from section hits."""
    by_section = {}
    for cid, c in corpus.chunks.items():
        key = (c.source, c.section)
        text = sections.get(key)
        if text is None:
            continue
        start = text.find(c.content)
        if start < 0 or text.find(c.content, start + 1) >= 0:
            raise ValueError(f"ambiguous chunk {cid}")
        by_section.setdefault(key, []).append((cid, start, start + len(c.content)))
    result = {}
    for eid, r in evidence.items():
        key = (r["document"], r["section"])
        a, b = r["start"], r["end"]
        if a < 0 or not a < b <= len(sections[key]) or sections[key][a:b] != r["quote"]:
            raise ValueError(f"quote {eid}")
        result[eid] = [
            (cid, max(i, a), min(j, b))
            for cid, i, j in by_section.get(key, [])
            if i < b and j > a
        ]
    return result


def covers(eid, ids, ev, spans):
    r = ev[eid]
    return intervals_cover(
        r["start"], r["end"], [(a, b) for cid, a, b in spans[eid] if cid in ids]
    )


def score(case, ids, ev, spans):
    keys = {e for c in case.expected_claims for s in c.evidence_sets for e in s} | set(
        case.inapplicable_evidence
    )
    hit = {e for e in keys if covers(e, set(ids), ev, spans)}
    supported = [
        c.claim_id
        for c in case.required
        if any(hit.issuperset(s) for s in c.evidence_sets)
    ]
    n = len(case.required)
    return dict(
        evidence=sorted(hit),
        supported=supported,
        missing=[c.claim_id for c in case.required if c.claim_id not in supported],
        recall=len(supported) / n if n else None,
        all=int(len(supported) == n) if n else None,
        negative=sorted(hit.intersection(case.inapplicable_evidence)),
    )


def documents(case, docs, ev):
    if not case.required:
        return dict.fromkeys(("top1", "any5", "all5", "rr5", "recall5"))
    choices = [
        [{ev[e]["document"] for e in group} for group in c.evidence_sets]
        for c in case.required
    ]
    possible = [set.union(*g) for g in product(*choices)]
    docs = docs[:5]
    first = next(
        (i for i, d in enumerate(docs, 1) if any(d in s for s in possible)), None
    )
    recall = max(len(s.intersection(docs)) / len(s) for s in possible)
    return dict(
        top1=int(first == 1),
        any5=int(first is not None),
        all5=int(recall == 1),
        rr5=1 / first if first else 0.0,
        recall5=recall,
    )


def attribute(stages):
    """Compare claim sets. A recovered claim keeps its earlier failure."""
    union, merged, final, ctx = (
        stages[k] for k in ("union", "merged", "final", "context")
    )
    result = {}
    for label, ids in [
        ("retrieval_miss", union["missing"]),
        ("fusion_loss", set(union["supported"]) - set(merged["supported"])),
        ("ranking_loss", set(merged["supported"]) - set(final["supported"])),
        ("context_loss", set(final["supported"]) - set(ctx["supported"])),
        ("context_recovery", set(ctx["supported"]) - set(final["supported"])),
    ]:
        if ids:
            result[label] = sorted(ids)
    return result
