import pytest
from pydantic import ValidationError

from adaptive_rag.config import Settings
from adaptive_rag.evaluation import REG, E, read, rows, sha, unique
from adaptive_rag.evaluation.analyse import assess, dist, summarize
from adaptive_rag.evaluation.answers import Answer, evaluate, fixtures
from adaptive_rag.evaluation.dataset import isolation, validate
from adaptive_rag.evaluation.metrics import (
    Case,
    Claim,
    attribute,
    documents,
    intervals_cover,
    map_spans,
    score,
)
from adaptive_rag.retrieval.base import Hit
from adaptive_rag.retrieval.context import build_context
from adaptive_rag.retrieval.ingest import Corpus
from adaptive_rag.schemas.document import Chunk, Document


def case(**changes):
    data = dict(
        id="mock",
        query="何时举证",
        primary_type="single",
        tags=[],
        corpus_version="v2",
        conditions=["到货破损"],
        case_group="mock_policy",
        inapplicable_evidence=["d"],
        forbidden=[],
        expected_claims=[
            dict(claim_id="c1", claim="交凭证", evidence_sets=[["a", "b"], ["c"]])
        ],
        reference_answer="交凭证",
        answerability="answerable",
        expected_behavior="answer",
    )
    return Case.model_validate(data | changes)


def chunk(index, content):
    return Chunk(
        document_id="doc",
        chunk_index=index,
        source="a.md",
        title="政策",
        section="举证",
        category="退货",
        content=content,
    )


@pytest.fixture
def tiny():
    doc = Document("doc", "a.md", "政策", "退货", "abcde")
    c1, c2 = chunk(0, "abc"), chunk(1, "cde")
    corpus = Corpus({"doc": doc}, {c.chunk_id: c for c in [c1, c2]})
    sections = {("a.md", "举证"): "abcde"}
    ev = dict(a=dict(document="a.md", section="举证", start=1, end=5, quote="bcde"))
    return corpus, sections, ev, [c1.chunk_id, c2.chunk_id]


EV = {k: {"document": k + ".md", "start": 0, "end": 1} for k in "abcd"}
SPANS = {k: [(k, 0, 1)] for k in EV}


def measure(keys):
    return score(case(), keys, EV, SPANS)


def test_schema_rejects_contradiction():
    with pytest.raises(ValidationError):
        case(answerability="unanswerable")
    with pytest.raises(ValidationError):
        case(expected_claims=[])
    with pytest.raises(ValidationError):
        Claim(claim_id="c1", claim="x", evidence_sets=[[]])


def test_duplicate_ids():
    with pytest.raises(ValueError, match="duplicate"):
        unique([dict(id=1), dict(id=1)], "id")


def test_group_leak():
    with pytest.raises(ValueError, match="leak"):
        isolation({"dev": [case()], "test": [case(id="y", query="举证期限几天")]}, [])


def test_same_evidence_leak():
    with pytest.raises(ValueError, match="leak"):
        isolation(
            {
                "dev": [case()],
                "test": [case(id="y", case_group="second", query="举证期限几天")],
            },
            [],
        )


def test_invalid_quote(tiny):
    corpus, sections, ev, _ = tiny
    ev["a"]["quote"] = "wrong"
    with pytest.raises(ValueError, match="quote"):
        map_spans(ev, sections, corpus)


def test_spanning_and_overlap(tiny):
    corpus, sections, ev, keys = tiny
    links = map_spans(ev, sections, corpus)
    q = case(
        inapplicable_evidence=[],
        expected_claims=[dict(claim_id="f", claim="交凭证", evidence_sets=[["a"]])],
    )
    assert score(q, keys, ev, links)["all"] == 1
    assert all(score(q, [k], ev, links)["all"] == 0 for k in keys)
    assert not intervals_cover(1, 5, [(1, 2), (3, 5)])
    assert intervals_cover(1, 5, [(3, 5), (1, 3)])


def test_doc_hit_is_not_evidence():
    assert documents(case(), ["c.md"], EV)["all5"] == 1
    assert measure(["other_chunk_of_c"])["all"] == 0


def test_alternative():
    assert measure(["c"])["all"] == 1
    assert documents(case(), ["c.md"], EV)["recall5"] == 1


def test_conjunction_and_negative():
    assert measure(["a"])["all"] == 0
    assert measure(["a", "b", "d"])["all"] == 1
    assert measure(["a", "b", "d"])["negative"] == ["d"]


def test_document_metrics():
    m = documents(case(), ["x", "x", "a.md"], EV)
    assert (m["top1"], m["any5"], m["rr5"], m["recall5"], m["all5"]) == (
        0,
        1,
        1 / 3,
        0.5,
        0,
    )
    assert documents(case(), ["x"] * 5 + ["c.md"], EV)["rr5"] == 0


def test_partial_recall():
    q = case(
        expected_claims=[dict(claim_id=i, claim=i, evidence_sets=[[i]]) for i in "ab"]
    )
    assert score(q, ["a"], EV, SPANS)["recall"] == 0.5
    assert score(q, ["a"], EV, SPANS)["all"] == 0


def test_optional_is_not_required():
    q = case()
    q.expected_claims.append(
        Claim(claim_id="opt", claim="可选", required=False, evidence_sets=[["b"]])
    )
    assert score(q, ["c"], EV, SPANS)["all"] == 1


def test_no_positive():
    q = case(
        answerability="unanswerable",
        expected_behavior="abstain",
        gap="unknown",
        expected_claims=[],
    )
    assert documents(q, [], EV)["all5"] is None
    assert score(q, [], EV, SPANS)["recall"] is None
    assert score(q, [], EV, SPANS)["all"] is None


@pytest.mark.parametrize(
    "bits,cause",
    [
        ("0000", "retrieval_miss"),
        ("1000", "fusion_loss"),
        ("1100", "ranking_loss"),
        ("1110", "context_loss"),
        ("0001", "context_recovery"),
    ],
)
def test_loss(bits, cause):
    stages = {
        k: measure(["c"] if bit == "1" else [])
        for k, bit in zip(("union", "merged", "final", "context"), bits, strict=True)
    }
    assert attribute(stages)[cause] == ["c1"]


def test_parent_and_budget(tiny):
    corpus, sections, ev, keys = tiny
    hits = [Hit(corpus.chunks[keys[0]], 1, 1)]
    child = build_context(corpus, hits, Settings())
    parent = build_context(corpus, hits, Settings(context="parent"))
    limited = build_context(
        corpus, hits, Settings(context="parent", max_context_chars=len(child.text))
    )
    assert len(child.evidence) == len(limited.evidence) == 1
    assert len(parent.evidence) == 2 and keys[1] in limited.skipped_ids
    assert child.text == limited.text


def test_generation_not_scored():
    q = case()
    a = Answer(text="十天", citations=["x"], behavior="answer", visible={"y": "原文"})
    r = evaluate(q, {}, a)
    assert r["semantic"] is None and not r["deterministic"]["citation_validity"]


def test_independent_dimensions():
    r = fixtures()
    assert r[1]["semantic"]["correctness"]["verdict"] == "yes"
    assert r[1]["semantic"]["faithfulness"]["verdict"] == "no"
    assert (
        r[1]["deterministic"]["citation_validity"]
        and r[1]["semantic"]["citation_accuracy"]["verdict"] == "no"
    )
    assert r[2]["semantic"]["faithfulness"]["verdict"] == "yes" and r[2]["semantic"][
        "missing"
    ] == ["c2"]
    assert r[3]["semantic"]["correctness"] != r[4]["semantic"]["correctness"]


def test_refusal_partial_clarification():
    r = fixtures()
    for i in [5, 7, 8]:
        assert (
            r[i]["semantic"]["abstention_quality"]["verdict"] == "yes"
            and r[i]["deterministic"]["behavior_match"]
        )
    assert r[6]["semantic"]["abstention_quality"]["verdict"] == "no"
    assert not r[6]["deterministic"]["behavior_match"]


def test_structured_values():
    a = Answer(
        text="15日",
        citations=[],
        behavior="answer",
        visible={},
        quantities={"days": "15"},
        business={"order": "cancelled"},
    )
    d = evaluate(case(), {}, a, quantities={"days": "15"}, business={"order": "paid"})[
        "deterministic"
    ]
    assert d["quantities"]["days"]["match"] and not d["business"]["order"]["match"]
    assert d["citation_validity"] is None


def test_error_not_success():
    a = assess(case(), dict(status="error", error="TimeoutError", ms=1), None, {}, {})
    assert a["earliest"] == "unknown"
    assert summarize([a])["scored"] == 0
    assert not measure([])["all"]


def test_summary_percentiles():
    assert dist([1, 2, 3, None]) == dict(n=3, mean=2, p50=2, p95=2.9)


def test_invalid_quantity():
    q = case(
        expected_claims=[dict(claim_id="bad", claim="16日", evidence_sets=[["a"]])],
        reference_answer="16日",
        inapplicable_evidence=[],
    )
    ev = {"a": dict(document="a", section="s", start=0, end=3, quote="15日")}
    with pytest.raises(ValueError):
        validate(q, ev, {"a": [("x", 0, 3)]}, {("a", "s"): "15日"})


def test_frozen_artifacts():
    lock = read(E / "manifests/lock.json")
    assert all(sha(E / key) == value for key, value in lock["hashes"].items())
    assert len(rows(REG)) == 65
    assert all(
        sha(E.parent / "knowledge_expanded" / v["document"]) == v["sha256"]
        for v in lock["files"].values()
    )
    run = read(E / "results/rc1/run.json")
    assert run["lock"] == sha(E / "manifests/lock.json")
    assert run["corpora"]["v2"]["fingerprint"] == lock["fingerprint"]
    for version in run["corpora"].values():
        for group in version["groups"].values():
            for ds in group["datasets"].values():
                assert sha(E / "results/rc1" / ds["file"]) == ds["hash"]


def test_critical_contract_drift():
    from adaptive_rag.evaluation.quality import verify

    rules = unique(rows(E / "annotations/policy_registry.jsonl"), "rule_id")
    verify(rules)
    rules["return_policy.3"]["requirement"] = "签收后 30 日内提交凭证。"
    with pytest.raises(ValueError, match="return_policy"):
        verify(rules)


def test_fixed_configuration_and_replay():
    from adaptive_rag.evaluation import digest
    from adaptive_rag.evaluation.analyse import sequence
    from adaptive_rag.infra.vector import fingerprint
    from adaptive_rag.retrieval import load_corpus

    run = read(E / "results/rc1/run.json")
    assert run["baseline"] == sha(E / "manifests/phase5.json")
    assert run["capture"] == sha(E.parent / "src/adaptive_rag/evaluation/capture.py")
    corpus = load_corpus(E.parent / "knowledge_expanded")
    assert fingerprint(corpus) == run["corpora"]["v2"]["fingerprint"]
    for raw in rows(E / "results/rc1/v2-development-D.jsonl")[:3]:
        ranks = sequence(raw["trace"])
        assert ranks["final"] == ranks["reranked"][:5]
        hits = [Hit(corpus.chunks[k], 0, i) for i, k in enumerate(ranks["final"], 1)]
        for mode, saved in raw["contexts"].items():
            ctx = build_context(corpus, hits, Settings(context=mode))
            assert digest(ctx.text.encode()) == saved["text_sha256"]


def test_duplicate_query_across_splits():
    other = case(
        id="y",
        case_group="other",
        expected_claims=[
            dict(claim_id="other", claim="other", evidence_sets=[["other"]])
        ],
    )
    with pytest.raises(ValueError, match="duplicate query"):
        isolation({"dev": [case()], "test": [other]}, [])


def test_cannot_map_ambiguous_text(tiny):
    corpus, sections, ev, _ = tiny
    sections["a.md", "举证"] = "abcdeabcde"
    with pytest.raises(ValueError, match="ambiguous"):
        map_spans(ev, sections, corpus)


def test_unknown_does_not_become_verified():
    from adaptive_rag.evaluation.answers import Finding

    assert Finding(reason="未执行").verdict == "not_evaluated"
    with pytest.raises(ValidationError):
        Finding(reason="不确定", verdict="supported")


def test_evidence_budget_is_not_an_exact_whole_doc():
    s = case(inapplicable_evidence=[])
    assert score(s, [], EV, SPANS)["missing"] == ["c1"]
    assert attribute(
        {
            "union": measure(["c"]),
            "merged": measure(["c"]),
            "final": measure(["c"]),
            "context": measure([]),
        }
    ) == {"context_loss": ["c1"]}
