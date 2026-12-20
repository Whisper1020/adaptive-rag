import json
from contextlib import closing

import numpy as np
import pytest
from qdrant_client import QdrantClient

from adaptive_rag.agents.graph import AdaptiveRAG
from adaptive_rag.agents.intent import IntentClassifier, IntentLabel
from adaptive_rag.agents.router import AdaptiveRouter
from adaptive_rag.config import Settings
from adaptive_rag.infra.vector import NumpyVectorStore, QdrantVectorStore, corpus_info
from adaptive_rag.retrieval import load_corpus
from adaptive_rag.services.container import ServiceConfig
from adaptive_rag.services.context import ModelContext


class Encoder:
    def encode(self, texts):
        return np.ones((len(texts), 4))


def test_both_snapshots_and_indexes(monkeypatch):
    names = set()
    with closing(QdrantClient(":memory:")) as client:
        for folder, v, n, m in [
            ("knowledge", "v1", 39, 127),
            ("knowledge_expanded", "v2-rc1", 152, 805),
        ]:
            monkeypatch.setenv("KNOWLEDGE_DIR", folder)
            corpus = load_corpus(ServiceConfig.env().knowledge)
            info = corpus_info(corpus)
            assert (info["version"], info["documents"], info["chunks"]) == (v, n, m)
            local = NumpyVectorStore(corpus, Encoder(), "section")
            remote = QdrantVectorStore(client, local, info["fingerprint"])
            assert local.healthy() and remote.healthy()
            assert len(local.matrix) == client.count(remote.collection).count == m
            names.add(remote.collection)
    assert len(names) == 2


class Script:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    async def generate(self, system, user):
        self.prompts.append((system, user))
        if not self.responses:
            pytest.fail("unplanned call")
        return json.dumps(self.responses.pop(0), ensure_ascii=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "q,label,strategy",
    [
        ("客服的辅助功能要怎么调？", "out_of_scope", "single"),
        (
            "人工客服排队期间切换到订单页面会退出吗，前面还有多少人？",
            "human_handoff",
            "multi",
        ),
        ("排队时去看订单会退出吗，今天前面还有多少位？", "order_inquiry", "multi"),
        ("人工客服队列中断线了会保留位置吗？", "human_handoff", "single"),
        ("帮我查询订单 ORD10001，客服排队太久", "order_inquiry", "agent"),
        ("排队等太久了，帮我转人工客服", "human_handoff", "agent"),
    ],
)
async def test_service_topics(q, label, strategy):
    model = Script(dict(label=label, rationale="stub", confidence=0.9))
    intent, _ = await IntentClassifier().classify(q, model)
    route, _ = await AdaptiveRouter().route(q, intent, None)
    assert route.strategy == strategy
    if strategy != "agent":
        assert intent.label == IntentLabel.FAQ_POLICY
        assert ModelContext("ORD10001", 1, (), "normal").resolve(q) == (q, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,reason",
    [
        ("independent", None),
        ("unacknowledged", "incomplete"),
        ("prerequisite", "insufficient"),
        ("invalid_id", "grader_unavailable"),
        ("wrong_citation", "incomplete"),
        ("unsupported", "validation_failed"),
        ("no_evidence", "insufficient"),
    ],
)
async def test_independent_gap_gate(tmp_path, mode, reason):
    (tmp_path / "shipping.md").write_text(
        "# 配送\n## 存放\n包装须直立存放。\n## 退回\n保留标签。", encoding="utf8"
    )
    corpus = load_corpus(tmp_path)
    cid, other = list(corpus.chunks)
    intent = dict(label="faq_policy", confidence=1.0, rationale="政策")
    route = dict(complexity="multi_hop", confidence=1.0, rationale="多项")
    ids = (
        []
        if mode in ("prerequisite", "no_evidence")
        else ["unknown"]
        if mode == "invalid_id"
        else [cid]
    )
    grade = dict(
        relevant=mode != "no_evidence",
        sufficient=False,
        missing_aspect="退款资格" if mode == "prerequisite" else "替换容量",
        independent_ids=ids,
    )
    draft = dict(
        answer="包装须直立存放。当前证据无法确认替换容量。",
        citation_chunk_ids=[other if mode == "wrong_citation" else cid],
        refused=False,
    )
    check = dict(
        supported=mode != "unsupported",
        complete=True,
        gap_acknowledged=mode != "unacknowledged",
    )
    model = Script(intent, route, grade, draft, check)
    cfg = Settings.adaptive(
        retriever="bm25",
        rerank=False,
        max_retrieval_hops=1,
        max_correction_attempts=0,
        business_db_path=tmp_path / "db",
    )
    graph = AdaptiveRAG(corpus, model=model, settings=cfg)
    try:
        r = await graph.ask(
            "直立存放的包装符合退款资格吗？"
            if mode == "prerequisite"
            else "包装怎么存放，替换容量多少？"
        )
        assert r.trace["refusal_reason"] == reason
        assert r.answer.refused == (reason is not None)
        if not reason:
            assert r.trace["retrieval_status"] == "partial"
            assert "替换容量" in model.prompts[-1][1]
            assert r.answer.citation_chunk_ids == [cid]
        if mode in ("prerequisite", "invalid_id", "no_evidence"):
            assert "generate" not in r.trace["nodes"]
    finally:
        await graph.close()


def test_final_schedule():
    from adaptive_rag.evaluation.final64 import schedule

    tasks = schedule()
    assert len(tasks) == 36 and len({k for k, a, q in tasks}) == 12
    for k in {key for key, a, q in tasks}:
        selected = [r for r in tasks if r[0] == k]
        assert {r[1] for r in selected} == set("ABC")
        assert len({r[2] for r in selected}) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage,before,blocked",
    [
        (dict(input_tokens=20, output_tokens=10), 0, None),
        ({}, 0, "usage_split"),
        ({}, 179000, "budget"),
    ],
)
async def test_final_meter(tmp_path, usage, before, blocked):
    from adaptive_rag.evaluation.final64 import FinalMeter
    from adaptive_rag.providers.openai import request_tokens

    class Provider:
        last_usage = usage

        async def generate(self, system, user):
            request_tokens.set(30)
            return "{}"

    meter = FinalMeter(Provider(), tmp_path / "events")
    meter.tokens = before
    if blocked:
        with pytest.raises(RuntimeError, match=blocked):
            await meter.generate("s", "q")
        assert meter.count == int(blocked == "usage_split")
    else:
        await meter.generate("s", "q")
        assert (
            meter.calls[0]["input_tokens"] == 20
            and meter.calls[0]["output_tokens"] == 10
        )


def test_do_not_credit_wrong_but_complete():
    from adaptive_rag.evaluation.score64 import aggregate

    row = dict(
        expected="answer",
        behavior="answer",
        deterministic=dict(behavior_match=True, citation_validity=None),
        ms=1,
        requests=1,
        input_tokens=20,
        output_tokens=10,
        rounds=1,
        corrections=0,
        semantic={
            k: {"verdict": v}
            for k, v in dict(
                correctness="no",
                completeness="yes",
                faithfulness="no",
                citation_accuracy="not_applicable",
                abstention_quality="not_applicable",
                verification_error="not_evaluated",
            ).items()
        },
    )
    result = aggregate([row])
    assert result["correct_and_complete"] == [0, 1]
    assert result["partial_retained"] == result["valid_citations"] == [0, 0]


def test_regression_carries_test_usage():
    from adaptive_rag.evaluation.regress64 import previous_spend

    sample = dict(id="example", arm="A", query="q", calls=[dict(n=1, tokens=47)])
    usage = dict(completed=1, attempts=1, known_tokens=47, blocked=None)
    tasks = [("example", "A", "q")]
    assert previous_spend([sample], usage, tasks) == (1, 47)
    for invalid in [
        dict(attempts=0),
        dict(known_tokens=0),
        dict(blocked="budget"),
        dict(completed=0),
    ]:
        with pytest.raises(ValueError):
            previous_spend([sample], usage | invalid, tasks)
