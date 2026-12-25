"""Supplementary evaluation invariants, without a network client or paid samples."""

import pytest

from adaptive_rag.agents.intent import INTENT
from adaptive_rag.evaluation import read, render, rows
from adaptive_rag.evaluation import supplement as runner
from adaptive_rag.evaluation import supplement_plan as plan
from adaptive_rag.evaluation import supplement_score as score
from adaptive_rag.evaluation.supplement_data import normalize
from adaptive_rag.providers.openai import request_tokens


def test_frozen_sample():
    plan.verify()
    sample = plan.sample()
    assert sample == read(plan.SAMPLE)
    assert set(sample["excluded"]).isdisjoint(sample["order"])
    assert {k: len(v) for k, v in sample["strata"].items()} == plan.QUOTAS
    assert len(set(sample["order"])) == 40
    batch = plan.tasks("generation")
    assert len(batch) == 80 and "".join(x[1] for x in batch) == "ABBA" * 20
    assert all(
        a[0] == b[0] and a[2] == b[2]
        for a, b in zip(batch[::2], batch[1::2], strict=True)
    )
    assert sum(bool(c.required) for c in plan.gold().values()) == 36


def test_independent():
    assert len(plan.intents()) == 140
    assert len(plan.LABELS) == 14
    assert normalize("订单 ORD10002?") == normalize("订单ORD_10001")
    assert not read(plan.AUDIT)["historical"]["flagged"]
    assert len(read(plan.AUDIT)["live_subset"]) == 14
    assert [(k, q) for k, _, q in plan.tasks("rules")] == [
        (k, q) for k, _, q in plan.tasks("intent")
    ]


def test_drift(tmp_path, monkeypatch):
    p = tmp_path / "plan.json"
    p.write_text("{}")
    monkeypatch.setattr(plan, "PLAN", p)
    with pytest.raises(ValueError):
        plan.verify()
    with pytest.raises(FileExistsError):
        plan.freeze()


def test_duplicates(tmp_path, monkeypatch):
    data = rows(plan.CASES)
    data[1]["query"] = data[0]["query"]
    f = tmp_path / "bad.jsonl"
    f.write_text("\n".join(map(render, data)), encoding="utf8")
    monkeypatch.setattr(plan, "CASES", f)
    with pytest.raises(ValueError, match="duplicate"):
        plan.intents()


@pytest.mark.asyncio
@pytest.mark.parametrize("limits", [(1, 99999), (10, 2154)])
async def test_per_batch_limits(tmp_path, limits):
    provider = runner.BatchMeter(runner.Stub(), tmp_path / "log", limits)
    provider.start("a")
    with pytest.raises(RuntimeError, match="budget"):
        if limits[0] == 1:
            await provider.generate(INTENT, "short")
            provider.start("b")
        await provider.generate(INTENT, "short")
    assert provider.attempts == int(limits[0] == 1)
    assert provider.total == 10 * provider.attempts


@pytest.mark.asyncio
async def test_cross_turn_reservation_and_ledger(tmp_path):
    cost = (
        runner.estimate(INTENT, "x") + runner.Budget().reserve + runner.Budget().margin
    )
    log = tmp_path / "log"
    m = runner.BatchMeter(runner.Stub(), log, (9, cost + 10))
    for i in range(2):
        m.start(str(i))
        await m.generate(INTENT, "x")
        assert m.calls[0]["n"] == i + 1
    m.start("2")
    with pytest.raises(RuntimeError, match="budget"):
        await m.generate(INTENT, "x")
    assert [r["global_n"] for r in rows(log)] == [1] * 3 + [2] * 3
    assert m.total == 20 and m.attempts == 2
    with pytest.raises(FileExistsError):
        runner.BatchMeter(runner.Stub(), log, (9, 99999))


@pytest.mark.asyncio
@pytest.mark.parametrize("usage", [None, 7])
async def test_bad_usage_stops_even_on_fallback(tmp_path, usage):
    class Broken:
        async def generate(self, *args):
            request_tokens.set(usage)
            self.last_usage = {}
            return "{}"

    m = runner.BatchMeter(Broken(), tmp_path / "ledger", (5, 9000))
    result = await runner.classify("查下运单", m)
    assert result["trace"]["initial_source"] == "fallback"
    assert m.blocked == ("unaccounted" if usage is None else "usage_split")
    with pytest.raises(RuntimeError):
        await m.generate(INTENT, "q")
    assert m.attempts == 1


@pytest.mark.asyncio
async def test_invalid_label_reported(tmp_path):
    class Invalid(runner.Stub):
        async def generate(self, *args):
            await super().generate(*args)
            return '{"label":"unknown"}'

    m = runner.BatchMeter(Invalid(), tmp_path / "ledger", (5, 9000))
    result = await runner.classify("查询进度", m)
    assert "ValidationError" in result["trace"]["failure"]
    assert not m.blocked and m.total == 10


def test_confusion_and_zero_predictions():
    fake = [
        dict(
            id=str(i),
            ms=i,
            expected=y,
            prediction="a",
            calls=[],
            trace={"initial_source": "rules", "source": "rules"},
        )
        for i, y in enumerate("aab")
    ]
    stats = score.intent_metrics(fake, ["a", "b"])
    assert stats["matrix_actual_rows"]["b"]["a"] == 1
    assert stats["accuracy"] == score.ratio(2, 3)
    assert stats["macro"]["f1"] == pytest.approx(0.4)
    assert stats["per_label"]["b"]["precision"] == 0
    assert stats["ms"]["p95"] == pytest.approx(1.9)


def judgment(value):
    return dict(passed=value, reason="fixture")


def graded(facts, coverage, behavior="answer", cite=True):
    case = next(x for x in plan.gold().values() if len(x.required) > 1)
    r = dict(
        id=case.id,
        arm="A",
        ms=3,
        trace=dict(failures=[]),
        answer=dict(answer="示例", citation_chunk_ids=["k"] if cite else []),
        context=render(dict(id="k", content="证据")),
        calls=[dict(generation=True, tokens=4, input_tokens=3, output_tokens=1)],
    )
    rating = score.Rating(
        code="x",
        necessary={
            c.claim_id: judgment(i < coverage) for i, c in enumerate(case.required)
        },
        behavior=behavior,
        appropriate=judgment(True),
        relevant=judgment(True),
        citations={"k": judgment(True)} if cite else {},
        statements=[
            dict(
                text="示例" + str(i),
                support=s,
                correct=None if s == "na" else s != "contradicted",
                reason="fixture",
                evidence=["k"] if s in ("supported", "contradicted") else [],
            )
            for i, s in enumerate(facts)
        ],
    )
    return score.grade(case, r, rating)


def test_faith_and_completeness_separate():
    a = graded(["supported"], 1)
    b = graded(["unsupported", "contradicted", "supported"], 2)
    c = graded(["na"], 0, "abstain", False)
    assert a["faith"] == 1 and not a["full"] and a["correct"]
    assert not b["full"] and not b["correct"]
    assert c["faith"] is None and c["overrefusal"] and c["coverage"] == 0
    stats = score.aggregate([a, b, c])
    assert stats["averages"]["faith"]["value"] == pytest.approx(2 / 3)
    assert stats["unsupported_ratio"] == score.ratio(2, 4)
    assert stats["averages"]["any_unsupported"] == score.ratio(1, 2)
    assert stats["averages"]["coverage"]["denominator"] == 3
    assert stats["averages"]["citation_valid"] == score.ratio(2, 2)
    assert score.compare(a, b)["effect"] == "tradeoff"


def test_correct_but_unsupported():
    a = graded(["unsupported"], 10)
    assert a["full"] and a["faith"] == 0
    assert score.compare(a, graded(["supported"], 10))["effect"] == "improved"


def test_no_statements_no_credit():
    assert score.ratio(0, 0)["value"] is None
    with pytest.raises(ValueError):
        graded(["na"], 1)


def test_incomplete_prevents_scores(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "DEST", tmp_path)
    assert len(runner.status("generation")["pending"]) == 80
    with pytest.raises(ValueError):
        runner.complete("generation")


def test_no_overwrite(tmp_path):
    p = tmp_path / "score.json"
    score.emit(p, {"a": 1})
    score.emit(p, {"a": 1})
    with pytest.raises(ValueError):
        score.emit(p, {"a": 2})
