"""Confirm the denominator, Top-5 cutoff and optional E-mode request boundary."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def benchmark():
    script = Path(__file__).resolve().parents[1] / "examples" / "evaluate_retrieval.py"
    spec = importlib.util.spec_from_file_location("retrieval_eval", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_document_metrics_preserve_chunk_positions(benchmark):
    docs = ["x", "x", "a", "a", "y", "b"]
    hit = benchmark.metrics({"a", "b"}, docs[:5], docs)
    assert hit["rr5"] == pytest.approx(1 / 3)
    assert (hit["top1"], hit["any5"], hit["all5"], hit["candidate_all"]) == (0, 1, 0, 1)
    miss = benchmark.metrics({"b"}, docs[:5], docs)
    assert miss["rr5"] == 0 and miss["any5"] == 0
    assert benchmark.metrics({"a"}, [], [])["candidate_any"] == 0


@pytest.mark.asyncio
async def test_e_mode_calls_only_rewrite_with_fake_models(
    benchmark, tmp_path, monkeypatch
):
    calls = []

    class FakeLLM:
        total_tokens = 0

        def __init__(self, key):
            pass

        async def generate(self, system, user):
            calls.append(user)
            return '{"queries":["退款政策"]}'

    class FakeBGE:
        def __init__(self, offline):
            assert offline

        def encode(self, texts):
            return np.ones((len(texts), 2))

    class FakeScorer:
        load_ms = 0.0

        def __init__(self, settings):
            assert settings.offline

        def load(self):
            pass

        def score(self, pairs):
            assert all(pair[0] == "申请退款" for pair in pairs)
            return [0.0] * len(pairs)

    for name, obj in [
        ("OpenAIResponses", FakeLLM),
        ("BGE", FakeBGE),
        ("CrossEncoderScorer", FakeScorer),
    ]:
        monkeypatch.setattr(benchmark, name, obj)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text(
        json.dumps(dict(id="test", query="申请退款", relevant_doc_ids=["faq"])),
        encoding="utf8",
    )
    args = SimpleNamespace(
        live_rewrite=True,
        dataset=dataset,
        text_mode="section",
        recall_k=8,
        reranker_model="fake",
        device="cpu",
        batch_size=8,
        output=tmp_path / "summary.json",
        details=tmp_path / "details.json",
    )
    await benchmark.run(args)
    assert calls == ["申请退款"]
    rows = json.loads(args.details.read_text(encoding="utf8"))
    assert set(rows) == {"E"}
    assert rows["E"][0]["trace"]["queries"] == ["申请退款", "退款政策"]
    assert not rows["E"][0]["failures"]
