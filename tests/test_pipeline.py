import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from adaptive_rag.config import Settings
from adaptive_rag.pipeline import RAGPipeline
from adaptive_rag.providers.openai import ENDPOINT, MODEL, OpenAIResponses
from adaptive_rag.retrieval import load_corpus
from adaptive_rag.retrieval.vector import VectorIndex


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "shipping.md").write_text(
        "# 配送\n## 地区\n新疆属于偏远地区。\n## 费用\n附加费8元。", encoding="utf-8"
    )
    (tmp_path / "faq.md").write_text("## 其他\n售后服务", encoding="utf-8")
    return load_corpus(tmp_path)


class Encoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(texts)
        return np.array([[2, 0] if "费" in t else [0, 100] for t in texts])


class FakeModel:
    def __init__(self, output):
        self.output = output
        self.calls = []

    async def generate(self, system, user):
        self.calls.append((system, user))
        return self.output


FEE = "shipping_6c5f3232_01"
REGION = "shipping_6c5f3232_00"


def response(ids, refused=False):
    return json.dumps(
        {
            "answer": "按政策收取8元。" if not refused else "证据不足",
            "citation_chunk_ids": ids,
            "refused": refused,
        }
    )


def test_full_sample_corpus():
    db = load_corpus(Path(__file__).resolve().parents[1] / "knowledge")
    assert (len(db.documents), len(db.chunks)) == (39, 127)


@pytest.mark.parametrize(
    "mode,prefix", [("section", "费用\n"), ("body", ""), ("full", "配送\n费用\n")]
)
def test_index_modes_normalized_and_reused(corpus, mode, prefix):
    encoder = Encoder()
    index = VectorIndex(corpus, encoder, mode)
    assert prefix + "附加费8元。" in encoder.calls[0]
    np.testing.assert_allclose(np.linalg.norm(index.matrix, axis=1), 1)
    hits = index.search("费用", top_k=99)
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].chunk.chunk_id == FEE and hits[0].score == pytest.approx(1)
    assert hits[1].chunk == next(iter(corpus.chunks.values()))
    index.search("费用")
    assert [len(texts) for texts in encoder.calls] == [3, 1, 1]


@pytest.mark.parametrize(
    "invalid", [[], [[1, 2]], [[0, 0]] * 3, [[float("nan"), 0]] * 3]
)
def test_reject_invalid_embeddings(corpus, invalid):
    class Invalid:
        def encode(self, texts):
            return invalid

    with pytest.raises(ValueError):
        VectorIndex(corpus, Invalid())


def test_bad_query(corpus):
    index = VectorIndex(corpus, Encoder())
    with pytest.raises(ValueError):
        index.search(" ")
    with pytest.raises(ValueError):
        index.search("q", 0)
    index.embedder.encode = lambda texts: [[1, 2, 3]]
    with pytest.raises(ValueError):
        index.search("q")


@pytest.mark.asyncio
async def test_parent_is_citable_but_not_counted_as_hit(corpus):
    model = FakeModel(response([FEE, REGION, FEE]))
    result = await RAGPipeline(
        corpus, Encoder(), model, Settings(top_k=1, context="parent")
    ).ask("费用")
    assert [h.chunk.chunk_id for h in result.hits] == [FEE]
    assert result.answer.citation_chunk_ids == [FEE, REGION]
    assert [c.section for c in result.citations] == ["费用", "地区"]
    assert "新疆" in model.calls[0][1] and "售后" not in model.calls[0][1]


@pytest.mark.asyncio
async def test_exact_budget_blocks_unsent_citation(corpus):
    base = await RAGPipeline(corpus, Encoder(), settings=Settings(top_k=1)).ask("费用")
    budget = len(base.context.text)
    model = FakeModel(response([FEE, REGION]))
    settings = Settings(top_k=1, context="parent", max_context_chars=budget)
    result = await RAGPipeline(corpus, Encoder(), model, settings).ask("费用")
    assert len(result.context.text) == budget
    assert REGION not in model.calls[0][1]
    assert result.answer.refused and not result.citations


@pytest.mark.asyncio
async def test_no_evidence_no_request(corpus):
    model = FakeModel("bad")
    result = await RAGPipeline(
        corpus, Encoder(), model, Settings(max_context_chars=1)
    ).ask("运费")
    assert not model.calls and result.answer.refused


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output",
    [
        "not JSON",
        "{}",
        response([]),
        response(["invented"]),
        response([FEE], True),
        response([], True),
    ],
)
async def test_invalid_or_insufficient_answers(corpus, output):
    result = await RAGPipeline(corpus, Encoder(), FakeModel(output)).ask("费用")
    assert result.answer.refused and not result.citations


@pytest.mark.asyncio
async def test_official_responses_and_citations(corpus):
    def handle(request):
        assert str(request.url) == ENDPOINT
        body = json.loads(request.content)
        assert body["store"] is False and body["model"] == MODEL
        assert "temperature" not in body
        assert FEE in body["input"][1]["content"]
        assert body["text"]["format"]["type"] == "json_object"
        return httpx.Response(
            200,
            json={
                "model": MODEL,
                "status": "completed",
                "usage": {"total_tokens": 123},
                "output": [
                    {"type": "reasoning"},
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": response([FEE])}],
                    },
                ],
            },
        )

    model = OpenAIResponses("sample", transport=httpx.MockTransport(handle))
    result = await RAGPipeline(corpus, Encoder(), model).ask("费用")
    assert model.total_tokens == 123
    assert result.citations[0].source == "shipping.md"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 302, 401, 500])
async def test_provider_failure_never_exposes_key(status):
    def handle(request):
        assert str(request.url) == ENDPOINT
        return httpx.Response(
            status,
            json={"error": "secret-value"},
            headers={"location": "https://example.org"},
        )

    model = OpenAIResponses("secret-value", transport=httpx.MockTransport(handle))
    with pytest.raises(RuntimeError) as error:
        await model.generate("", "")
    assert "secret-value" not in str(error.value)


@pytest.mark.asyncio
async def test_context_override_is_per_question(corpus):
    pipeline = RAGPipeline(corpus, Encoder(), settings=Settings(top_k=1))
    expanded = await pipeline.ask("费用", context_mode="parent")
    default = await pipeline.ask("费用")
    assert expanded.hits == default.hits
    assert len(expanded.context.evidence) == 2
    assert len(default.context.evidence) == 1
