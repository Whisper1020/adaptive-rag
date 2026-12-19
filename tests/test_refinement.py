import json
import sys

import numpy as np
import pytest

from adaptive_rag import cli
from adaptive_rag.config import Settings
from adaptive_rag.pipeline import RAGPipeline
from adaptive_rag.providers.reranker import CrossEncoderScorer
from adaptive_rag.retrieval import load_corpus
from adaptive_rag.retrieval.query_rewrite import QueryRewriter


class Model:
    def __init__(self, output):
        self.calls = []
        self.output = output

    async def generate(self, system, user):
        self.calls.append((system, user))
        if isinstance(self.output, Exception):
            raise self.output
        return self.output if isinstance(self.output, str) else json.dumps(self.output)


class Encoder:
    def encode(self, texts):
        return np.array([[1, 0] if "赠品" in t else [0, 1] for t in texts])


class Scores:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def score(self, pairs):
        self.calls.append(pairs)
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


@pytest.fixture
def db(tmp_path):
    (tmp_path / "policy.md").write_text(
        "# 商城\n## 门槛\n满59元包邮\n## 优惠\n赠品活动\n## 售后\n申请退款",
        encoding="utf8",
    )
    return load_corpus(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output",
    [
        "bad",
        "{}",
        {"queries": []},
        {"queries": [42]},
        {"queries": ["", " Q "]},
        {"queries": ["a", "b", "c", "d"]},
        RuntimeError("private"),
    ],
)
async def test_bad_rewrite(output):
    result = await QueryRewriter(Model(output)).rewrite("q")
    assert result.queries == ["q"] and result.reason and "private" not in result.reason


@pytest.mark.asyncio
async def test_rewriter_anchors_order_limit_and_duplicates():
    model = Model(
        {"queries": ["新疆NEW10满99元", " NEW10 新疆满59元 ", "new10  新疆满59元"]}
    )
    rewriter = QueryRewriter(model)
    q = "新疆满59元NEW10"
    assert (await rewriter.rewrite(q, 4)).queries == [q, "NEW10 新疆满59元"]
    assert model.calls[0][1] == q
    model.output = {"queries": ["一", "二", "三"]}
    assert (await rewriter.rewrite("原文")).queries == ["原文", "一"]
    assert (await rewriter.rewrite("原文", 3)).queries == ["原文", "一", "二"]
    assert (await rewriter.rewrite("原文", 1)).queries == ["原文"]
    assert len(model.calls) == 3
    assert (await QueryRewriter(None).rewrite("原文")).reason


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["dense", "bm25", "hybrid"])
async def test_retrieval_modes(db, kind):
    model = Model("unused")
    result = await RAGPipeline(
        db,
        Encoder() if kind != "bm25" else None,
        settings=Settings(retriever=kind),
        rewrite_model=model,
    ).ask("包邮")
    assert result.hits[0].source == ("rrf" if kind == "hybrid" else kind)
    assert result.context.evidence and not model.calls
    assert result.trace["queries"] == ["包邮"]
    assert result.answer is None


@pytest.mark.asyncio
async def test_offline_forbids_model_and_retains_parent(db):
    model = Model({})
    pipeline = RAGPipeline(
        db,
        Encoder(),
        model,
        Settings(
            retriever="hybrid", offline=True, rewrite=True, context="parent", top_k=1
        ),
    )
    result = await pipeline.ask("包邮")
    assert len(result.hits) == 1 and len(result.context.evidence) == 3
    assert not model.calls and result.trace["failures"] == ["rewrite: offline"]


@pytest.mark.asyncio
async def test_rewrite_rejects_changed_region_and_time():
    model = Model({"queries": ["西藏7天", "新疆7小时", "新疆7天寄达"]})
    assert (await QueryRewriter(model).rewrite("新疆7天")).queries == [
        "新疆7天",
        "新疆7天寄达",
    ]


@pytest.mark.asyncio
async def test_multi_query_merge_no_rerank_and_full_chain(db):
    rewrite = Model({"queries": ["赠品"]})
    settings = Settings(retriever="hybrid", rewrite=True, recall_k=1, top_k=1)
    plain = await RAGPipeline(
        db, Encoder(), settings=settings, rewrite_model=rewrite
    ).ask("包邮")
    assert plain.trace["queries"] == ["包邮", "赠品"]
    assert len(plain.trace["merged"]) == 2
    assert plain.hits[0].chunk.section == "门槛"
    for r in plain.trace["runs"]:
        assert all(len(r[k]) == 1 for k in ["dense", "bm25", "rrf"])
    scorer = Scores([-0.1, 0.9])
    gift = list(db.chunks)[1]
    answer = Model({"answer": "见活动", "citation_chunk_ids": [gift], "refused": False})
    full = RAGPipeline(
        db,
        Encoder(),
        answer,
        Settings(retriever="hybrid", rewrite=True, rerank=True, recall_k=1, top_k=1),
        rewrite_model=rewrite,
        scorer=scorer,
    )
    result = await full.ask("包邮")
    assert scorer.calls == [[("包邮", "门槛\n满59元包邮"), ("包邮", "优惠\n赠品活动")]]
    assert result.hits[0].score == 0.9 and result.hits[0].rank == 1
    assert result.hits[0].source == "rerank"
    assert [h["score"] for h in result.trace["reranked"]] == [0.9, -0.1]
    assert result.citations == [db.chunks[gift]] and not result.answer.refused
    assert "包邮" in answer.calls[0][1] and not result.trace["failures"]


@pytest.mark.asyncio
async def test_cross_query_provenance_and_stable_rerank(db):
    result = await RAGPipeline(
        db,
        Encoder(),
        settings=Settings(retriever="hybrid", rerank=True, rewrite=True),
        rewrite_model=Model({"queries": ["赠品"]}),
        scorer=Scores([0.0, 0.0, 0.0]),
    ).ask("包邮")
    assert all(ids == [1, 2] for ids in result.trace["origins"].values())
    assert [h.chunk.chunk_id for h in result.hits] == [
        h["id"] for h in result.trace["merged"]
    ]
    assert len(result.hits) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output",
    [
        [1, 2],
        [1, 2, float("nan")],
        [1, 2, float("inf")],
        [[1], [2], [3]],
        ["1", "2", "3"],
        OSError("private"),
    ],
)
async def test_rerank_fallback(db, output):
    result = await RAGPipeline(
        db,
        Encoder(),
        settings=Settings(retriever="hybrid", rerank=True, top_k=2),
        scorer=Scores(output),
    ).ask("包邮")
    assert result.trace["failures"][0].startswith("rerank:")
    assert result.trace["reranked"] is None and "private" not in str(result.trace)
    assert result.trace["final"] == result.trace["merged"][:2]


@pytest.mark.asyncio
async def test_empty_candidates_do_not_load_scorer_or_generate(db):
    model = Model("unused")
    s = Settings(retriever="bm25", rerank=True)
    scorer = CrossEncoderScorer(s)
    result = await RAGPipeline(db, model=model, settings=s, scorer=scorer).ask(
        "NO_SUCH_CODE"
    )
    assert not result.hits and scorer.model is None and not model.calls
    assert result.answer.refused and not result.trace["failures"]


@pytest.mark.asyncio
async def test_failed_index_initialization(db):
    class Bad:
        def encode(self, texts):
            raise OSError("private")

    result = await RAGPipeline(db, Bad(), settings=Settings(retriever="hybrid")).ask(
        "包邮"
    )
    assert result.hits and result.trace["failures"] == ["dense: index init OSError"]


def test_lazy_local_cross_encoder(monkeypatch):
    from types import SimpleNamespace

    calls = []

    class Local:
        def __init__(self, name, **kwargs):
            calls.append((name, kwargs))

        def predict(self, pairs, **kwargs):
            assert kwargs["batch_size"] == 2
            return np.array([1.0] * len(pairs))

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=Local)
    )
    scorer = CrossEncoderScorer(Settings(offline=True, reranker_batch_size=2))
    assert scorer.score([]) == [] and not calls
    for _ in range(2):
        assert scorer.score([("a", "b")]) == [1.0]
    assert calls == [
        (
            "BAAI/bge-reranker-base",
            dict(device="cpu", max_length=512, local_files_only=True),
        )
    ]


@pytest.mark.parametrize("flag", ["--offline", "--retrieve-only"])
def test_cli_lexical_only_and_no_api(db, tmp_path, monkeypatch, capsys, flag):
    def unexpected(*args, **kwargs):
        pytest.fail("unexpected model")

    monkeypatch.setattr(cli, "BGE", unexpected)
    monkeypatch.setattr(cli, "OpenAIResponses", unexpected)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rag",
            "--retriever",
            "bm25",
            flag,
            "--rewrite",
            "--json",
            "--knowledge",
            str(tmp_path),
            "包邮",
        ],
    )
    assert cli.main() == 0
    data = json.loads(capsys.readouterr().out)
    assert data["hits"][0]["source"] == "bm25"
    assert data["trace"]["failures"] and data["trace"]["queries"] == ["包邮"]
    assert data["answer"] is None
