import asyncio
from types import SimpleNamespace

import pytest

from adaptive_rag.evaluation import rows
from adaptive_rag.evaluation.live import CAP, IDS, LIMIT, Meter, client, questions
from adaptive_rag.providers.openai import request_tokens


class Stub:
    def __init__(self, usage=10):
        self.usage = usage
        self.calls = 0

    async def generate(self, system, user):
        self.calls += 1
        if self.usage == "error":
            raise TimeoutError()
        request_tokens.set(self.usage)
        return "{}"


def test_locked_sample_and_no_default_api():
    assert [k for k, q in questions() if q] == list(IDS)
    assert len(set(IDS)) == 12
    assert client(SimpleNamespace(live=False)) is None


def test_ledger_and_exclusive_run(tmp_path):
    path = tmp_path / "events.jsonl"
    m = Meter(Stub(), path)
    assert asyncio.run(m.generate("规则", "题")) == "{}"
    before, after = rows(path)
    assert before["reserve"] > 1600
    assert m.tokens == after["response"]["tokens"] == 10
    assert m.count == 1
    with pytest.raises(FileExistsError):
        Meter(Stub(), path)


@pytest.mark.parametrize(
    ("calls", "tokens"), [(LIMIT, 0), (0, CAP - 1600), (0, CAP - 2113)]
)
def test_refuse_before_dispatch(tmp_path, calls, tokens):
    m = Meter(Stub(), tmp_path / "log")
    m.count, m.tokens = calls, tokens
    with pytest.raises(RuntimeError, match="budget"):
        asyncio.run(m.generate("规则", "题"))
    assert not m.client.calls and not rows(m.path)


@pytest.mark.parametrize("usage", [None, 0, True, 99999, "error"])
def test_fail_closed_even_if_node_falls_back(tmp_path, usage):
    m = Meter(Stub(usage), tmp_path / "log")
    with pytest.raises((RuntimeError, TimeoutError)):
        asyncio.run(m.generate("s", "q"))
    with pytest.raises(RuntimeError, match="unaccounted"):
        asyncio.run(m.generate("s", "q"))
    assert m.client.calls == 1 and len(rows(m.path)) == 1


def test_review_preserves_separation_between_retrieval_and_generation():
    from adaptive_rag.evaluation.review_live import load_pairs, visible

    pairs = load_pairs()
    refused = pairs["d018", "Adaptive"]
    assert refused["context"] and not visible(refused)
    assert visible(pairs["d018", "D"])
    assert pairs["d058", "Adaptive"]["trace"]["retrieval_rounds"] == 3


def test_review_rejects_missing_pair_or_corrupt_usage(tmp_path, monkeypatch):
    from adaptive_rag.evaluation import read, render, save
    from adaptive_rag.evaluation import review_live as review

    source = review.OUT
    records = rows(source / "pairs.jsonl")
    save(tmp_path / "meta.json", read(source / "meta.json"))
    monkeypatch.setattr(review, "OUT", tmp_path)

    def write(items):
        (tmp_path / "pairs.jsonl").write_text(
            "\n".join(map(render, items)), encoding="utf8"
        )

    write(records[:-1])
    with pytest.raises(ValueError, match="pairs"):
        review.load_pairs()
    records[0]["calls"][0]["tokens"] += 1
    write(records)
    with pytest.raises(ValueError, match="usage"):
        review.load_pairs()
