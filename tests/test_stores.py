import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from uuid import uuid4

import numpy as np
import pytest
from qdrant_client import QdrantClient
from redis import Redis

from adaptive_rag.config import Settings
from adaptive_rag.infra.cache import (
    CachedHybrid,
    InMemoryRateLimiter,
    MemoryRetrievalCache,
    NoOpCache,
    RedisRateLimiter,
    RedisRetrievalCache,
)
from adaptive_rag.infra.vector import NumpyVectorStore, QdrantVectorStore, fingerprint
from adaptive_rag.retrieval.ingest import load_corpus
from adaptive_rag.services.runtime import Binding, binding
from adaptive_rag.tools.base import ToolContext


class Encoder:
    def __init__(self, dim=4):
        self.dim = dim

    def encode(self, rows):
        return np.ones((len(rows), self.dim))


class Broken:
    backend = "broken"

    def __getattr__(self, key):
        raise ConnectionError()


def mini(tmp_path):
    (tmp_path / "a.md").write_text("# 配送政策\n北京顺丰配送", encoding="utf8")
    (tmp_path / "b.md").write_text("# 售后政策\n退货说明", encoding="utf8")
    return load_corpus(tmp_path)


def check_snapshots(tmp_path, client, prefix):
    original = mini(tmp_path)

    def index(corpus, dim=4):
        return QdrantVectorStore(
            client, NumpyVectorStore(corpus, Encoder(dim)), fingerprint(corpus), prefix
        )

    first = index(original)
    assert first.collection == index(original).collection and first.healthy()
    assert first.collection != index(original, 7).collection
    sample = client.scroll(first.collection, limit=1)[0][0]
    assert (
        set(
            "chunk_id document_id parent_id title content section chunk_index source".split()
        )
        <= sample.payload.keys()
    )
    (tmp_path / "a.md").write_text("# 配送政策\n新规则", encoding="utf8")
    (tmp_path / "b.md").unlink()
    current = index(load_corpus(tmp_path))
    hits = current.search("新规则", 5)
    assert (
        first.collection != current.collection
        and len(hits) == 1
        and "新规则" in hits[0].chunk.content
    )


@pytest.mark.filterwarnings("ignore:Local mode performs exact.*:UserWarning")
def test_vectors(tmp_path):
    with closing(QdrantClient(":memory:")) as client:
        check_snapshots(tmp_path, client, "test")


def test_cache_and_degrade(tmp_path):
    c = mini(tmp_path)
    dense = NumpyVectorStore(c, Encoder())
    cache = MemoryRetrievalCache()

    def run(
        query="退货", backend=dense, bm=dense, version="a", fallback=None, store=cache
    ):
        return CachedHybrid(
            backend, bm, Settings.adaptive(), store, c, version, fallback
        ).recall(query, 2)

    a = run()
    assert (
        a.cache_status == "miss"
        and run().hits == a.hits
        and run().cache_status == "hit"
    )
    assert run(version="b").cache_status == "miss"
    for q in ["我的信息", "ORD10003", "手机号", "abc@abc.cn"]:
        assert run(q).cache_status == "bypass"
    marker = binding.set(
        Binding(ToolContext("u_demo", "s", "t"), lambda _: None, private=True)
    )
    try:
        assert run().cache_status == "bypass"
    finally:
        binding.reset(marker)
    for key in cache.entries:
        cache.put(key, '[["wrong-id",12]]')
    assert run().cache_status == "error" and run().cache_status == "hit"
    assert run(store=NoOpCache()).cache_status == "bypass"
    assert run("未知", Broken(), fallback=dense).backend == "numpy"
    assert run("未知", Broken()).backend == "bm25"
    assert run("未知").cache_status == "miss"
    with pytest.raises(RuntimeError):
        run("失败", Broken(), Broken())
    assert run(store=RedisRetrievalCache(Broken())).hits
    limiter = RedisRateLimiter(Broken(), 1)
    assert limiter.allow("a") and not limiter.allow("a") and limiter.backend == "memory"


def test_local_window(monkeypatch):
    monkeypatch.setattr(time, "monotonic", lambda: 0)
    limiter = InMemoryRateLimiter(1, 10)
    cache = MemoryRetrievalCache(10)
    cache.put("k", "v")
    assert limiter.allow("a") and not limiter.allow("a") and cache.get("k") == "v"
    monkeypatch.setattr(time, "monotonic", lambda: 10)
    assert limiter.allow("a") and cache.get("k") is None


def real_stores(tmp_path, redis_url, qdrant_url):
    nonce = uuid4().hex
    with closing(QdrantClient(url=qdrant_url, check_compatibility=False)) as client:
        check_snapshots(tmp_path, client, "test_" + nonce)
    with Redis.from_url(redis_url, decode_responses=True) as redis:
        cache = RedisRetrievalCache(redis, 1)
        c = load_corpus(tmp_path)
        dense = NumpyVectorStore(c, Encoder())

        def cached(version):
            return CachedHybrid(
                dense, dense, Settings.adaptive(), cache, c, nonce + version
            ).recall("配送", 2)

        assert cached("v1").cache_status == "miss"
        assert cached("v1").cache_status == "hit"
        assert cached("v2").cache_status == "miss"
        limiter = RedisRateLimiter(redis, 3, 1)
        with ThreadPoolExecutor(8) as pool:
            assert sum(pool.map(limiter.allow, [nonce] * 12)) == 3
        assert limiter.backend == "redis"
        time.sleep(1.1)
        assert cached("v1").cache_status == "miss" and limiter.allow(nonce)


if __name__ == "__main__":
    import os
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as root:
        real_stores(Path(root), os.environ["REDIS_URL"], os.environ["QDRANT_URL"])
    print("Qdrant snapshot and Redis TTL, version, concurrent window passed")
