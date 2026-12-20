"""Cache only static fused candidates. Never cache text, answers, actions or identities."""

import json
import logging
import math
import re
import time
from collections import OrderedDict, deque
from hashlib import sha256
from threading import Lock
from typing import Protocol
from uuid import uuid4

from ..retrieval.base import Hit
from ..retrieval.hybrid import HybridRetriever, Recall
from ..services.runtime import binding

log = logging.getLogger("adaptive.infra")


class RetrievalCache(Protocol):
    def get(self, key: str) -> str | None: ...
    def put(self, key: str, value: str) -> None: ...


class NoOpCache:
    backend = "off"

    def get(self, key):
        return None

    def put(self, key, value):
        pass


class MemoryRetrievalCache:
    backend = "memory"

    def __init__(self, ttl=60, limit=1024):
        self.entries = OrderedDict()
        self.lock = Lock()
        self.ttl = ttl
        self.limit = limit

    def get(self, key):
        with self.lock:
            if key in self.entries:
                end, value = self.entries[key]
                if time.monotonic() < end:
                    return value
                del self.entries[key]
        return None

    def put(self, key, value):
        with self.lock:
            self.entries[key] = time.monotonic() + self.ttl, value
            if len(self.entries) > self.limit:
                self.entries.popitem(last=False)


class RedisRetrievalCache:
    backend = "redis"

    def __init__(self, client, ttl=60):
        self.client = client
        self.ttl = ttl

    def get(self, key):
        return self.client.get(key)

    def put(self, key, value):
        self.client.set(key, value, ex=self.ttl)


class MissingIndex:
    backend = "unavailable"

    def __init__(self, name):
        self.name = name

    def search(self, query, top_k):
        raise RuntimeError(self.name + " unavailable")


class CachedHybrid(HybridRetriever):
    def __init__(self, dense, bm25, settings, cache, corpus, version, fallback=None):
        self.complete = dense is not None and bm25 is not None
        super().__init__(
            dense if dense is not None else MissingIndex("dense"),
            bm25 if bm25 is not None else MissingIndex("bm25"),
            settings.rrf_k,
        )
        self.cache = cache
        self.corpus = corpus
        self.fallback = fallback
        self.version = (
            version,
            settings.text_mode,
            settings.top_k,
            settings.retriever,
            settings.rrf_k,
            settings.bm25_k1,
            settings.bm25_b,
        )

    def _restore(self, q, data, k):
        rows = json.loads(data)
        if not isinstance(rows, list) or not rows or len(rows) > k:
            raise ValueError()
        hits = []
        seen = set()
        for pair in rows:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError()
            cid, score = pair
            if (
                cid in seen
                or type(score) not in (float, int)
                or not math.isfinite(score)
                or score <= 0
            ):
                raise ValueError()
            seen.add(cid)
            hits.append(Hit(self.corpus.chunks[cid], score, len(hits) + 1, "rrf"))
        return Recall(q, hits, {"rrf": hits})

    def recall(self, query, top_k):
        ctx = binding.get()
        public = not (ctx and ctx.private) and not re.search(
            r"ORD[-_]?\d|act_|手机号|我的|身份证|@|\d{7,}", query, re.I
        )
        key = (
            "rag:rrf:"
            + sha256(
                json.dumps([self.version, top_k, query], ensure_ascii=False).encode()
            ).hexdigest()
        )
        state = "bypass"
        available = self.complete and public and not isinstance(self.cache, NoOpCache)
        if available:
            state = "miss"
            try:
                data = self.cache.get(key)

                if data:
                    record = self._restore(query, data, top_k)
                    record.cache_status = "hit"
                    record.backend = "cache"
                    return record
            except Exception:
                state = "error"
                log.warning('{"event":"cache_read_unavailable"}')
        try:
            result = super().recall(query, top_k)
        except RuntimeError:
            if self.fallback is None:
                raise
            result = HybridRetriever(self.fallback, self.bm25, self.rrf_k).recall(
                query, top_k
            )
            result.failures.append("dense: primary_unavailable")
            result.backend = "numpy"
            result.cache_status = state
            return result
        active = getattr(self.dense, "backend", "unavailable")
        if "dense" not in result.stages:
            active = "bm25"
            if self.fallback is not None:
                prior = result.failures
                result = HybridRetriever(self.fallback, self.bm25, self.rrf_k).recall(
                    query, top_k
                )
                result.failures = prior + result.failures
                if "dense" in result.stages:
                    active = "numpy"
        if (
            available
            and result.hits
            and not result.failures
            and len(result.stages) == 3
        ):
            try:
                self.cache.put(
                    key,
                    json.dumps(
                        [[h.chunk.chunk_id, h.score] for h in result.hits],
                        allow_nan=False,
                    ),
                )
            except Exception:
                state = "error"
                log.warning('{"event":"cache_write_unavailable"}')
        result.cache_status = state
        result.backend = active
        return result


class InMemoryRateLimiter:
    backend = "memory"

    def __init__(self, limit=60, window=60):
        self.limit = limit
        self.window = window
        self.records = {}
        self.lock = Lock()

    def allow(self, user):
        with self.lock:
            now = time.monotonic()
            times = self.records.setdefault(user, deque())
            while times and times[0] <= now - self.window:
                times.popleft()
            if len(times) >= self.limit:
                return False
            times.append(now)
            return True


SLIDE = """
local t = redis.call('TIME')
local now = tonumber(t[1])*1000 + math.floor(tonumber(t[2])/1000)
redis.call('ZREMRANGEBYSCORE',KEYS[1],'-inf',now-tonumber(ARGV[1]))
if redis.call('ZCARD',KEYS[1]) >= tonumber(ARGV[2]) then return 0 end
redis.call('ZADD',KEYS[1],now,ARGV[3])
redis.call('PEXPIRE',KEYS[1],ARGV[1])
return 1
"""


class RedisRateLimiter(InMemoryRateLimiter):
    backend = "redis"

    def __init__(self, client, limit=60, window=60):
        super().__init__(limit, window)
        self.client = client

    def allow(self, user):
        try:
            ok = bool(
                self.client.eval(
                    SLIDE,
                    1,
                    "rag:rate:" + sha256(user.encode()).hexdigest(),
                    int(self.window * 1000),
                    self.limit,
                    uuid4().hex,
                )
            )
            self.backend = "redis"
            if ok:
                super().allow(user)
            return ok
        except Exception:
            self.backend = "memory"
            log.warning('{"event":"rate_limit_fallback"}')
            return super().allow(user)
