import asyncio
import json
import os
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path

from qdrant_client import QdrantClient
from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry
from sqlalchemy import text

from ..agents.graph import AdaptiveRAG
from ..config import Settings
from ..infra.cache import (
    CachedHybrid,
    InMemoryRateLimiter,
    MemoryRetrievalCache,
    NoOpCache,
    RedisRateLimiter,
    RedisRetrievalCache,
)
from ..infra.vector import NumpyVectorStore, QdrantVectorStore, corpus_info
from ..mcp.client import local_tools
from ..providers.embeddings import BGE, MODEL
from ..providers.openai import OpenAIResponses
from ..providers.reranker import CrossEncoderScorer
from ..repositories.db import Database
from ..retrieval.bm25 import BM25Index
from ..retrieval.ingest import load_corpus
from ..tools.factory import build_registry
from .chat import ChatService
from .context import Budget, Budgeted
from .sessions import Sessions


@dataclass(frozen=True)
class ServiceConfig:
    database_url: str = field(default="sqlite+aiosqlite:///./data/app.db", repr=False)
    tokens: dict = field(default_factory=dict, repr=False)
    redis_url: str = field(default="", repr=False)
    qdrant_url: str = field(default="", repr=False)
    knowledge: Path = Path("knowledge")
    embedding: str = MODEL
    reranker: str = "BAAI/bge-reranker-base"
    llm: bool = False
    mcp: bool = False
    numpy_fallback: bool = True
    ttl: int = 60
    limit: int = 60
    window: int = 60
    budget: Budget = Budget()

    def __post_init__(self):
        if not isinstance(self.tokens, dict) or any(
            not isinstance(k, str) or not k.strip() or v not in ("u_demo", "u_other")
            for k, v in self.tokens.items()
        ):
            raise ValueError("无效的 DEMO_TOKENS")
        if min(self.window, self.limit) < 1 or self.ttl < 0:
            raise ValueError("无效的限流或缓存配置")

    @classmethod
    def env(cls):
        e = os.getenv
        return cls(
            database_url=e("DATABASE_URL", cls().database_url),
            tokens=json.loads(e("DEMO_TOKENS", "{}")),
            redis_url=e("REDIS_URL", ""),
            qdrant_url=e("QDRANT_URL", ""),
            knowledge=Path(e("KNOWLEDGE_DIR", "knowledge")),
            embedding=e("EMBEDDING_MODEL", MODEL),
            reranker=e("RERANKER_MODEL", cls.reranker),
            llm=e("ENABLE_LLM") == "1",
            mcp=e("ENABLE_MCP") == "1",
            numpy_fallback=e("NUMPY_FALLBACK", "1") == "1",
            ttl=int(e("CACHE_TTL", "60")),
            limit=int(e("RATE_LIMIT", "60")),
            window=int(e("RATE_WINDOW", "60")),
            budget=Budget(
                int(e("CONTEXT_BUDGET", "16000")),
                tuple(map(float, e("CONTEXT_THRESHOLDS", "0.5,0.7,0.85").split(","))),
            ),
        )


class AppContainer:
    def __init__(self, cfg, metrics, *, embedder=None, scorer=None, model=None):
        self.knowledge = {}
        self.cfg, self.metrics = cfg, metrics
        self.encoder, self.scorer, self.provider = embedder, scorer, model
        self.db = Database(cfg.database_url)
        self.stack = AsyncExitStack()
        self.sessions = Sessions(self.db, cfg.budget)
        self.redis = self.qclient = self.index = self.dense = self.lexical = None
        self.graph = None
        self.faults = []
        self.llm = "disabled"
        self.mcp = "disabled"
        self.limiter = InMemoryRateLimiter(cfg.limit, cfg.window)
        self.cache = MemoryRetrievalCache(cfg.ttl) if cfg.ttl else NoOpCache()

    def indexes(self):
        c = self.cfg
        if c.redis_url:
            self.redis = Redis.from_url(
                c.redis_url,
                decode_responses=True,
                socket_timeout=0.6,
                socket_connect_timeout=0.6,
                retry=Retry(NoBackoff(), 0),
            )
            self.limiter = RedisRateLimiter(self.redis, c.limit, c.window)
            if c.ttl:
                self.cache = RedisRetrievalCache(self.redis, c.ttl)
        corpus = load_corpus(c.knowledge)
        self.knowledge = corpus_info(corpus)
        version = self.knowledge["fingerprint"] + ":" + c.embedding
        s = Settings.adaptive(
            offline=not c.llm,
            mcp_enabled=c.mcp,
            rerank=bool(c.reranker),
            reranker_model=c.reranker or "disabled",
        )
        try:
            self.lexical = BM25Index(corpus, s.text_mode, k1=s.bm25_k1, b=s.bm25_b)
        except Exception:
            self.faults.append("bm25")
        local = None
        try:
            self.encoder = self.encoder or BGE(offline=True, model_name=c.embedding)
            local = NumpyVectorStore(corpus, self.encoder, s.text_mode)
            version += ":" + sha256(local.matrix.tobytes()).hexdigest()
        except Exception:
            self.faults.append("embedding")
        fallback = None
        self.dense = local
        if c.qdrant_url and local:
            fallback = local if c.numpy_fallback else None
            try:
                self.qclient = QdrantClient(
                    url=c.qdrant_url, timeout=3, check_compatibility=False
                )
                self.dense = QdrantVectorStore(self.qclient, local, version)
            except Exception:
                self.dense = fallback
                fallback = None
                self.faults.append("qdrant_init")
        if s.rerank and self.scorer is None:
            try:
                scorer = CrossEncoderScorer(replace(s, offline=True))
                scorer.load()
                self.scorer = scorer
            except Exception:
                self.faults.append("reranker")
                s = replace(s, rerank=False)
        if c.llm:
            self.provider = Budgeted(
                self.provider or OpenAIResponses(os.getenv("OPENAI_API_KEY", "")),
                c.budget,
            )
            self.llm = "configured"
        self.index = CachedHybrid(
            self.dense, self.lexical, s, self.cache, corpus, version, fallback
        )
        self.graph = AdaptiveRAG(
            corpus,
            model=self.provider,
            settings=s,
            retriever=self.index,
            scorer=self.scorer,
            database=self.db,
        )
        self.graph.retrieval()
        self.graph.business.registry = build_registry(
            self.db, corpus, self.graph.retrieval, s
        )

    async def start(self):
        try:
            await self.db.initialize()
        except Exception:
            self.faults.append("database_init")
        try:
            await asyncio.to_thread(self.indexes)
        except Exception as exc:
            self.graph = None
            self.faults.append("resources_" + type(exc).__name__)
            self.metrics.degrade(self.faults[-1])
            return
        biz = self.graph.business
        self.mcp = biz.mcp_status = await self.stack.enter_async_context(
            local_tools(biz.registry, self.cfg.mcp)
        )
        self.chat = ChatService(self.graph, self.sessions, self.metrics)
        for reason in self.faults:
            self.metrics.degrade(reason)

    async def close(self):
        try:
            await self.stack.aclose()
        finally:
            await self.db.close()
            for client in [self.redis, self.qclient]:
                if client is not None:
                    await asyncio.to_thread(client.close)

    async def capabilities(self):
        faults = list(self.faults)
        db = False
        if self.db.ready:
            try:
                async with self.db.sessions() as session:
                    db = await session.scalar(text("select 1")) == 1
            except Exception:
                faults.append("database")

        def probe():
            dense = getattr(self.dense, "backend", "none")
            redis = False
            if self.dense:
                try:
                    if not self.dense.healthy():
                        raise RuntimeError()
                except Exception:
                    faults.append("vector_unavailable")
                    dense = "numpy" if self.index and self.index.fallback else "none"
            if self.redis:
                try:
                    redis = bool(self.redis.ping())
                except Exception:
                    faults.append("redis")
            return dense, redis

        dense, redis = await asyncio.to_thread(probe)
        mcp = self.mcp
        if mcp == "ready":
            try:
                async with asyncio.timeout(2):
                    await self.graph.business.registry.get(
                        "mcp_store_hours"
                    ).session.send_ping()
            except Exception:
                mcp = "unavailable"
        if mcp.startswith("unavailable"):
            faults.append("mcp")
        if not self.cfg.tokens:
            faults.append("auth_unconfigured")
        ready = bool(
            db and self.cfg.tokens and self.graph and (self.lexical or dense != "none")
        )
        return dict(
            ready=ready,
            knowledge=dict(
                **self.knowledge,
                collection=getattr(self.dense, "collection", None),
                bm25=self.lexical is not None,
                indexed=self.knowledge.get("chunks", 0) if dense != "none" else 0,
            ),
            degraded=faults,
            database=("sqlite" if self.db.sqlite else "postgresql")
            if db
            else "unavailable",
            vector=dense if dense != "none" else ("bm25" if self.lexical else "none"),
            redis=("ready" if redis else "unavailable") if self.redis else "disabled",
            cache=self.cache.backend if redis or not self.redis else "off",
            rate_limit=self.limiter.backend if redis or not self.redis else "memory",
            embedding=Path(self.cfg.embedding).name
            if self.dense or (self.encoder and "embedding" not in faults)
            else "unavailable",
            reranker=Path(self.cfg.reranker).name
            if self.scorer
            else "unavailable"
            if self.cfg.reranker
            else "disabled",
            llm=self.llm,
            llm_model=getattr(self.provider, "model_name", None),
            mcp=mcp,
        )
