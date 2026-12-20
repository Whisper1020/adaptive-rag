"""ASGI entry point. Run one worker per instance."""

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import anyio
from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPBearer
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy.exc import SQLAlchemyError
from sse_starlette import EventSourceResponse
from starlette.exceptions import HTTPException

from ..schemas.chat import ChatRequest, ChatResponse, Confirmation, SessionId
from ..services.container import AppContainer, ServiceConfig
from ..services.sessions import Problem
from ..tools.base import ToolContext
from .metrics import Metrics, ids, log

API = "/api/v1"
bearer = HTTPBearer(auto_error=False)


def problem(exc):
    if isinstance(exc, Problem):
        return exc
    if isinstance(exc, RequestValidationError):
        return Problem(422, "invalid_request", "请求参数不符合要求")
    if isinstance(exc, HTTPException):
        return Problem(exc.status_code, "http_error", "资源或请求方式不可用")
    if isinstance(exc, (SQLAlchemyError, OSError, TimeoutError)):
        return Problem(503, "dependency_unavailable", "依赖服务暂时不可用")
    return Problem(500, "internal_error", "服务内部错误")


def detail(error):
    return dict(
        error_code=error.code, message=error.message, trace_id=ids.get()["trace_id"]
    )


def failure(exc):
    error = problem(exc)
    log("request_error", type=type(exc).__name__, code=error.code)
    return JSONResponse(detail(error), status_code=error.status)


class Trace:
    def __init__(self, app, metrics):
        self.app = app
        self.m = metrics

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        trace, request = uuid4().hex, uuid4().hex
        marker = ids.set(dict(trace_id=trace, request_id=request))
        start = perf_counter()
        scope.setdefault("state", {})["http_started"] = start
        self.m.active.inc()
        log("start", method=scope["method"])
        status = None

        async def traced(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message["headers"] = list(message.get("headers", []))
                message["headers"].extend(
                    [
                        (b"x-trace-id", trace.encode()),
                        (b"x-request-id", request.encode()),
                        (b"cache-control", b"no-store"),
                    ]
                )
            await send(message)

        try:
            await self.app(scope, receive, traced)
        except Exception as exc:
            if status is None:
                await failure(exc)(scope, receive, traced)
            else:
                log("transport_error", type=type(exc).__name__)
        finally:
            route = getattr(scope.get("route"), "path", "other")
            elapsed = perf_counter() - start
            self.m.active.dec()
            self.m.requests.labels(route, str(status or 499)).inc()
            self.m.timing("http", elapsed)
            log("end", route=route, status=status or 499, ms=elapsed * 1000)
            ids.reset(marker)


class ChatStream(EventSourceResponse):
    def __init__(self, service, ctx, message, start):
        self.service = service
        self.ctx = ctx
        self.message = message
        self.start = start
        self.worker = None
        super().__init__(self.events(), ping=15, send_timeout=30)

    async def __call__(self, *args, **kwargs):
        try:
            await super().__call__(*args, **kwargs)
        finally:
            with anyio.CancelScope(shield=True):
                if self.worker:
                    self.worker.cancel()
                    await asyncio.gather(self.worker, return_exceptions=True)
                self.service.release(self.ctx)

    async def events(self):
        index = 0

        def event(name, data):
            nonlocal index
            index += 1
            return dict(
                event=name, id=str(index), data=json.dumps(data, ensure_ascii=False)
            )

        def tick(name):
            seconds = perf_counter() - self.start
            self.service.metrics.timing(name, seconds)
            log(name, ms=seconds * 1000)

        q = asyncio.Queue()

        async def run():
            try:
                return await self.service.ask(self.ctx, self.message, q.put_nowait)
            finally:
                q.put_nowait(None)

        tick("sse_first_event")
        yield event(
            "started", dict(trace_id=self.ctx.trace_id, session_id=self.ctx.session_id)
        )
        self.worker = asyncio.create_task(run(), name="chat-" + self.ctx.trace_id)
        while (node := await q.get()) is not None:
            yield event("node", dict(name=node))
        try:
            result = await self.worker
        except Exception as exc:
            error = problem(exc)
            log("stream_error", code=error.code, type=type(exc).__name__)
            yield event("error", detail(error))
            return
        tick("sse_first_answer_chunk")
        for i in range(0, len(result.answer), 24):
            yield event("token", dict(text=result.answer[i : i + 24]))
        yield event("answer", result.model_dump())
        tick("sse_complete")
        yield event("done", dict(trace_id=self.ctx.trace_id))


def create_app(cfg=None, *, static_dir=Path("frontend/dist"), **providers):
    container = AppContainer(cfg or ServiceConfig.env(), Metrics(), **providers)

    @asynccontextmanager
    async def lifespan(app):
        try:
            await container.start()
            info = await container.capabilities()
            log("indexes", **info)
            yield
        finally:
            await container.close()

    app = FastAPI(lifespan=lifespan, title="商城客服", version="0.5")
    app.state.container = container
    app.add_middleware(Trace, metrics=container.metrics)

    async def handle(request: Request, exc):
        return failure(exc)

    for cls in (Problem, RequestValidationError, HTTPException):
        app.add_exception_handler(cls, handle)

    async def auth(credentials=Depends(bearer)):
        user = (
            container.cfg.tokens.get(credentials.credentials) if credentials else None
        )
        if not user:
            raise Problem(401, "unauthorized", "请提供有效的演示凭证")
        if not container.db.ready or not container.graph:
            raise Problem(503, "not_ready", "服务尚未就绪")
        ok = await asyncio.to_thread(container.limiter.allow, user)
        if container.redis and container.limiter.backend == "memory":
            container.metrics.degrade("rate_limiter")
        if not ok:
            raise Problem(429, "rate_limited", "操作频繁，请稍后再试")
        return user

    @app.get(API + "/health")
    async def health():
        return {"alive": True}

    @app.get(API + "/ready")
    async def ready():
        info = await container.capabilities()
        if not info["ready"]:
            return JSONResponse(
                info | detail(Problem(503, "not_ready", "服务尚未就绪")),
                status_code=503,
            )
        return info

    @app.get(API + "/capabilities")
    async def capabilities():
        return await container.capabilities()

    @app.get("/metrics")
    async def metrics():
        return Response(
            generate_latest(container.metrics.registry), media_type=CONTENT_TYPE_LATEST
        )

    @app.post(API + "/sessions", status_code=201)
    async def create_session(user=Depends(auth)):
        return await container.sessions.create(user)

    @app.get(API + "/sessions")
    async def sessions(
        user=Depends(auth),
        limit: int = Query(20, ge=1, le=100),
        offset: int = Query(0, ge=0),
    ):
        return await container.sessions.list(user, limit, offset)

    @app.get(API + "/sessions/{session_id}")
    async def history(
        session_id: SessionId,
        user=Depends(auth),
        limit: int = Query(30, ge=1, le=100),
        before: int | None = Query(None, ge=1, le=2147483647),
    ):
        return await container.sessions.history(user, session_id, limit, before)

    @app.post(API + "/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest, user=Depends(auth)):
        service = container.chat
        ctx = await service.prepare(user, body.session_id, ids.get()["trace_id"])
        try:
            return await service.ask(ctx, body.message)
        finally:
            service.release(ctx)

    @app.post(API + "/chat/stream")
    async def stream(request: Request, body: ChatRequest, user=Depends(auth)):
        start = request.state.http_started
        service = container.chat
        ctx = await service.prepare(user, body.session_id, ids.get()["trace_id"])
        return ChatStream(service, ctx, body.message, start)

    @app.post(API + "/actions/{action_id}/confirm")
    async def confirm(action_id: str, body: Confirmation, user=Depends(auth)):
        ctx = ToolContext(user, body.session_id, ids.get()["trace_id"])
        status = "failed"
        try:
            result = await container.sessions.confirm(
                container.graph.business.actions, ctx, action_id, body.confirm
            )
            status = result["status"]
            return result
        finally:
            container.metrics.transactions.labels(status).inc()
            log("transaction", status=status)

    if static_dir and static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="desk")
    return app
