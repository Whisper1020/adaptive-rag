from time import perf_counter

from ..providers.metrics import usage
from ..schemas.chat import ChatResponse
from ..tools.base import ToolContext
from .runtime import Binding, binding
from .sessions import Problem


def citation(c):
    return dict(
        chunk_id=c.chunk_id,
        source=c.source,
        title=c.title,
        section=c.section,
        content=c.content,
    )


class ChatService:
    """One graph invocation, one stored answer, two transports."""

    def __init__(self, graph, sessions, metrics):
        self.graph = graph
        self.sessions = sessions
        self.metrics = metrics
        self.busy = set()

    async def prepare(self, user, sid, trace):
        if sid is None:
            sid = (await self.sessions.create(user))["session_id"]
        else:
            await self.sessions.require(user, sid)
        if sid in self.busy:
            raise Problem(409, "session_busy", "会话正在处理上一条消息")
        self.busy.add(sid)
        return ToolContext(user, sid, trace)

    def release(self, ctx):
        self.busy.discard(ctx.session_id)

    async def ask(self, ctx, q, progress=lambda name: None):
        start = perf_counter()
        resolved, clarify = await self.sessions.begin(ctx, q)
        scope = binding.set(
            Binding(ctx, progress, read_only=q != resolved, private=q != resolved)
        )
        try:
            if clarify:
                response = ChatResponse(
                    answer=clarify,
                    session_id=ctx.session_id,
                    trace_id=ctx.trace_id,
                    strategy="clarify",
                    source="rule",
                    token_usage=usage([]),
                )
                self.metrics.routes.labels("clarify").inc()
            else:
                result = await self.graph.ask(resolved)
                self.metrics.graph(result.trace)
                response = self.response(ctx, result)
            if response.refused:
                self.metrics.refused.inc()
            response.latency["service_ms"] = (perf_counter() - start) * 1000
            info = response.model_dump(
                exclude={"answer", "session_id", "trace_id", "pending_action"}
            )
            if response.pending_action:
                info["pending_action_id"] = response.pending_action["action_id"]
            async with self.sessions.db.transaction() as s:
                await self.sessions.append(s, ctx, "assistant", response.answer, info)
            return response
        finally:
            binding.reset(scope)

    def response(self, ctx, result):
        trace = result.trace
        business = trace.get("business", {})
        if trace["trace_id"] != ctx.trace_id:
            raise RuntimeError("请求上下文不匹配")
        reason = trace["refusal_reason"]
        if any(call.get("error") == "OverflowError" for call in trace["calls"]):
            raise Problem(422, "context_budget", "上下文过长，请缩短问题或拆分任务")
        if reason in {
            "retrieval_error",
            "business_error",
            "database_error",
            "tool_error",
            "timeout",
        }:
            raise Problem(503, reason, "检索或业务依赖暂时不可用")
        if (
            reason in {"generation_error", "checker_unavailable", "grader_unavailable"}
            and not self.graph.settings.offline
        ):
            raise Problem(502, reason, "上游生成或核验服务暂时不可用")
        citations = result.citations
        source = (
            "refusal"
            if reason
            else business.get(
                "answer_source", "verified" if trace["checks"] else "rule"
            )
        )
        if (
            self.graph.settings.offline
            and (result.answer is None or reason == "grader_unavailable")
            and result.context.evidence
        ):
            # Other retrieved documents may cover an unrelated product category.
            lead = result.context.evidence[0]
            citations = [lead]
            source = "extract"
            answer = (
                "**政策原文摘录**（离线首条结果，未进行模型核验）\n\n"
                f"**{lead.title} · {lead.section}**\n\n{lead.content}"
            )
            reason = None
        elif result.answer:
            answer = result.answer.answer
        else:
            raise Problem(503, "no_answer", "无法获得政策证据")
        tools = [
            dict(name=r["tool_name"], status=r["status"])
            for r in business.get("tool_results", [])
        ]
        return ChatResponse(
            answer=answer,
            session_id=ctx.session_id,
            trace_id=ctx.trace_id,
            strategy=trace["strategy"],
            intent=(trace["intent"] or {}).get("final", {}).get("label"),
            complexity={
                k: v
                for k, v in (trace["complexity"] or {}).items()
                if k in {"complexity", "confidence", "strategy"}
            }
            or None,
            citations=[citation(c) for c in citations],
            pending_action=business.get("pending_action"),
            refused=bool(reason),
            error_code=reason,
            token_usage=trace["usage"],
            latency=trace["ms"],
            tools=tools,
            source=source,
        )
