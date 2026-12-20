from contextlib import nullcontext
from dataclasses import replace
from time import perf_counter

from ..generation.answer import abstain
from ..generation.business import answer_business
from ..mcp.client import local_tools
from ..retrieval.base import Hit
from ..retrieval.context import build_context
from ..services.actions import ActionService
from ..services.runtime import binding
from ..skills.loader import SkillMatcher
from ..tools.base import ToolContext
from ..tools.factory import build_registry
from ..tools.permissions import allowed_names, mcp_target
from .executor import Executor
from .planner import Planner


class BusinessAgent:
    def __init__(self, db, settings, corpus, retrieval, checker):
        self.db = db
        self.settings = settings
        self.corpus = corpus
        self.retrieval = retrieval
        self.checker = checker
        self.matcher = SkillMatcher()
        self.registry = None
        self.mcp_status = "disabled"
        self.actions = ActionService(db, settings.pending_action_ttl)

    async def run(self, q, intent, trace_id, calls, read_only=False):
        s = self.settings
        request = binding.get()
        if self.registry is not None and request is None:
            raise RuntimeError("缺少请求身份")
        ctx = (
            request.identity
            if request
            else ToolContext(s.demo_user, s.session_id, trace_id)
        )
        read_only = read_only or bool(request and request.read_only)
        trace = dict(
            tool_results=[],
            tool_call_count=0,
            pending_action=None,
            written=False,
            replayed=False,
            execution_status="failed",
            business_sources=[],
            ms={},
        )
        try:
            await self.db.initialize()
            registry = self.registry or build_registry(
                self.db, self.corpus, self.retrieval, s
            )
            skill = self.matcher.match(q, intent) if s.skills_enabled else None
            if mcp_target(q):
                skill = None
            enabled = bool(s.mcp_enabled and mcp_target(q))
            manager = (
                nullcontext(self.mcp_status if enabled else "disabled")
                if self.registry
                else local_tools(registry, enabled)
            )
            async with manager as mcp:
                allowed = allowed_names(q, skill, registry, read_only)
                trace.update(
                    skill=skill.name if skill else None,
                    allowed_tools=sorted(allowed),
                    mcp=mcp,
                )
                start = perf_counter()
                planning = await Planner().plan(
                    q,
                    intent,
                    skill,
                    allowed,
                    registry,
                    s.max_plan_steps,
                    calls.at("planner"),
                )
                plan = planning.plan
                trace["ms"]["planner"] = (perf_counter() - start) * 1000
                trace.update(
                    plan=plan.model_dump() if plan else None,
                    plan_source=planning.source,
                    plan_error=planning.error,
                    validated=plan is not None,
                )
                if not plan:
                    trace["execution_status"] = planning.source
                    msg = planning.clarification
                    if mcp_target(q) and mcp != "ready":
                        msg = (
                            "本地 MCP 未启用，请使用 --enable-mcp。"
                            if mcp == "disabled"
                            else "本地 MCP 服务暂时不可用。"
                        )
                    return dict(
                        business=trace,
                        answer=abstain(msg),
                        refusal_reason=planning.source,
                    )
                start = perf_counter()
                results, status = await Executor(registry, self.actions, s).run(
                    ctx, plan, q, allowed
                )
                trace["ms"]["executor"] = (perf_counter() - start) * 1000
                trace.update(
                    execution_status=status,
                    tool_call_count=len(results),
                    tool_results=[r.model_dump(mode="json") for r in results],
                    pending_action=results[-1].output if status == "pending" else None,
                    business_sources=[
                        r.result_id
                        for r in results
                        if r.success
                        and r.status != "pending"
                        and "evidence" not in r.output
                    ],
                )
            ids = dict.fromkeys(
                c["id"]
                for r in results
                if r.success
                for c in r.output.get("evidence", [])
            )
            hits = [
                Hit(self.corpus.chunks[k], 1.0, i + 1, "tool")
                for i, k in enumerate(ids)
            ]
            context = build_context(self.corpus, hits, replace(s, context="chunk"))
            start = perf_counter()
            reply = await answer_business(
                q, results, context, status, calls, self.checker
            )
            trace["answer_source"] = reply.pop("answer_source")
            trace["ms"]["answer"] = (perf_counter() - start) * 1000
            reason = None
            if reply["answer"].refused:
                reason = next(
                    (r.error_code for r in results if not r.success),
                    "insufficient" if status == "read" else status,
                )
            return dict(
                business=trace,
                hits=hits,
                context=context,
                refusal_reason=reason,
                **reply,
            )
        except Exception as exc:
            return dict(
                business=trace,
                answer=abstain("业务服务不可用，请核实状态后重试。"),
                refusal_reason="business_error",
                failures=["agent: " + type(exc).__name__],
            )
