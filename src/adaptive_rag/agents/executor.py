from time import perf_counter

from ..tools.base import ToolResult
from ..tools.permissions import permitted
from .planner import validate_plan

READ_FALLBACKS = {
    "track_shipment": "get_order",
    "get_order_items": "get_order",
    "recommend_products": "search_products",
}


class Executor:
    def __init__(self, registry, actions, settings):
        self.registry = registry
        self.actions = actions
        self.settings = settings

    async def run(self, ctx, plan, q, allowed):
        validate_plan(plan, q, allowed, self.registry, self.settings.max_plan_steps)
        results = []
        limit = self.settings.max_tool_calls

        async def attempt(name, step, origin=None):
            tool = self.registry.get(name)
            start = perf_counter()
            try:
                if not permitted(tool, allowed):
                    result = ToolResult(
                        tool_name=name,
                        risk=tool.risk,
                        success=False,
                        status="denied",
                        permission="denied",
                        error_code="not_allowed",
                    )
                elif tool.write:
                    result = await self.actions.propose(ctx, name, step.arguments)
                else:
                    args = step.arguments
                    if name == "search_knowledge":
                        # Enrich the approved query only with facts returned by an owned order.
                        if any(
                            item["customized"]
                            for r in results
                            if r.success and r.tool_name == "get_order_items"
                            for item in r.output["items"]
                        ):
                            args = {"query": "定制商品 " + q}
                    result = await tool.run(ctx, args)
            except Exception:
                result = ToolResult(
                    tool_name=name,
                    risk=tool.risk,
                    success=False,
                    status="failed",
                    error_code="execution_error",
                )
            result.step_id = step.step_id
            result.fallback_from = origin
            result.ms = (perf_counter() - start) * 1000
            results.append(result)
            return result

        for step in plan.steps:
            if len(results) >= limit:
                return results, "budget_exhausted"
            name = step.tool_name
            result = await attempt(name, step)
            if not result.success:
                alternate = READ_FALLBACKS.get(name)
                if (
                    alternate in allowed
                    and alternate in self.registry.names()
                    and self.registry.get(alternate).risk == "read"
                    and result.error_code
                    in {"not_shipped", "tool_error", "timeout", "execution_error"}
                ):
                    if len(results) >= limit:
                        return results, "budget_exhausted"
                    if not any(r.success and r.tool_name == alternate for r in results):
                        await attempt(alternate, step, name)
                    return results, "degraded"
                return results, "denied" if result.permission == "denied" else "failed"
        return results, "pending" if results[-1].status == "pending" else "read"
