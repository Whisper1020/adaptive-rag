"""Business tools return structured facts, not generated answers."""

import asyncio
import json
from dataclasses import replace

from ..repositories.store import Conflict, Repository
from ..retrieval.base import Hit
from ..retrieval.context import build_context
from .base import (
    WRITES,
    CouponInput,
    Input,
    OrderInput,
    QueryInput,
    SkuInput,
    Tool,
    ToolRegistry,
    ToolRisk,
)

LABELS = {
    "created": "未支付",
    "paid": "已支付未发货",
    "shipped": "已发货",
    "delivered": "已签收",
    "cancelled": "已取消",
    "refunding": "退款申请处理中",
    "refunded": "已退款",
}


def fields(row, keys):
    return {k: getattr(row, k) for k in keys.split()}


def build_registry(db, corpus, retrieval, settings):
    registry = ToolRegistry()

    def register(name, description, schema):
        def add(fn):
            async def read(ctx, args):
                async with db.sessions() as session:
                    try:
                        return await fn(Repository(session), ctx, args)
                    except Conflict as exc:
                        if str(exc) not in {"absent", "forbidden"}:
                            raise
                        await session.rollback()
                        async with db.transaction() as audit:
                            Repository(audit).audit(
                                ctx, name, "denied", args.order_id, reason=str(exc)
                            )
                        raise

            registry.register(Tool(name, description, schema, read))
            return fn

        return add

    @register("get_order", "查当前用户订单状态与取消条件", OrderInput)
    async def order(repo, ctx, a):
        o = await repo.order(ctx.user_id, a.order_id)
        out = fields(o, "order_id status total_cents created_at")
        out["status_text"] = LABELS[o.status]
        try:
            await repo.eligible(ctx.user_id, a.order_id, "cancel_order")
            out["can_cancel"] = True
        except Conflict:
            out["can_cancel"] = False
        return out

    @register("get_order_items", "查订单商品、数量及定制属性", OrderInput)
    async def items(repo, ctx, a):
        rows = await repo.items(ctx.user_id, a.order_id)
        return dict(
            order_id=a.order_id,
            items=[
                fields(i, "sku name quantity unit_price_cents customized") for i in rows
            ],
        )

    @register("track_shipment", "按订单时间查询模拟物流", OrderInput)
    async def track(repo, ctx, a):
        o = await repo.order(ctx.user_id, a.order_id)
        events = [
            dict(event=label, time_utc=t)
            for label, t in [("已发货", o.shipped_at), ("已签收", o.delivered_at)]
            if t is not None
        ]
        if not events:
            raise Conflict("not_shipped")
        return dict(order_id=a.order_id, tracking_no=o.tracking_no, events=events)

    @register("get_refund_status", "查询模拟退款申请进度", OrderInput)
    async def refund(repo, ctx, a):
        row = await repo.refund(ctx.user_id, a.order_id)
        return dict(
            order_id=a.order_id,
            refund=fields(row, "number status created_at") if row else None,
        )

    @register("get_product_detail", "查看商品详情和价格", SkuInput)
    async def detail(repo, ctx, a):
        return fields(
            await repo.product(a.sku),
            "sku name category price_cents inventory tags description",
        )

    @register("check_inventory", "查商品实际库存", SkuInput)
    async def stock(repo, ctx, a):
        return fields(await repo.product(a.sku), "sku name inventory")

    async def products(repo, keyword, available):
        rows = await repo.search(keyword, available)
        return dict(
            products=[fields(i, "sku name inventory price_cents") for i in rows]
        )

    @register("search_products", "按关键词搜索商品", QueryInput)
    async def search(repo, ctx, a):
        return await products(repo, a.query, False)

    @register("recommend_products", "按关键词推荐有库存的商品", QueryInput)
    async def recommend(repo, ctx, a):
        return await products(repo, a.query, True)

    def policy(hits):
        context = build_context(corpus, hits, replace(settings, context="chunk"))
        if not context.evidence:
            raise Conflict("no_evidence")
        return dict(
            evidence=[
                json.loads(line) | {"source": c.source}
                for line, c in zip(context.text.splitlines(), context.evidence)
            ]
        )

    @register("get_warranty", "按已知 SKU 和品类获取保修原文", SkuInput)
    async def warranty(repo, ctx, a):
        item = await repo.product(a.sku)
        chunks = [c for c in corpus.chunks.values() if c.source == "warranty.md"]
        if not any(item.category in c.content for c in chunks):
            raise Conflict("no_warranty_rule")
        return dict(
            sku=item.sku,
            category=item.category,
            **policy([Hit(c, 1.0, i + 1) for i, c in enumerate(chunks)]),
        )

    async def coupon(ctx, a):
        hits = [
            Hit(c, 1.0, 1)
            for c in corpus.chunks.values()
            if c.source == "coupons.md" and a.code in c.section
        ]
        return policy(hits)

    async def knowledge(ctx, a):
        loop = await asyncio.to_thread(retrieval)
        hits, trace = await loop.pipeline.retrieve(a.query, allow_rewrite=False)
        return dict(**policy(hits), retrieval=trace)

    async def human(ctx, a):
        return dict(message="模拟转人工提示，未接通真实客服，未提交工单。")

    registry.register(Tool("get_coupon", "查询券规则", CouponInput, coupon))
    registry.register(
        Tool(
            "search_knowledge",
            "只检索政策原文，query 使用用户原问题",
            QueryInput,
            knowledge,
        )
    )
    registry.register(
        Tool(
            "escalate_to_human",
            "仅模拟转人工，无外部写入",
            Input,
            human,
            ToolRisk.EXTERNAL,
            "simulation",
        )
    )
    for name, (label, risk, schema) in WRITES.items():
        registry.register(Tool(name, label + "，仅生成待确认提案", schema, risk=risk))
    return registry
