from time import time
from uuid import uuid4

from sqlalchemy import or_, select

from .models import AuditLog, IdempotencyKey, Order, OrderItem, Product, Refund, Return


class Conflict(Exception):
    """Internal codes only. Never expose the distinction between absent and forbidden."""


def now():
    return int(time())


class Repository:
    def __init__(self, s):
        self.s = s

    async def order(self, user, oid, *, lock=False):
        row = await self.s.get(Order, oid, with_for_update=lock, populate_existing=lock)
        if not row:
            raise Conflict("absent")
        if row.user_id != user:
            raise Conflict("forbidden")
        return row

    async def list_orders(self, user):
        return list(
            await self.s.scalars(
                select(Order).where(Order.user_id == user).order_by(Order.order_id)
            )
        )

    async def items(self, user, oid):
        await self.order(user, oid)
        return list(
            await self.s.scalars(select(OrderItem).where(OrderItem.order_id == oid))
        )

    async def refund(self, user, oid):
        await self.order(user, oid)
        return await self.s.scalar(select(Refund).where(Refund.order_id == oid))

    async def product(self, sku):
        p = await self.s.get(Product, sku)
        if not p:
            raise Conflict("unknown_sku")
        return p

    async def search(self, keyword, available=False):
        q = select(Product).where(
            or_(
                *(
                    c.contains(keyword, autoescape=True)
                    for c in [
                        Product.name,
                        Product.tags,
                        Product.category,
                        Product.sku,
                        Product.description,
                    ]
                )
            )
        )
        if available:
            q = q.where(Product.inventory > 0)
        return list(await self.s.scalars(q.order_by(Product.sku).limit(5)))

    async def eligible(self, user, oid, tool):
        o = await self.order(user, oid, lock=True)
        valid = {
            "cancel_order": {"created", "paid"},
            "create_refund_request": {"paid", "delivered"},
            "create_return_request": {"delivered"},
        }
        if o.status not in valid[tool] or (
            tool == "cancel_order" and o.shipped_at is not None
        ):
            raise Conflict("state_conflict")
        for model in [Refund, Return]:
            if await self.s.scalar(select(model.number).where(model.order_id == oid)):
                raise Conflict("existing_application")
        return o

    async def apply_confirmed(self, ctx, action):
        # Only called inside the confirmation transaction, with the persisted action.
        if not (
            ctx.confirmed_action_id == ctx.idempotency_key == action.action_id
            and action.status == "pending"
            and action.user_id == ctx.user_id
            and action.session_id == ctx.session_id
        ):
            raise Conflict("confirmation_required")
        oid = action.arguments["order_id"]
        tool = action.tool_name
        order = await self.eligible(ctx.user_id, oid, tool)
        if tool == "cancel_order":
            order.status = "cancelled"
            return dict(
                order_id=oid,
                status=order.status,
                message=f"订单 {oid} 已在模拟系统中取消，未执行资金操作。",
            )
        refund = tool == "create_refund_request"
        if refund:
            order.status = "refunding"
        number = ("RF" if refund else "RT") + uuid4().hex[:16]
        model = Refund if refund else Return
        self.s.add(
            model(
                number=number,
                order_id=oid,
                reason=action.arguments["reason"],
                created_at=now(),
            )
        )
        kind = "退款" if refund else "退货"
        return dict(
            order_id=oid,
            number=number,
            status="requested",
            message=f"订单 {oid} 的模拟{kind}申请 {number} 已提交，状态 requested，尚未审核通过，未发生退款到账。",
        )

    def audit(self, ctx, tool, status, oid=None, action_id=None, reason=None):
        self.s.add(
            AuditLog(
                trace_id=ctx.trace_id,
                user_id=ctx.user_id,
                session_id=ctx.session_id,
                action_id=action_id,
                tool_name=tool,
                object_id=oid,
                status=status,
                confirmed=bool(ctx.confirmed_action_id),
                replayed=status == "replayed",
                reason=reason,
                created_at=now(),
            )
        )


class IdempotencyRepository:
    def __init__(self, s):
        self.s = s

    async def lookup(self, ctx, action):
        record = await self.s.get(IdempotencyKey, action.action_id)
        if record is None:
            return None
        if (record.user_id, record.session_id, record.fingerprint) != (
            ctx.user_id,
            ctx.session_id,
            action.fingerprint,
        ):
            raise Conflict("idempotency_conflict")
        return record.result

    async def put(self, ctx, action, result):
        self.s.add(
            IdempotencyKey(
                action_id=action.action_id,
                user_id=ctx.user_id,
                session_id=ctx.session_id,
                fingerprint=action.fingerprint,
                result=result,
            )
        )
        await self.s.flush()
