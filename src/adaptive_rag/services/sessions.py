from time import time_ns
from uuid import uuid4

from sqlalchemy import select

from ..repositories.history import Conversation, Message
from ..repositories.models import PendingAction
from ..repositories.store import now
from .context import build_context


class Problem(Exception):
    def __init__(self, status, code, message):
        self.status = status
        self.code = code
        self.message = message


def stamp():
    return time_ns() // 1_000_000


def header(row):
    return dict(
        session_id=row.session_id,
        title=row.title,
        updated_at=row.updated_at,
        created_at=row.created_at,
    )


def card(row):
    status = (
        "expired" if row.status == "pending" and now() >= row.expires_at else row.status
    )
    return dict(
        action_id=row.action_id,
        summary=row.summary,
        status=status,
        expires_at=row.expires_at,
        tool_name=row.tool_name,
        arguments=row.arguments,
    )


class Sessions:
    def __init__(self, db, budget):
        self.db = db
        self.budget = budget

    async def create(self, user):
        async with self.db.transaction() as s:
            row = Conversation(
                session_id=uuid4().hex,
                user_id=user,
                title="新会话",
                created_at=stamp(),
                updated_at=stamp(),
            )
            s.add(row)
        return header(row)

    async def owned(self, s, user, sid):
        row = await s.scalar(
            select(Conversation).filter_by(session_id=sid, user_id=user)
        )
        if row is None:
            raise Problem(404, "session_unavailable", "会话不存在或不可访问")
        return row

    async def require(self, user, sid):
        async with self.db.sessions() as s:
            return await self.owned(s, user, sid)

    async def list(self, user, limit, offset):
        async with self.db.sessions() as s:
            rows = await s.scalars(
                select(Conversation)
                .filter_by(user_id=user)
                .order_by(
                    Conversation.updated_at.desc(), Conversation.session_id.desc()
                )
                .limit(limit + 1)
                .offset(offset)
            )
            values = [header(r) for r in rows]
            return dict(items=values[:limit], more=len(values) > limit)

    async def history(self, user, sid, limit, before):
        async with self.db.sessions() as s:
            session = await self.owned(s, user, sid)
            q = select(Message).filter_by(session_id=sid)
            if before is not None:
                q = q.where(Message.message_id < before)
            rows = list(
                await s.scalars(q.order_by(Message.message_id.desc()).limit(limit + 1))
            )
            actions = await s.scalars(
                select(PendingAction)
                .filter_by(session_id=sid, user_id=user)
                .order_by(PendingAction.created_at, PendingAction.action_id)
            )
            cards = {r.action_id: card(r) for r in actions}
            messages = []
            for r in reversed(rows[:limit]):
                info = dict(r.details)
                if aid := info.get("pending_action_id"):
                    info["pending_action"] = cards.get(aid)
                messages.append(
                    dict(
                        message_id=r.message_id,
                        role=r.role,
                        content=r.content,
                        trace_id=r.trace_id,
                        created_at=r.created_at,
                        **info,
                    )
                )
            return header(session) | dict(
                messages=messages,
                more=len(rows) > limit,
                pending_actions=[c for c in cards.values() if c["status"] == "pending"],
            )

    async def append(self, s, ctx, role, content, details, receipt=None):
        row = await self.owned(s, ctx.user_id, ctx.session_id)
        if role == "user" and row.title == "新会话":
            row.title = content[:36]
        row.updated_at = stamp()
        s.add(
            Message(
                session_id=ctx.session_id,
                trace_id=ctx.trace_id,
                created_at=row.updated_at,
                role=role,
                content=content,
                details=details,
                receipt_for=receipt,
            )
        )

    async def begin(self, ctx, q):
        async with self.db.sessions() as s:
            row = await self.owned(s, ctx.user_id, ctx.session_id)
            rows = list(
                await s.scalars(
                    select(Message)
                    .filter_by(session_id=ctx.session_id)
                    .where(Message.message_id > row.summary_through_message_id)
                    .order_by(Message.message_id)
                )
            )
        context = build_context(row, rows, q, self.budget)
        resolved, clarify = context.resolve(q)
        async with self.db.transaction() as s:
            await self.append(
                s,
                ctx,
                "user",
                q,
                dict(
                    original_query=q,
                    resolved_query=resolved,
                    compression=context.compression,
                ),
            )
            if context.through > row.summary_through_message_id:
                current = await s.get(Conversation, ctx.session_id)
                current.summary = context.summary
                current.summary_through_message_id = context.through
        return resolved, clarify

    async def confirm(self, actions, ctx, aid, confirm):
        await self.require(ctx.user_id, ctx.session_id)

        async def record(s, result):
            await self.append(
                s,
                ctx,
                "receipt",
                result.output["message"],
                dict(action_id=aid, status=result.status),
                aid,
            )

        result = await actions.resolve(ctx, aid, confirm=confirm, persist=record)
        if result.error_code == "database_error":
            raise Problem(503, "database_error", "事务未能完成，请刷新后核对状态")
        if result.error_code == "action_unavailable":
            raise Problem(404, "action_unavailable", "操作不存在或不可访问")
        if not result.success:
            raise Problem(
                409,
                result.error_code or result.status,
                "操作已过期"
                if result.status == "expired"
                else "操作不可执行，请重新核对订单状态",
            )
        return dict(
            action_id=aid,
            status=result.status,
            receipt=result.output,
            replayed=result.replayed,
            trace_id=ctx.trace_id,
        )
