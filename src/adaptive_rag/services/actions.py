"""A single trusted transition from a persisted proposal to a committed receipt."""

import hashlib
import json
from dataclasses import replace
from uuid import uuid4

from pydantic import BaseModel, ValidationError
from sqlalchemy.exc import SQLAlchemyError

from ..repositories.models import PendingAction
from ..repositories.store import Conflict, IdempotencyRepository, Repository, now
from ..tools.base import WRITES, ToolResult, ToolRisk


class ActionProposal(BaseModel):
    action_id: str
    tool_name: str
    arguments: dict
    risk: ToolRisk
    summary: str
    created_at: int
    expires_at: int
    status: str


def fingerprint(ctx, tool, args):
    data = json.dumps(
        [ctx.user_id, ctx.session_id, tool, args],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(data.encode()).hexdigest()


class ActionService:
    def __init__(self, db, ttl=900):
        self.db = db
        self.ttl = ttl

    async def propose(self, ctx, tool, arguments):
        label, risk, schema = WRITES[tool]
        args = schema.model_validate(arguments).model_dump()
        oid = args["order_id"]
        aid = "act_" + uuid4().hex
        async with self.db.transaction() as s:
            repo = Repository(s)
            try:
                await repo.eligible(ctx.user_id, oid, tool)
            except Conflict as exc:
                repo.audit(ctx, tool, "denied", oid, reason=str(exc))
                code = (
                    "order_unavailable"
                    if str(exc) in {"absent", "forbidden"}
                    else str(exc)
                )
                return ToolResult(
                    tool_name=tool,
                    risk=risk,
                    success=False,
                    status="denied",
                    permission="denied",
                    error_code=code,
                )
            t = now()
            p = ActionProposal(
                action_id=aid,
                tool_name=tool,
                arguments=args,
                created_at=t,
                expires_at=t + self.ttl,
                status="pending",
                risk=risk,
                summary=f"模拟{label} {oid}，等待确认，尚未执行。",
            )
            s.add(
                PendingAction(
                    **p.model_dump(mode="json"),
                    user_id=ctx.user_id,
                    session_id=ctx.session_id,
                    fingerprint=fingerprint(ctx, tool, args),
                )
            )
            repo.audit(ctx, tool, "pending", oid, aid)
        return ToolResult(
            tool_name=tool,
            success=True,
            status="pending",
            risk=risk,
            output=p.model_dump(mode="json"),
            permission="confirmation_required",
        )

    async def resolve(self, ctx, action_id, *, confirm: bool, persist=None):
        # The caller supplies a decision and an opaque ID only. No plan or tool arguments.
        if type(confirm) is not bool:
            raise ValueError("需要明确确认或拒绝")
        try:
            async with self.db.transaction() as s:
                result = await self._resolve(s, ctx, action_id, confirm)
                if persist and result.status in {"executed", "rejected"}:
                    await persist(s, result)
            return result
        except (SQLAlchemyError, OSError):
            # Best effort only, after the business transaction has rolled back.
            try:
                async with self.db.transaction() as audit:
                    Repository(audit).audit(
                        ctx,
                        "resolve",
                        "error",
                        action_id=action_id,
                        reason="database_error",
                    )
            except (SQLAlchemyError, OSError):
                pass
            return ToolResult(
                tool_name="resolve",
                risk=ToolRisk.DESTRUCTIVE,
                status="error",
                success=False,
                error_code="database_error",
                permission="unknown",
            )

    async def _resolve(self, s, ctx, aid, confirm):
        repo = Repository(s)
        keys = IdempotencyRepository(s)
        a = await s.get(PendingAction, aid, with_for_update=True)
        if not a or (a.user_id, a.session_id) != (ctx.user_id, ctx.session_id):
            repo.audit(ctx, "resolve", "denied", reason="action_unavailable")
            return ToolResult(
                tool_name="resolve",
                risk=ToolRisk.DESTRUCTIVE,
                success=False,
                status="denied",
                permission="denied",
                error_code="action_unavailable",
            )
        oid = a.arguments.get("order_id")

        def finish(status, *, error=None, output=None):
            repo.audit(ctx, a.tool_name, status, oid, aid, error)
            return ToolResult(
                tool_name=a.tool_name,
                risk=a.risk,
                status=status,
                success=not error,
                error_code=error,
                written=status == "executed",
                replayed=status == "replayed",
                permission="denied" if error else "allowed",
                output=output or {},
            )

        if (
            a.tool_name not in WRITES
            or fingerprint(ctx, a.tool_name, a.arguments) != a.fingerprint
        ):
            return finish("denied", error="idempotency_conflict")
        try:
            _, risk, schema = WRITES[a.tool_name]
            if (
                schema.model_validate(a.arguments).model_dump() != a.arguments
                or risk != a.risk
            ):
                raise Conflict("idempotency_conflict")
            previous = await keys.lookup(ctx, a)
        except (Conflict, ValidationError):
            return finish("denied", error="idempotency_conflict")
        if confirm:
            ctx = replace(ctx, confirmed_action_id=aid, idempotency_key=aid)
        if previous is not None and a.status == "executed" and confirm:
            return finish("replayed", output=previous)
        if previous is not None or a.status != "pending":
            return finish("denied", error="action_closed")
        if now() >= a.expires_at:
            a.status = "expired"
            return finish("expired", error="expired")
        if not confirm:
            a.status = "rejected"
            return finish(
                "rejected", output={"message": "已拒绝该操作，未执行业务写入。"}
            )
        try:
            receipt = await repo.apply_confirmed(ctx, a)
        except Conflict as exc:
            a.status = "invalidated"
            return finish("invalidated", error=str(exc))
        await keys.put(ctx, a, receipt)
        a.status = "executed"
        return finish("executed", output=receipt)
