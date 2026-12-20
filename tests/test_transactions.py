import asyncio
import os
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

from adaptive_rag.repositories.db import Database
from adaptive_rag.repositories.models import (
    AuditLog,
    IdempotencyKey,
    Order,
    PendingAction,
    Refund,
    Return,
)
from adaptive_rag.repositories.store import (
    Conflict,
    IdempotencyRepository,
    Repository,
    now,
)
from adaptive_rag.services.actions import ActionService
from adaptive_rag.tools.base import ToolContext

pytestmark = pytest.mark.asyncio
CTX = ToolContext("u_demo", "s1", "t1")
OTHER = ToolContext("u_other", "s1", "t2")
SESSION = ToolContext("u_demo", "s2", "t3")
REFUND = "create_refund_request"
ARGS = dict(order_id="ORD10003", reason="重复下单")


@pytest_asyncio.fixture
async def db(tmp_path):
    url = os.getenv("P5_TEST_POSTGRES")
    if not url:
        async with Database(tmp_path / "test.sqlite") as db:
            yield db
        return
    # Explicit opt-in. Never run a business test on the supplied maintenance DB.
    admin = make_url(url)
    if admin.host not in {"127.0.0.1", "localhost"} or admin.database != "postgres":
        raise ValueError("需要独立的本地 PostgreSQL 验收实例")
    name = "test_" + uuid4().hex
    conn = await asyncpg.connect(
        admin.set(drivername="postgresql").render_as_string(hide_password=False)
    )
    try:
        await conn.execute("CREATE DATABASE " + name)
        try:
            address = admin.set(database=name).render_as_string(hide_password=False)
            async with Database(address) as db:
                db.path = address
                yield db
        finally:
            await conn.execute("DROP DATABASE " + name)
    finally:
        await conn.close()


async def pending(db):
    result = await ActionService(db).propose(CTX, REFUND, ARGS)
    assert result.status == "pending" and not result.written
    return result.output["action_id"]


async def snapshot(db, aid):
    async with db.sessions() as s:
        return (
            (await s.get(Order, "ORD10003")).status,
            (await s.get(PendingAction, aid)).status,
            await s.scalar(
                select(func.count())
                .select_from(Refund)
                .where(Refund.order_id == "ORD10003")
            ),
            await s.scalar(
                select(func.count())
                .select_from(IdempotencyKey)
                .where(IdempotencyKey.action_id == aid)
            ),
            await s.scalar(
                select(func.count())
                .select_from(AuditLog)
                .where(AuditLog.action_id == aid, AuditLog.status == "executed")
            ),
        )


async def test_seed_and_access(db):
    async with db.sessions() as s:
        repo = Repository(s)
        assert len(await repo.list_orders("u_demo")) == 6
        assert (await repo.items("u_demo", "ORD10002"))[0].customized
        assert (await repo.product("SKU-TEE")).inventory == 0
        assert not await repo.search("%")
        for oid, code in [("ORD10007", "forbidden"), ("ORD99999", "absent")]:
            with pytest.raises(Conflict, match=code):
                await repo.items("u_demo", oid)


async def test_restart_seed_and_replay(db):
    aid = await pending(db)
    assert await snapshot(db, aid) == ("paid", "pending", 0, 0, 0)
    async with Database(db.path) as other:
        r = await ActionService(other).resolve(CTX, aid, confirm=True)
        assert r.written and not r.replayed and r.output["status"] == "requested"
    async with Database(db.path) as again:
        replay = await ActionService(again).resolve(CTX, aid, confirm=True)
        assert replay.replayed and not replay.written and r.output == replay.output
        assert await snapshot(again, aid) == ("refunding", "executed", 1, 1, 1)
        assert not (await ActionService(again).propose(CTX, REFUND, ARGS)).success


@pytest.mark.parametrize("context", [OTHER, SESSION])
async def test_wrong_principal_cannot_act_or_replay(db, context):
    aid = await pending(db)
    service = ActionService(db)
    for key in [aid, "act_forged"]:
        for decision in [True, False]:
            result = await service.resolve(context, key, confirm=decision)
            assert not result.output and result.error_code == "action_unavailable"
    assert await snapshot(db, aid) == ("paid", "pending", 0, 0, 0)
    assert (await service.resolve(CTX, aid, confirm=True)).written
    assert not (await service.resolve(context, aid, confirm=True)).success


@pytest.mark.parametrize(
    "case", ["rejected", "expired", "invalidated", "args", "replay_change"]
)
async def test_closed_changed_or_expired(db, case):
    service = ActionService(db)
    aid = await pending(db)
    if case == "rejected":
        assert (await service.resolve(CTX, aid, confirm=False)).status == "rejected"
    if case == "replay_change":
        assert (await service.resolve(CTX, aid, confirm=True)).written
    async with db.transaction() as s:
        action = await s.get(PendingAction, aid)
        if case == "expired":
            action.expires_at = now() - 1
        if case == "invalidated":
            (await s.get(Order, "ORD10003")).status = "shipped"
        if case in ("args", "replay_change"):
            action.arguments = ARGS | {"order_id": "ORD10002"}
    result = await service.resolve(CTX, aid, confirm=True)
    assert not result.success and not result.output
    if case in ("args", "replay_change"):
        assert result.error_code == "idempotency_conflict"
    else:
        assert (await snapshot(db, aid))[1:] == (case, 0, 0, 0)


async def test_cancel_requires_fresh_business_state(db):
    service = ActionService(db)
    a = await service.propose(CTX, "cancel_order", {"order_id": "ORD10003"})
    async with db.transaction() as s:
        (await s.get(Order, "ORD10003")).status = "shipped"
    r = await service.resolve(CTX, a.output["action_id"], confirm=True)
    assert r.status == "invalidated"
    assert (await snapshot(db, a.output["action_id"]))[0] == "shipped"


@pytest.mark.parametrize("same", [True, False])
async def test_concurrent_separate_engines(db, same):
    aid = await pending(db)
    other_id = aid if same else await pending(db)
    async with Database(db.path) as other:
        r1, r2 = await asyncio.gather(
            ActionService(db).resolve(CTX, aid, confirm=True),
            ActionService(other).resolve(CTX, other_id, confirm=True),
        )
    assert r1.written + r2.written == 1
    assert (await snapshot(db, aid))[2] == 1
    if same:
        assert r1.output == r2.output and r1.replayed + r2.replayed == 1
    else:
        assert {r1.status, r2.status} == {"executed", "invalidated"}


@pytest.mark.parametrize("boundary", ["write", "idempotency", "audit"])
async def test_atomic_rollback(db, monkeypatch, boundary):
    aid = await pending(db)

    async def fail(*args):
        raise SQLAlchemyError("private")

    def audit_fail(*args, **kwargs):
        raise SQLAlchemyError("private")

    if boundary == "write":
        monkeypatch.setattr(Repository, "apply_confirmed", fail)
    elif boundary == "idempotency":
        monkeypatch.setattr(IdempotencyRepository, "put", fail)
    else:
        monkeypatch.setattr(Repository, "audit", audit_fail)
    result = await ActionService(db).resolve(CTX, aid, confirm=True)
    assert not result.success and result.error_code == "database_error"
    async with db.sessions() as session:
        errors = list(
            await session.scalars(
                select(AuditLog).where(
                    AuditLog.action_id == aid, AuditLog.status == "error"
                )
            )
        )
        assert len(errors) == (0 if boundary == "audit" else 1)
        assert all(e.reason == "database_error" for e in errors)
    assert await snapshot(db, aid) == ("paid", "pending", 0, 0, 0)


async def test_return_and_business_uniqueness(db):
    svc = ActionService(db)
    args = ARGS | {"order_id": "ORD10002"}
    a = await svc.propose(CTX, "create_return_request", args)
    result = await svc.resolve(CTX, a.output["action_id"], confirm=True)
    assert result.written and result.output["status"] == "requested"
    async with db.sessions() as s:
        assert (await s.scalar(select(Return))).number == result.output["number"]
    assert not (await svc.propose(CTX, REFUND, args)).success
