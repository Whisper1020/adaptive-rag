"""Run on a disposable SQLite database. Live mode covers exactly three public demos."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from dotenv import dotenv_values
from sqlalchemy import func, select

from adaptive_rag.agents.graph import AdaptiveRAG
from adaptive_rag.config import Settings
from adaptive_rag.providers.metrics import usage
from adaptive_rag.providers.openai import MODEL, OpenAIResponses
from adaptive_rag.repositories.models import (
    AuditLog,
    Order,
    PendingAction,
    Refund,
    Return,
)
from adaptive_rag.retrieval import load_corpus
from adaptive_rag.tools.base import ToolContext

ROOT = Path(__file__).resolve().parents[1]
LIVE = [
    ("order", "查询 ORD10001 的状态", ["get_order"], "已发货"),
    (
        "mixed",
        "ORD10002 还能七天无理由退货吗",
        ["get_order", "get_order_items", "search_knowledge"],
        "无理由",
    ),
    ("cancel", "帮我取消 ORD10003", ["get_order", "cancel_order"], "尚未执行"),
]
EXTRA = [
    ("items", "查询 ORD10002 商品明细", ["get_order", "get_order_items"], "定制马克杯"),
    ("shipment", "查 ORD10001 的物流", ["get_order", "track_shipment"], "DEMO00001"),
    ("inventory", "查询 SKU-TEE 库存", ["check_inventory"], "库存 0"),
    ("other", "查询 ORD10007 的状态", ["get_order"], "订单不可用"),
    ("consult", "ORD10003 可以取消吗？", ["get_order"], "可申请取消"),
    ("shipped", "帮我取消 ORD10001", ["get_order", "cancel_order"], "不允许"),
    (
        "return",
        "帮我申请退货 ORD10002",
        ["get_order", "get_order_items", "create_return_request"],
        "尚未执行",
    ),
    ("hours", "客服什么时候上班", ["mcp_store_hours"], "09:00-24:00"),
    ("cutoff", "仓库几点截单", ["mcp_warehouse_cutoff"], "16:00"),
]


class Capped(OpenAIResponses):
    def __init__(self, args):
        key = os.getenv("OPENAI_API_KEY")
        if not key and args.env_file:
            key = dotenv_values(args.env_file, interpolate=False).get("OPENAI_API_KEY")
        super().__init__(key or "")
        self.ledger = ROOT / ".cache" / "phase4-requests.log"
        self.ledger.parent.mkdir(exist_ok=True)

    async def generate(self, system, user):
        with self.ledger.open("a+", encoding="utf8") as stream:
            stream.seek(0)
            n = len(stream.readlines())
            if n >= 15:
                raise SystemExit("已达到 15 次本轮累计请求限制")
            print(n + 1, file=stream, flush=True)
        return await super().generate(system, user)


def principal(user="u_demo"):
    return ToolContext(user, "cli", uuid4().hex)


async def snapshot(db):
    async with db.sessions() as s:

        async def count(table):
            return await s.scalar(select(func.count()).select_from(table))

        return dict(
            orders={
                o.order_id: o.status
                for o in await s.scalars(select(Order).where(Order.user_id == "u_demo"))
            },
            refunds=await count(Refund),
            returns=await count(Return),
            writes=await s.scalar(
                select(func.count())
                .select_from(AuditLog)
                .where(AuditLog.status == "executed")
            ),
            pending=await s.scalar(
                select(func.count())
                .select_from(PendingAction)
                .where(PendingAction.status == "pending")
            ),
        )


async def run(args, app, report):
    db = app.database
    await db.initialize()
    svc = app.business.actions
    rows = report["scenarios"]
    calls = []
    ids = {}

    async def ask(case):
        name, q, expected, term = case
        r = await app.ask(q)
        t = r.trace
        b = t["business"]
        p = b["pending_action"]
        if p:
            ids[name] = p["action_id"]
        tools = b["tool_results"]
        selected = [x["tool_name"] for x in tools]
        calls.extend(t["calls"])
        plan = b["plan"]
        match = bool(plan and [st["tool_name"] for st in plan["steps"]] == expected)
        arguments = bool(
            plan
            and all(
                (
                    st["arguments"].get("order_id") in q
                    if "order_id" in st["arguments"]
                    else True
                )
                and (
                    st["arguments"].get("sku") in q
                    if "sku" in st["arguments"]
                    else True
                )
                and st["arguments"].get("query", q) == q
                and st["arguments"].get("reason", q) == q
                for st in plan["steps"]
            )
        )
        text = (
            r.answer.answer.replace(p["action_id"], "<action_id>")
            if p
            else r.answer.answer
        )
        evidence = r.answer.citation_chunk_ids
        ok = (
            term in text
            and selected == expected
            and arguments
            and (r.answer.refused == (name in {"other", "shipped"}))
        )
        if name == "mixed":
            ok = (
                ok
                and any("定制商品不适用" in c.content for c in r.citations)
                and "定制" in text
            )
        if name in ("hours", "cutoff"):
            ok = ok and tools[0]["source"] == "mcp" and b["mcp"] == "ready"
        if name == "other":
            ok = (
                ok
                and tools[0]["error_code"] == "order_unavailable"
                and not tools[0]["output"]
            )
        if name in ("cancel", "return", "refund"):
            ok = ok and p is not None
        rows[name] = dict(
            query=q,
            expected=expected,
            actual=selected,
            plan=plan,
            plan_source=b["plan_source"],
            plan_error=b["plan_error"],
            strategy=t["strategy"],
            skill=b["skill"],
            path_match=match,
            arguments_match=arguments,
            tool_count=b["tool_call_count"],
            tool_status=[
                (x["status"], x["error_code"], x["permission"], x["source"])
                for x in tools
            ],
            checks=t["checks"],
            answer=text,
            answer_source=b["answer_source"],
            citations=evidence,
            refused=r.answer.refused,
            calls=t["calls"],
            ms=t["ms"]["total"],
            stage_ms=b["ms"],
            passed=ok,
        )
        print(name, b["plan_source"], selected, ok, t["usage"], flush=True)
        save(args, report)

    report["before"] = await snapshot(db)
    for case in LIVE + ([] if args.live else EXTRA):
        await ask(case)
    after = report["proposed"] = await snapshot(db)
    assert after["writes"] == 0 and after["orders"] == report["before"]["orders"]
    assert after["refunds"] == report["before"]["refunds"] and after["returns"] == 0
    assert after["pending"] == (1 if args.live else 2)
    if not args.live:
        denied = await svc.resolve(principal("u_other"), ids["cancel"], confirm=True)
        rejected = await svc.resolve(principal(), ids["return"], confirm=False)
        assert (
            denied.error_code == "action_unavailable" and rejected.status == "rejected"
        )
        assert (await snapshot(db))["writes"] == 0
        # Use the delivered mug for the refund so cancellation is independent.
        await ask(
            (
                "refund",
                "帮我申请退款 ORD10002",
                ["get_order", "create_refund_request"],
                "尚未执行",
            )
        )
        assert (await snapshot(db))["refunds"] == after["refunds"]
        pair = await asyncio.gather(
            *(svc.resolve(principal(), ids["refund"], confirm=True) for _ in range(2))
        )
        assert (
            sum(r.written for r in pair) == 1
            and sum(r.replayed for r in pair) == 1
            and pair[0].output == pair[1].output
        )
        report.update(
            other_confirmation=denied.error_code,
            rejected_return=rejected.status,
            concurrent_refund=[r.status for r in pair],
            same_receipt=True,
        )
    first = await svc.resolve(principal(), ids["cancel"], confirm=True)
    again = await svc.resolve(principal(), ids["cancel"], confirm=True)
    assert first.written and again.replayed and first.output == again.output
    final = report["after"] = await snapshot(db)
    assert final["orders"]["ORD10003"] == "cancelled" and final["returns"] == 0
    assert final["refunds"] - after["refunds"] == int(not args.live)
    assert final["writes"] == 1 + int(not args.live) and final["pending"] == 0
    report.update(
        cancel=[first.status, again.status],
        usage=usage(calls),
        queries=len(rows),
        completed=sum(r["passed"] for r in rows.values()),
        plan_match=sum(r["path_match"] for r in rows.values()),
        tools_match=sum(r["actual"] == r["expected"] for r in rows.values()),
        arguments_match=sum(r["arguments_match"] for r in rows.values()),
        tools=sum(r["tool_count"] for r in rows.values()),
        unauthorized_writes=0,
        duplicate_writes=0,
    )


def save(args, report):
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


async def main(args):
    if args.output.exists():
        raise SystemExit("请选择未使用的输出路径")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    report = dict(model=MODEL if args.live else None, scenarios={})
    with TemporaryDirectory() as td:
        start = perf_counter()
        settings = Settings.adaptive(
            business_db_path=Path(td) / "business.sqlite",
            offline=not args.live,
            mcp_enabled=not args.live,
            reranker_model=args.reranker_model,
        )
        app = AdaptiveRAG(
            load_corpus(ROOT / "knowledge"),
            model=Capped(args) if args.live else None,
            settings=settings,
        )
        try:
            pipe = app.retrieval().pipeline
            pipe.scorer.load()
            report.update(
                warmup_ms=(perf_counter() - start) * 1000,
                embedding=pipe.index.dense.embedder.model_name,
                reranker=Path(settings.reranker_model).name,
            )
            await run(args, app, report)
            save(args, report)
            print(report["completed"], report["queries"], report["usage"])
            assert report["completed"] == report["queries"]
        finally:
            await app.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reranker-model", default=Settings().reranker_model)
    parser.add_argument(
        "--live",
        action="store_true",
        help="仅限已授权的 3 个演示问题，最多 15 次付费调用",
    )
    parser.add_argument("--env-file", type=Path)
    asyncio.run(main(parser.parse_args()))
