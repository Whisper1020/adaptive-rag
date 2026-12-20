"""Small Phase 5 acceptance run. No network model unless --live is explicit."""

import argparse
import json
import logging
import os
import re
import secrets
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from dotenv import dotenv_values
from fastapi.testclient import TestClient

from adaptive_rag.api.app import create_app
from adaptive_rag.providers.openai import (
    ENDPOINT,
    MODEL,
    OpenAIResponses,
    request_tokens,
)
from adaptive_rag.services.container import ServiceConfig
from adaptive_rag.services.context import Budget, estimate

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
LIMIT = 40
TOKENS = 80000
API = "/api/v1"
BUDGET = Budget()
QUESTIONS = [
    (
        "shipping",
        "订单实付满59元，寄到新疆，包邮券能抵扣偏远附加费吗？还要付多少附加费？",
        "shipping",
        False,
    ),
    ("custom", "定制马克杯支持七天无理由退货吗？", "mug", True),
    ("crack", "那如果有裂纹呢？", "mug", True),
    ("order", "查询订单 ORD10003 的状态", "order", False),
    ("eligibility", "现在能取消吗？", "order", True),
    ("summary", "现在这笔订单是什么状态？", "long", False),
    ("proposal", "帮我取消订单 ORD10003", "order", True),
]


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf8")
    temp.replace(path)


class Capped(OpenAIResponses):
    """One run only. Charge attempts before dispatch, fail closed on missing usage."""

    def __init__(self, key, ledger):
        super().__init__(key)
        if MODEL != "gpt-6.2-sol" or ENDPOINT != "https://api.openai.com/v1/responses":
            raise ValueError("模型或官方地址不符")
        self.ledger = ledger
        self.count = 0
        self.blocked = None
        self.case = ""

    def record(self, **fields):
        with self.ledger.open("a", encoding="utf8") as stream:
            print(
                json.dumps(dict(case=self.case, n=self.count, **fields)),
                file=stream,
                flush=True,
            )
            os.fsync(stream.fileno())

    async def generate(self, system, user):
        reserve = estimate(system, user) + BUDGET.reserve + BUDGET.margin
        if self.blocked or self.count >= LIMIT or self.total_tokens + reserve > TOKENS:
            self.blocked = self.blocked or "budget"
            raise RuntimeError("付费请求已停止")
        self.blocked = "unaccounted"
        self.count += 1
        self.record(reserve=reserve)
        before = self.total_tokens
        try:
            reply = await super().generate(system, user)
        except Exception as exc:
            self.record(error=type(exc).__name__, tokens=None)
            raise
        used = request_tokens.get()
        if not used or self.total_tokens - before != used or used > reserve:
            self.record(error="usage", tokens=used)
            raise RuntimeError("用量未确认或超出本次预留")
        self.record(tokens=used)
        self.blocked = None
        print(self.case, self.count, self.total_tokens, flush=True)
        return reply


def seed(config, headers, db):
    # Build the long history locally, then discard this whole app instance.
    with TestClient(create_app(config), headers=headers) as client:
        sid = None
        for q in ["查询订单 ORD10001 的状态"] + ["你好"] * 7:
            data = (
                client.post(API + "/chat", json=dict(message=q, session_id=sid))
                .raise_for_status()
                .json()
            )
            assert data["token_usage"]["requests"] == 0
            sid = data["session_id"]
    with closing(sqlite3.connect(db)) as conn:
        summary, checkpoint = conn.execute(
            "SELECT summary, summary_through_message_id FROM sessions WHERE session_id=?",
            (sid,),
        ).fetchone()
        count = conn.execute(
            "SELECT count(*) FROM messages WHERE session_id=?", (sid,)
        ).fetchone()[0]
    assert count == 16 and summary == "ORD10001" and checkpoint > 0
    return sid, dict(messages=count, checkpoint=checkpoint, topic=summary, paid_calls=0)


def receive(response):
    events = []
    for block in response.text.replace("\r\n", "\n").split("\n\n"):
        fields = dict(
            line.split(": ", 1) for line in block.splitlines() if ": " in line
        )
        if "event" in fields:
            events.append((fields["event"], json.loads(fields["data"])))
    names = [name for name, _ in events]
    if names and names[-1] == "error":
        return events[-1][1], names
    assert names[0] == "started" and names[-2:] == ["answer", "done"]
    answer = events[-2][1]
    assert events[0][1]["trace_id"] == answer["trace_id"]
    assert (
        "".join(d["text"] for name, d in events if name == "token") == answer["answer"]
    )
    return answer, names


def confirm(client, db, sid, action, model):
    assert action["tool_name"] == "cancel_order"
    assert (
        action["arguments"] == {"order_id": "ORD10003"}
        and action["status"] == "pending"
    )
    route = API + "/actions/" + action["action_id"] + "/confirm"
    body = dict(session_id=sid, confirm=True)
    before = model.count if model else 0
    with closing(sqlite3.connect(db)) as conn:
        sql = "SELECT status FROM orders WHERE order_id='ORD10003'"
        initial = conn.execute(sql).fetchone()[0]
        assert initial == "paid"
        first = client.post(route, json=body).raise_for_status().json()
        second = client.post(route, json=body).raise_for_status().json()
        final = conn.execute(sql).fetchone()[0]
        receipts = conn.execute(
            "SELECT count(*) FROM messages WHERE receipt_for=?", (action["action_id"],)
        ).fetchone()[0]
        audits = conn.execute(
            "SELECT count(*) FROM audit_logs WHERE action_id=? AND status='executed'",
            (action["action_id"],),
        ).fetchone()[0]
    assert first["status"] == "executed" and second["replayed"]
    assert first["receipt"] == second["receipt"] and final == "cancelled"
    assert receipts == audits == 1 and (not model or model.count == before)
    return dict(
        initial=initial,
        final=final,
        first=first["status"],
        repeat=second["status"],
        same_receipt=True,
        receipts=receipts,
        success_audits=audits,
        paid_calls=0,
    )


def exercise(client, db, report, model, sessions, traces, output):
    info = client.get(API + "/ready").raise_for_status().json()
    assert not info["degraded"] and info["llm"] == (
        "configured" if model else "disabled"
    )
    report["capabilities"] = info
    for name, q, group, stream in QUESTIONS:
        if model:
            if model.blocked:
                break
            model.case = name
        start = perf_counter()
        traces.clear()
        response = client.post(
            API + ("/chat/stream" if stream else "/chat"),
            json=dict(message=q, session_id=sessions.get(group)),
        )
        elapsed = round((perf_counter() - start) * 1000, 1)
        data, events = (
            receive(response)
            if stream and response.status_code == 200
            else (response.json(), [])
        )
        row = dict(
            case=name,
            question=q,
            transport="sse" if stream else "json",
            http=response.status_code,
            ms=elapsed,
            events=events,
            error_code=data.get("error_code"),
        )
        report["cases"].append(row)
        if model:
            report["requests"] = model.count
            report["total_tokens"] = model.total_tokens
            report["stop"] = model.blocked
        if traces:
            trace = traces[-1]
            row.update(
                nodes=trace["nodes"],
                rounds=trace["retrieval_rounds"],
                checks=trace["checks"],
                validations=trace["validations"],
                self_corrected=trace["self_corrected"],
                calls=[
                    dict(
                        stage=c["stage"],
                        tokens=c["tokens"],
                        success=c["success"],
                        ms=round(c["ms"], 1),
                    )
                    for c in trace["calls"]
                ],
                planner=trace.get("business", {}).get("plan_source"),
                plan_error=trace.get("business", {}).get("plan_error"),
                evidence_ids=trace.get("evidence_ids", []),
            )
        write_json(output, report)
        if "answer" not in data or (model and model.blocked):
            print(name, "stopped or failed", row["error_code"], flush=True)
            continue
        sid = sessions.setdefault(group, data["session_id"])
        assert (
            data["session_id"] == sid
            and response.headers["x-trace-id"] == data["trace_id"]
        )
        history = (
            client.get(API + "/sessions/" + sid).raise_for_status().json()["messages"]
        )
        user, answer = history[-2:]
        assert (
            user["content"] == q
            and answer["content"] == data["answer"]
            and answer["trace_id"] == data["trace_id"]
        )
        row.update(
            resolved_query=user["resolved_query"],
            history_size=len(history),
            compression=user["compression"],
            answer=re.sub(r"act_[a-f0-9]+", "[操作编号]", data["answer"]),
            strategy=data["strategy"],
            source=data["source"],
            refused=data["refused"],
            tools=data["tools"],
            citations=[c["chunk_id"] for c in data["citations"]],
            persisted=True,
        )
        if name == "summary":
            assert "ORD10001" in user["resolved_query"] and len(history) == 18
        write_json(output, report)
        if name == "proposal" and data["pending_action"]:
            report["confirmation"] = confirm(
                client, db, sid, data["pending_action"], model
            )
        else:
            assert not data["pending_action"]
        print(name, row["strategy"], row["source"], row["refused"], flush=True)
        write_json(output, report)


def main(args):
    CACHE.mkdir(exist_ok=True)
    output = CACHE / ("phase5-live-run.json" if args.live else "phase5-dry-run.json")
    ledger = CACHE / "phase5-live-ledger.jsonl"
    model = None
    if args.live:
        if (
            output.exists()
            or ledger.exists()
            or (ROOT / "docs/phase5-live.json").exists()
        ):
            raise SystemExit("存在本轮记录，禁止自动重复付费")
        key = os.getenv("OPENAI_API_KEY")
        if not key and args.env_file:
            key = dotenv_values(args.env_file, interpolate=False).get("OPENAI_API_KEY")
        model = Capped(key or "", ledger)
    logging.disable(logging.INFO)
    token = secrets.token_hex(32)
    headers = {"Authorization": "Bearer " + token}
    with TemporaryDirectory() as folder:
        db = Path(folder) / "demo.db"
        config = ServiceConfig(
            database_url=f"sqlite+aiosqlite:///{db}",
            tokens={token: "u_demo"},
            knowledge=ROOT / "knowledge",
            reranker=args.reranker_model,
            budget=BUDGET,
        )
        sid, summary = seed(config, headers, db)
        app = create_app(replace(config, llm=args.live), model=model)
        traces = []
        metrics = app.state.container.metrics
        original = metrics.graph

        def observe(trace):
            traces.append(trace)
            original(trace)

        metrics.graph = observe
        report = dict(
            model=MODEL if model else None,
            limits=dict(requests=LIMIT, tokens=TOKENS),
            requests=0,
            total_tokens=0,
            summary_seed=summary,
            cases=[],
        )
        with TestClient(app, headers=headers) as client:
            if model:
                ledger.touch(exist_ok=False)
            exercise(client, db, report, model, {"long": sid}, traces, output)
        assert len(report["cases"]) == len(QUESTIONS) and not report.get("stop")
        calls = [call for row in report["cases"] for call in row["calls"]]
        assert (
            len(calls) == report["requests"]
            and sum(c["tokens"] for c in calls) == report["total_tokens"]
        )
        print("total", report["requests"], report["total_tokens"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live", action="store_true", help="需单独授权，仅执行固定演示问题"
    )
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--reranker-model", default=ServiceConfig.reranker)
    main(parser.parse_args())
