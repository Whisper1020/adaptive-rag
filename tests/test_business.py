import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from adaptive_rag.agents.executor import Executor
from adaptive_rag.agents.graph import AdaptiveRAG
from adaptive_rag.agents.planner import AgentPlan, Planner, PlanStep, validate_plan
from adaptive_rag.config import Settings
from adaptive_rag.mcp.client import MCP_NAMES, MCPToolProxy, local_tools
from adaptive_rag.retrieval import load_corpus
from adaptive_rag.skills.loader import SkillLoader, SkillMatcher
from adaptive_rag.tools.base import (
    WRITES,
    QueryInput,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolRisk,
)
from adaptive_rag.tools.factory import build_registry
from adaptive_rag.tools.permissions import allowed_names, explicit_writes

pytestmark = pytest.mark.asyncio
ROOT = Path(__file__).resolve().parents[1]
CTX = ToolContext("u_demo", "cli", "test")
CANCEL = "帮我取消 ORD10003"
CONSULT = "ORD10003 可以取消吗？"
MIX = "ORD10002 还能七天无理由退货吗"


class Model:
    def __init__(self, *data):
        self.data = list(data)
        self.inputs = []

    async def generate(self, system, user):
        self.inputs.append((system, user))
        if not self.data:
            pytest.fail("Unexpected LLM call")
        result = self.data.pop(0)
        if isinstance(result, Exception):
            raise result
        return (
            result
            if isinstance(result, str)
            else json.dumps(result, ensure_ascii=False)
        )


@pytest_asyncio.fixture
async def app(tmp_path):
    settings = Settings.adaptive(
        business_db_path=tmp_path / "demo.sqlite",
        offline=True,
        retriever="bm25",
        rerank=False,
    )
    a = AdaptiveRAG(load_corpus(ROOT / "knowledge"), settings=settings, model=Model())
    await a.database.initialize()
    yield a
    await a.close()


@pytest.fixture
def registry(app):
    return build_registry(
        app.database, app.business.corpus, app.retrieval, app.settings
    )


async def test_registry(registry):
    assert len(registry.names()) == 15
    with pytest.raises(ValueError):
        registry.register(registry.get("get_order"))
    with pytest.raises(KeyError):
        registry.get("wrong")
    assert len(registry.definitions({"get_order", "mcp_store_hours"})) == 1


@pytest.mark.parametrize(
    "tool,args,key",
    [
        ("get_order", dict(order_id="ORD10001"), "shipped"),
        ("get_order_items", dict(order_id="ORD10002"), "马克杯"),
        ("track_shipment", dict(order_id="ORD10002"), "已签收"),
        ("get_refund_status", dict(order_id="ORD10006"), "RF-DEMO"),
        ("search_products", dict(query="纯棉"), "SKU-TEE"),
        ("get_product_detail", dict(sku="SKU-HEADSET"), "29900"),
        ("recommend_products", dict(query="马克杯"), "SKU-MUG-CUSTOM"),
        ("check_inventory", dict(sku="SKU-TEE"), "inventory"),
        ("get_coupon", dict(code="SHIP0"), "不可抵偏远"),
        ("get_warranty", dict(sku="SKU-HEADSET"), "数码配件"),
        ("search_knowledge", dict(query="定制商品退货"), "return_policy"),
        ("escalate_to_human", {}, "模拟转人工"),
    ],
)
async def test_read_tools(registry, tool, args, key):
    r = await registry.get(tool).run(CTX, args)
    assert r.success and key in str(r.output) and r.result_id and r.ms >= 0
    bad = await registry.get(tool).run(CTX, args | dict(user_id="u_other"))
    assert not bad.success and bad.error_code == "invalid_arguments"


@pytest.mark.parametrize("name", list(WRITES))
async def test_direct_call_cannot_write(registry, name):
    tool = registry.get(name)
    args = {"order_id": "ORD10003"}
    if name != "cancel_order":
        args["reason"] = "test"
    forged = ToolContext("u_demo", "cli", "id", "act_fake", "act_fake")
    assert (await tool.run(forged, args)).error_code == "confirmation_required"
    with pytest.raises(Exception, match="confirmation_required"):
        await tool.execute(forged, tool.input_model(**args))


@pytest.mark.parametrize(
    "tool", ["get_order", "get_order_items", "track_shipment", "get_refund_status"]
)
async def test_private_and_missing_look_same(registry, tool):
    for oid in ["ORD10007", "ORD99999"]:
        r = await registry.get(tool).run(CTX, dict(order_id=oid))
        assert (
            not r.output
            and r.error_code == "order_unavailable"
            and r.permission == "denied"
        )


@pytest.mark.parametrize(
    "tool", ["check_inventory", "get_warranty", "get_product_detail"]
)
async def test_unknown_product(registry, tool):
    r = await registry.get(tool).run(CTX, dict(sku="SKU-MISSING"))
    assert not r.success and r.error_code == "unknown_sku"
    if tool == "get_warranty":
        assert not (await registry.get(tool).run(CTX, dict(sku="SKU-TEE"))).success


@pytest.mark.parametrize(
    "q,expected",
    [
        (CANCEL, "order_cancellation"),
        (MIX, "return_handling"),
        ("查询订单商品明细", "order_tracking"),
        ("推荐耳机", "product_recommend"),
    ],
)
async def test_skills(q, expected, registry):
    skill = SkillMatcher().match(q, "faq_policy")
    assert len(SkillLoader.load()) == 4 and skill.name == expected
    scope = allowed_names(q, skill, registry)
    assert len(scope) < 15 and "search_knowledge" in scope
    assert not allowed_names(q, None, registry) & WRITES.keys()


def step(name="get_order", num=1, **kw):
    return dict(
        step_id=num,
        goal="查询",
        tool_name=name,
        arguments=kw or {"order_id": "ORD10003"},
    )


@pytest.mark.parametrize(
    "bad",
    [
        "bad json",
        RuntimeError("secret"),
        dict(steps=[step("undefined")]),
        dict(steps=[step("get_order_items")]),
        dict(steps=[step(num=0)]),
        dict(steps=[step(user_id="u_other")]),
        dict(steps=[step(order_id="ORD10007")]),
        dict(steps=[step(), step("cancel_order", 2)]),
        dict(steps=[step(num=i) for i in range(1, 8)]),
    ],
)
async def test_planner_cannot_escalate(registry, bad):
    outcome = await Planner().plan(
        CONSULT, "cancel_order", None, {"get_order"}, registry, 6, Model(bad)
    )
    assert (
        outcome.source == "fallback" and outcome.error and "secret" not in outcome.error
    )
    assert (
        outcome.plan.steps[0].tool_name == "get_order" and len(outcome.plan.steps) == 1
    )


async def test_llm_valid_and_ungrounded_sku(registry):
    p = await Planner().plan(
        CANCEL,
        "cancel_order",
        None,
        {"get_order", "cancel_order"},
        registry,
        6,
        Model(dict(steps=[step(), step("cancel_order", 2)])),
    )
    assert p.source == "llm"
    bad = AgentPlan(steps=[PlanStep(**step("check_inventory", sku="SKU-HEADSET"))])
    with pytest.raises(ValueError, match="ungrounded_sku"):
        validate_plan(bad, "查 SKU-TEE 库存", {"check_inventory"}, registry, 6)


@pytest.mark.parametrize(
    "q",
    [
        CONSULT,
        "不要帮我取消 ORD10003",
        "如果取消订单 ORD10003 有什么后果",
        "我的退款到了吗",
        "退款规则是什么",
        "ORD10003 取消订单需要什么材料",
        "ORD10003 退款进度",
        "我昨天申请退款 ORD10003",
        "取消订单后 ORD10003 会退款吗",
        "ORD10003 退款",
    ],
)
async def test_no_implicit_writes(q):
    assert not explicit_writes(q)


@pytest.mark.parametrize(
    "q,expected",
    [
        (CANCEL, "pending"),
        ("帮我申请退款", "clarify"),
        ("帮我取消并退款 ORD10003", "clarify"),
        ("帮我取消 ORD10003 和 ORD10001", "clarify"),
        (CONSULT, "read"),
        ("帮我取消 ORD10001", "denied"),
        ("查询 ORD10001 物流", "read"),
        ("查 ORD10007 物流", "denied"),
        ("查询 SKU-TEE 库存", "read"),
        ("帮我申请退货 ORD10002", "pending"),
        ("帮我申请退款 ORD10003", "pending"),
        ("推荐耳机", "read"),
        ("我的退款到了吗", "clarify"),
    ],
)
async def test_graph(app, q, expected):
    r = await app.ask(q)
    b = r.trace["business"]
    assert b["execution_status"] == expected and not b["written"]
    assert bool(b["pending_action"]) == (expected == "pending")
    assert not r.citations and not r.trace["calls"]
    if "ORD10007" in q:
        assert b["tool_call_count"] == 1 and not b["business_sources"]
    if "SKU-TEE" in q:
        assert "库存 0" in r.answer.answer


async def test_mixed_offline(app):
    r = await app.ask(MIX)
    assert "不适用" in r.answer.answer and "马克杯" in r.answer.answer and r.citations
    b = r.trace["business"]
    assert len(b["business_sources"]) == 2 and b["tool_call_count"] == 3
    assert b["tool_results"][-1]["output"]["retrieval"]["original"].startswith(
        "定制商品"
    )
    assert all(c.chunk_id in r.trace["evidence_ids"] for c in r.citations)


@pytest.mark.parametrize(
    "variant", ["unsupported", "invalid_citation", "unavailable", "incomplete"]
)
async def test_untrusted_mixed_answer(app, variant):
    intent = dict(label="return_exchange", confidence=0.9, rationale="售后")
    raw = dict(
        answer="已成功退款999元。",
        citation_chunk_ids=[
            "invalid" if variant == "invalid_citation" else "return_policy_2f2e66b9_02"
        ],
        refused=False,
    )
    verdict = (
        RuntimeError("down")
        if variant == "unavailable"
        else dict(supported=variant == "incomplete", complete=variant != "incomplete")
    )
    model = Model(intent, "invalid", raw, verdict)
    from dataclasses import replace

    online = AdaptiveRAG(
        app.business.corpus, settings=replace(app.settings, offline=False), model=model
    )
    try:
        r = await online.ask(MIX)
        assert "999" not in r.answer.answer and "不适用" in r.answer.answer
        assert r.trace["business"]["answer_source"] == "template"
        if variant != "invalid_citation":
            assert (
                "马克杯" in model.inputs[-1][1]
                and r.context.text in model.inputs[-1][1]
            )
            assert r.trace["checks"]
    finally:
        await online.close()


@pytest.mark.parametrize(
    "limit,enabled,expected",
    [(1, True, "budget_exhausted"), (2, True, "degraded"), (2, False, "failed")],
)
async def test_fallback_budget(app, limit, enabled, expected):
    from dataclasses import replace

    async def fail(ctx, args):
        raise RuntimeError()

    async def search(ctx, args):
        return {"products": []}

    reg = ToolRegistry()
    reg.register(Tool("recommend_products", "推荐", QueryInput, fail))
    reg.register(Tool("search_products", "搜索", QueryInput, search))
    plan = AgentPlan(steps=[PlanStep(**step("recommend_products", query="耳机"))])
    executor = Executor(
        reg, app.business.actions, replace(app.settings, max_tool_calls=limit)
    )
    results, status = await executor.run(
        CTX, plan, "推荐耳机", reg.names() if enabled else {"recommend_products"}
    )
    assert status == expected and len(results) <= limit
    if expected == "degraded":
        assert (
            results[-1].fallback_from == "recommend_products" and not results[0].success
        )


async def test_mcp_stdio_and_close():
    reg = ToolRegistry()
    async with local_tools(reg, True) as state:
        assert state == "ready" and reg.names() == MCP_NAMES
        for name in MCP_NAMES:
            tool = reg.get(name)
            assert tool.risk == ToolRisk.EXTERNAL and tool.schema["type"] == "object"
            assert (await tool.run(CTX, {})).success
            assert not (await tool.run(CTX, {"user_id": "bad"})).success
    assert not (await tool.run(CTX, {})).success


@pytest.mark.parametrize("mode", ["timeout", "error", "exit"])
async def test_mcp_errors(mode):
    class Stub:
        async def call_tool(self, *args):
            if mode == "timeout":
                await asyncio.sleep(1)
            if mode == "exit":
                raise BrokenPipeError()
            return SimpleNamespace(isError=True)

    d = SimpleNamespace(
        name="mcp_store_hours",
        annotations=SimpleNamespace(readOnlyHint=True),
        description="test",
        inputSchema={"type": "object"},
    )
    r = await MCPToolProxy(Stub(), d, 0.01).run(CTX, {})
    assert (
        r.error_code
        == {"timeout": "timeout", "error": "mcp_error", "exit": "tool_error"}[mode]
    )


async def test_server_unavailable_and_disabled(monkeypatch):
    def fail(*args):
        raise FileNotFoundError()

    monkeypatch.setattr("adaptive_rag.mcp.client.stdio_client", fail)
    reg = ToolRegistry()
    async with local_tools(reg, False) as state:
        assert state == "disabled"
    async with local_tools(reg, True) as state:
        assert state.startswith("unavailable") and not reg.names()


async def test_different_sessions_order_read_access(registry):
    r = await registry.get("get_order").run(
        ToolContext("u_other", "cli", "trace"), dict(order_id="ORD10007")
    )
    assert r.success and r.output["status"] == "paid"
    assert not (
        await registry.get("get_order").run(
            ToolContext("u_other", "cli", "trace"), dict(order_id="ORD10001")
        )
    ).success


async def test_mcp_rejects_unapproved_definition():
    for name, readonly in [("mcp_other", True), ("mcp_store_hours", False)]:
        d = SimpleNamespace(
            name=name,
            annotations=SimpleNamespace(readOnlyHint=readonly),
            description="test",
            inputSchema={"type": "object"},
        )
        with pytest.raises(ValueError):
            MCPToolProxy(None, d, 1)


async def test_write_failure_never_switches_tools(app, registry, monkeypatch):
    async def failed(*args):
        raise RuntimeError("private")

    monkeypatch.setattr(app.business.actions, "propose", failed)
    plan = AgentPlan.model_validate({"steps": [step(), step("cancel_order", 2)]})
    rows, status = await Executor(registry, app.business.actions, app.settings).run(
        CTX, plan, CANCEL, registry.names()
    )
    assert (
        status == "failed"
        and len(rows) == 2
        and rows[-1].error_code == "execution_error"
    )
    assert not rows[-1].written and not rows[-1].fallback_from


async def test_mcp_disabled_response(app):
    result = await app.ask("仓库几点截单")
    b = result.trace["business"]
    assert (
        result.answer.refused and b["mcp"] == "disabled" and b["tool_call_count"] == 0
    )


async def test_disabled_mcp_preserves_knowledge_route(app):
    r = await app.ask("客服什么时候上班")
    assert r.trace["strategy"] == "single" and "business" not in r.trace


async def test_explicit_cancel_and_read_only_scope(registry):
    assert explicit_writes("取消 ORD10003") == {"cancel_order"}
    skill = SkillMatcher().match(CANCEL, "cancel_order")
    assert not (allowed_names(CANCEL, skill, registry, True) & WRITES.keys())


async def test_pure_tool_unsupported_does_not_pass(app):
    from dataclasses import replace

    model = Model(
        dict(label="order_inquiry", confidence=0.9, rationale="查单"),
        "invalid",
        dict(supported=False, complete=True),
    )
    online = AdaptiveRAG(
        app.business.corpus, settings=replace(app.settings, offline=False), model=model
    )
    try:
        result = await online.ask("查询 ORD10001")
        assert result.answer.refused and result.trace["faithfulness"] == "unsupported"
    finally:
        await online.close()
