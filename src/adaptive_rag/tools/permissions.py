"""Derive authority from the original text and trusted configuration, never a model label."""

import re

from ..mcp.client import MCP_NAMES
from .base import WRITES

ORDER = re.compile(r"(?<![A-Za-z0-9_-])ORD[0-9]{4,16}(?![A-Za-z0-9_-])", re.I)
SKU = re.compile(r"(?<![A-Za-z0-9_-])SKU-[A-Z0-9-]+(?![A-Za-z0-9_-])", re.I)
GENERIC = {
    "get_order",
    "get_order_items",
    "track_shipment",
    "get_refund_status",
    "get_product_detail",
    "search_products",
    "check_inventory",
    "recommend_products",
    "get_warranty",
}
COMMON = {"search_knowledge", "get_coupon", "escalate_to_human"}


def mcp_target(q):
    if re.search("仓库.*(截单|截止|几点)", q):
        return "mcp_warehouse_cutoff"
    if re.search(
        "(客服|坐席).{0,10}(营业|上班|下班|几点|在线时间|工作时间|服务时间)", q
    ):
        return "mcp_store_hours"
    return None


def explicit_writes(q):
    text = re.sub(r"\s+", "", ORDER.sub("", q)).strip("。！!，,")
    # Only allow a complete imperative. A noun, question or negated request is not consent.
    actions = {
        "取消": "cancel_order",
        "退款": "create_refund_request",
        "退货": "create_return_request",
    }
    found = {name for token, name in actions.items() if token in text}
    if len(found) > 1 and re.search("同时|并|和|再|然后|、|，|,", text):
        return found
    if text == "取消" and ORDER.search(q):
        return {"cancel_order"}
    match = re.fullmatch(
        r"(请)?(帮我|替我|给我|我要|我想|麻烦|请你)?(立即|直接)?(?:把)?(?:这个|这笔|该|我的)?(?:订单)?(申请|办理|提交|发起)?(取消|退款|退货)(?:一下|申请|订单|这笔订单|这个订单|我的订单)?(?:吧)?",
        text,
    )
    if not match or text in {"退款", "退货", "取消"}:
        return set()
    return {actions[match[5]]}


def allowed_names(q, skill, registry, read_only=False):
    names = set(skill.tools) if skill else GENERIC.copy()
    names.update(COMMON)
    if mcp_target(q) in MCP_NAMES:
        names = {mcp_target(q)}
    writes = explicit_writes(q)
    if read_only or not skill or len(writes) != 1:
        writes = set()
    names -= set(WRITES) - writes
    return names & registry.names()


def permitted(tool, allowed):
    if tool.name not in allowed:
        return False
    if tool.source == "mcp":
        return tool.name in MCP_NAMES and not tool.write
    if tool.risk == "external":
        return tool.name == "escalate_to_human" and tool.source == "simulation"
    return tool.source == "local" and tool.write == (tool.name in WRITES)
