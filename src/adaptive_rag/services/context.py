"""Deterministic, non-authoritative topic memory and a per-call budget."""

import re
from dataclasses import dataclass

from ..agents.intent import support_question
from ..guardrails.injection import guardrail
from ..tools.permissions import ORDER

PRODUCT = re.compile(r"定制马克杯|降噪耳机|纯棉\s*T\s*恤|手机|衣服")
FOLLOW = re.compile(
    r"^(那|它|这[个笔单款]|刚才|上面|之前|现在|(?:如果)?有裂纹)|呢[?？]?$"
)
POLICY = re.compile(r"包邮|运费|附加费|优惠券|清关|发票|七天无理由|售后政策")
REFERENCE = re.compile(r"它|这[个笔单款]|该订单|上面|刚才|之前")
BUSINESS = re.compile(r"订单|发货|物流|快递|取消|退款|到哪|状态|签收|这[笔单]")
DECISION = re.compile(r"(好的?|可以|确认|同意|执行|是的?|确定|拒绝|取消)[！!。 ]*")


def estimate(*parts):
    # Conservative UTF-8 byte estimate, plus room for message framing.
    return sum(len(s.encode("utf8")) + 16 for s in parts)


@dataclass(frozen=True)
class Budget:
    total: int = 16000
    thresholds: tuple[float, float, float] = (0.50, 0.70, 0.85)
    reserve: int = 1600
    margin: int = 512

    def __post_init__(self):
        a, b, c = self.thresholds
        if not 0 < a < b < c <= 1 or self.available < 512:
            raise ValueError("无效的上下文预算")

    @property
    def available(self):
        return self.total - self.reserve - self.margin


class Budgeted:
    def __init__(self, model, budget):
        self.model = model
        self.model_name = model.model_name
        self.budget = budget

    async def generate(self, system, user):
        if estimate(system, user) > self.budget.available:
            raise OverflowError("模型上下文超出预算")
        return await self.model.generate(system, user)


def topics(text):
    return {x.upper() for x in ORDER.findall(text)}, set(PRODUCT.findall(text))


def summarize(previous, rows):
    # Keep only bounded structured hints. Two distinct IDs are enough to flag ambiguity.
    orders, products = topics(previous)
    for row in rows:
        if row.role == "user" and not guardrail(row.content):
            ids, items = topics(row.content)
            orders.update(ids)
            products.update(items)
    return " ".join(sorted(orders)[:2] + sorted(products)[:2])


@dataclass(frozen=True)
class ModelContext:
    summary: str
    through: int
    recent: tuple
    compression: str

    def resolve(self, q):
        if guardrail(q):
            return q, None
        if DECISION.fullmatch(q):
            return q, "如需确认或拒绝操作，请使用对应的操作卡片。"
        if len(set(ORDER.findall(q.upper()))) > 1:
            return q, "一次请指定一个订单号，我再为你核对。"
        if ORDER.search(q) or PRODUCT.search(q) or support_question(q):
            return q, None
        # A conditional policy question may stand alone even after an order lookup.
        if POLICY.search(q) and not REFERENCE.search(q):
            return q, None
        business = BUSINESS.search(q)
        if not FOLLOW.search(q) and not (business and re.search("查|帮我|能取消", q)):
            return q, None
        if self.compression == "incomplete":
            return q, "请补充具体商品或订单号，我再为你查询。"
        orders, items = topics(self.summary)
        for row in self.recent:
            if row.role == "user" and not guardrail(row.content):
                ids, products = topics(row.content)
                orders.update(ids)
                items.update(products)
        if not orders and not items and not REFERENCE.search(q):
            return q, None
        if business or (orders and not items):
            if len(orders) != 1:
                return q, "请明确要查询的订单号，以便重新核对当前状态。"
            return f"查询订单 {next(iter(orders))} 的当前状态。{q}", None
        if len(items) == 1:
            topic = "质量问题退货咨询" if "裂纹" in q else "相关政策"
            return f"{next(iter(items))}{topic}，{q}", None
        return q, "请补充具体商品或订单号，我再为你查询。"


def build_context(session, rows, query, budget):
    summary = session.summary
    through = session.summary_through_message_id
    a, b, c = budget.thresholds
    ratio = estimate(summary, query, *(r.content for r in rows)) / budget.available
    keep = 8 if ratio < a else 6 if ratio < b else 4
    stage = "normal" if ratio < a else "compact" if ratio < b else "window"
    # Mark a whole prefix before taking the tail. Keep inputs intact in storage.
    old = rows[:-keep]
    if old or (ratio >= c and rows):
        old = old or rows[:-1]
        if old:
            try:
                summary = summarize(summary, old)
                through = old[-1].message_id
                stage = "summary"
            except Exception:
                stage = "summary_failed"
    left = budget.available - estimate(query, summary)
    tail = []
    for row in reversed(rows[len(old) :]):
        left -= estimate(row.content)
        if left < 0:
            break
        tail.append(row)
    if len(tail) + len(old) < len(rows) or stage == "summary_failed":
        # Never lose ambiguity when the unsummarized part exceeds the window.
        stage = "incomplete"
    return ModelContext(summary, through, tuple(reversed(tail)), stage)
