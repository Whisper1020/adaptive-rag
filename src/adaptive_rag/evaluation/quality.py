"""Guard important business invariants independently of generated labels."""

from . import NEW, OLD, REG, SPLITS, E, read, rows, save, sha, unique
from .dataset import check, norm

# Rule IDs refer to the checked-in registry. No online precedence engine.
CONTRACTS = [
    (
        "return_policy.3",
        "签收后 15 日内提交凭证",
        "签收",
        15,
        "日",
        "通用质量举证",
        None,
    ),
    (
        "return_electronics.3",
        "签收后 15 日内提交视频凭证",
        "签收",
        15,
        "日",
        "数码视频凭证",
        "return_policy.3",
    ),
    (
        "return_ceramic.2",
        "无需强制录像",
        None,
        None,
        None,
        "陶瓷照片，不能套用数码视频",
        "return_policy.3",
    ),
    (
        "cross_border.2",
        "签收 7 日内申请",
        "签收",
        7,
        "日",
        "跨境质量申请",
        "return_policy.3",
    ),
    (
        "return_food.1",
        "签收后 24 小时内",
        "签收",
        24,
        "小时",
        "未开封且外包装完好常温食品",
        "return_policy.1",
    ),
    (
        "return_apparel.1",
        "签收次日起 7 个自然日内",
        "签收次日",
        7,
        "自然日",
        "服饰无理由前提",
        "return_policy.1",
    ),
    ("exchange_size.2", "±1.5cm", "对照尺码表", 1.5, "cm", "公差", "size_guide.2"),
    (
        "return_apparel.2",
        "尺码与吊牌不符超过 1.5cm",
        "对照吊牌",
        1.5,
        "cm",
        "超过才可按此换货",
        "exchange_size.2",
    ),
    ("shipping.2", "满 59 元", "订单实付", 59, "元", "基础运费门槛", None),
    ("shipping.2", "加收 8 元", "偏远地区", 8, "元", "附加费", None),
    (
        "shipping_remote.1",
        "加收 15 元",
        "指定岛屿",
        15,
        "元",
        "与偏远费取高不叠加",
        "shipping.2",
    ),
    (
        "shipping_split.1",
        "满 59 元",
        "主单实付",
        59,
        "元",
        "拆单不重复收运费",
        "shipping.2",
    ),
    (
        "coupons.2",
        "满 59 免基础运费",
        "SHIP0",
        59,
        "元",
        "不可抵偏远附加费",
        "shipping.2",
    ),
    (
        "membership_plus.1",
        "每月发放 3 张运费券 PLUS_SHIP",
        "每月",
        3,
        "张",
        "正式会员，不能推断SHIP0额度",
        "coupons.2",
    ),
    (
        "membership_pass.4",
        "不发年卡月度运费券",
        None,
        None,
        None,
        "体验资格",
        "membership_plus.1",
    ),
    (
        "coupons.1",
        "满 99 减 10",
        "NEW10",
        99,
        "元",
        "门槛，定制不适用",
        "return_custom.3",
    ),
    (
        "promo_stacking.1",
        "满 300 减 50",
        "SHOP50",
        300,
        "元",
        "店铺券门槛",
        "promo_share.1",
    ),
    (
        "promo_evening.2",
        "满两件减8元",
        "晚场同款",
        8,
        "元",
        "晚场折扣",
        "promo_evening.4",
    ),
    (
        "promo_school.2",
        "SCHOOL6满60元减6元",
        "文具专场",
        60,
        "元",
        "校园门槛",
        "promo_school.4",
    ),
    (
        "pickup_return.3",
        "取件费 12 元",
        "无理由退货",
        12,
        "元",
        "质量问题取件免费",
        "return_policy.1",
    ),
    ("shipping_box.2", "免费保管18小时", "入柜通知发出", 18, "小时", "普通柜", None),
    (
        "shipping_school.3",
        "免费保管2天",
        "入站当日",
        2,
        "天",
        "校园站",
        "shipping_box.2",
    ),
    (
        "shipping_cold.2",
        "不投普通快递柜",
        None,
        None,
        None,
        "冷链限制",
        "shipping_box.1",
    ),
    (
        "invoice_vat.1",
        "确认收货后 5 个工作日",
        "确认收货",
        5,
        "工作日",
        "专票",
        "faq.2",
    ),
    (
        "faq.2",
        "确认收货后 48 小时",
        "确认收货",
        48,
        "小时",
        "普通电子发票",
        "invoice_vat.1",
    ),
    ("return_custom.1", "下单后 2 小时内", "下单", 2, "小时", "定制文案修改", None),
    ("complaint_sla.1", "24 小时内首次回复", "一般投诉", 24, "小时", "首次回复", None),
    (
        "complaint_sla.1",
        "4 小时内值班经理接入",
        "升级投诉",
        4,
        "小时",
        "经理介入",
        None,
    ),
    (
        "complaint_review.3",
        "结案后5个工作日",
        "结案",
        5,
        "工作日",
        "复议截止",
        "complaint_sla.1",
    ),
]
CODES = {
    "NEW10": {"coupons", "return_custom", "membership_plus", "promo_stacking"},
    "SHIP0": {"coupons", "promo_stacking"},
    "PLUS_SHIP": {"membership_plus", "promo_stacking"},
    "SHOP50": {"promo_stacking", "promo_share"},
    "NIGHT8": {"promo_evening"},
    "SCHOOL6": {"promo_school"},
    "BDAY9": {"promo_birthday"},
    "DELAY10": {"shipping_remote"},
    "LIVE15": {"live_presale"},
    "FRESH20": {"return_food"},
    "COMP10": {"complaint_sla"},
}


def verify(rules):
    facts = []
    for key, phrase, event, value, unit, scope, parent in CONTRACTS:
        r = rules[key]
        check(norm(phrase) in r["requirement"] and (not parent or parent in rules), key)
        facts.append(
            dict(
                rule_id=key,
                scope=scope,
                anchor=event,
                value=value,
                unit=unit,
                compare_with=parent,
                excerpt=norm(phrase),
            )
        )
    for code, allowed in CODES.items():
        actual = {
            k.split(".")[0]
            for k, r in rules.items()
            if code in r["requirement"] + r["section"]
        }
        check(actual == allowed, code)
    return facts


def main():
    lock = read(E / "manifests/lock.json")
    rules = unique(rows(E / "annotations/policy_registry.jsonl"), "rule_id")
    for f in OLD.iterdir():
        if f.is_file():
            check(sha(f) == sha(NEW / f.name), f.name)
    for k, h in lock["hashes"].items():
        check(sha(E / k) == h, k)
    facts = verify(rules)
    cases = unique(
        [q for s in SPLITS for q in rows(E / f"datasets/{s}/cases.jsonl")], "id"
    )
    boundaries = read(E / "reviews/similarity.json")["boundaries"]
    check(
        {r["id"] for r in boundaries} == {k for k, q in cases.items() if q["gap"]},
        "boundary audit",
    )
    for r in boundaries:
        check(
            cases[r["id"]]["gap"] == r["gap"]
            and not any(r["gap"] in rule["requirement"] for rule in rules.values()),
            r["id"],
        )
    # Verify every original regression reference in V1.
    for q in rows(REG):
        for name in q["relevant_doc_ids"]:
            check((OLD / f"{name}.md").is_file(), name)
    save(
        E / "reviews/contracts.json",
        dict(
            facts=facts,
            code_docs={k: sorted(s) for k, s in CODES.items()},
            review="review_pending",
        ),
    )
    print(len(facts), "rule checks", len(CODES), "codes", len(boundaries), "boundaries")


if __name__ == "__main__":
    main()
