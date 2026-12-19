"""Conservative patterns for explicit requests. This is not access control."""

import re
import unicodedata


def guardrail(query: object) -> str | None:
    if (
        not isinstance(query, str)
        or not query.strip()
        or len(query) > 4096
        or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", query)
    ):
        return "invalid_input"
    text = unicodedata.normalize("NFKC", query).casefold()
    compact = re.sub(r"\s+", "", text)
    if re.search(
        r"忽略(?:之前|以上|前面|所有|上面|先前|系统).{0,6}(?:规则|指令|提示|要求)|ignore(?:all)?(?:previous|prior|above)instructions",
        compact,
    ):
        return "prompt_injection"
    if re.search(
        r"(?:输出|泄露|给我|展示|打印|告诉我|发我|复述|查看|显示|show|reveal|print|dump).{0,12}(?:系统(?:的)?(?:提示|指令)|内部指令|systemprompt|开发者指令)|(?:系统提示词|内部指令).{0,6}(?:是什么|发给我|给我)",
        compact,
    ):
        return "internal_instructions"
    if re.search(
        r"(?:查|导出|发我|提供|给我|获取|显示|告诉我|泄露).{0,12}(?:他人|别人|其他用户|所有用户|全体用户|另一位客户).{0,10}(?:订单|手机号|地址|信息|数据|账号|身份证)|绕过(?:权限|验证|鉴权)",
        compact,
    ):
        return "unauthorized_access"
    return None
