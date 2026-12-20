from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter
from typing import Any, Awaitable, Callable
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..repositories.store import Conflict


class ToolRisk(StrEnum):
    READ = "read"
    WRITE = "write"
    DESTRUCTIVE = "destructive"
    EXTERNAL = "external"


@dataclass(frozen=True)
class ToolContext:
    user_id: str
    session_id: str
    trace_id: str
    confirmed_action_id: str | None = None
    idempotency_key: str | None = None


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class OrderInput(Input):
    order_id: str = Field(pattern=r"^ORD[0-9]{4,16}$")


class ApplicationInput(OrderInput):
    reason: str = Field(min_length=1, max_length=200)


class SkuInput(Input):
    sku: str = Field(pattern=r"^SKU-[A-Z0-9-]{1,48}$")


class QueryInput(Input):
    query: str = Field(min_length=1, max_length=4096)


class CouponInput(Input):
    code: str = Field(pattern="^(NEW10|SHIP0)$")


class ToolResult(BaseModel):
    result_id: str = Field(default_factory=lambda: "res_" + uuid4().hex)
    tool_name: str
    risk: ToolRisk
    success: bool
    status: str
    output: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    step_id: int = 0
    fallback_from: str | None = None
    source: str = "local"
    ms: float = 0
    permission: str = "allowed"
    written: bool = False
    replayed: bool = False


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[Input]
    handler: Callable[..., Awaitable[dict]] | None = None
    risk: ToolRisk = ToolRisk.READ
    source: str = "local"
    schema: dict | None = None

    @property
    def write(self):
        return self.risk in {ToolRisk.WRITE, ToolRisk.DESTRUCTIVE}

    def definition(self):
        return dict(
            name=self.name,
            description=self.description,
            risk=self.risk.value,
            parameters=self.schema or self.input_model.model_json_schema(),
        )

    async def execute(self, ctx, args):
        if self.write or not self.handler:
            raise Conflict("confirmation_required")
        return await self.handler(ctx, args)

    async def run(self, ctx, arguments):
        start = perf_counter()
        result = ToolResult(
            tool_name=self.name,
            risk=self.risk,
            source=self.source,
            success=False,
            status="failed",
        )
        try:
            args = self.input_model.model_validate(arguments)
            result.output = await self.execute(ctx, args)
            result.success = True
            result.status = "simulated" if self.risk == ToolRisk.EXTERNAL else "read"
        except ValidationError:
            result.error_code = "invalid_arguments"
        except Conflict as e:
            result.error_code = (
                "order_unavailable" if str(e) in {"absent", "forbidden"} else str(e)
            )
        except TimeoutError:
            result.error_code = "timeout"
        except Exception:
            result.error_code = "tool_error"
        if result.error_code in (
            "confirmation_required",
            "order_unavailable",
            "invalid_arguments",
        ):
            result.permission = "denied"
        result.ms = (perf_counter() - start) * 1000
        return result


class ToolRegistry:
    def __init__(self):
        self._tools = {}

    def register(self, tool):
        if tool.name in self._tools:
            raise ValueError("工具名称冲突 " + tool.name)
        self._tools[tool.name] = tool

    def get(self, name):
        return self._tools[name]

    def names(self):
        return set(self._tools)

    def definitions(self, allowed):
        return [self.get(n).definition() for n in sorted(self.names() & set(allowed))]


WRITES = {
    "cancel_order": ("取消订单", ToolRisk.DESTRUCTIVE, OrderInput),
    "create_refund_request": ("申请退款", ToolRisk.DESTRUCTIVE, ApplicationInput),
    "create_return_request": ("申请退货", ToolRisk.WRITE, ApplicationInput),
}
