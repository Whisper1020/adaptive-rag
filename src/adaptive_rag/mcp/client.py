"""Only the two fixed, parameterless, local read tools are eligible."""

import asyncio
import sys
from contextlib import AsyncExitStack, asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from ..repositories.store import Conflict
from ..tools.base import Input, Tool, ToolRisk

MCP_NAMES = {"mcp_store_hours", "mcp_warehouse_cutoff"}


class MCPToolProxy(Tool):
    def __init__(self, session, definition, timeout):
        self.session = session
        name = definition.name
        if (
            name not in MCP_NAMES
            or not definition.annotations
            or definition.annotations.readOnlyHint is not True
            or definition.inputSchema.get("properties")
            or definition.inputSchema.get("type") != "object"
        ):
            raise ValueError("不支持的 MCP 工具定义")

        async def invoke(ctx, args):
            async with asyncio.timeout(timeout):
                reply = await session.call_tool(name, {})
            if reply.isError or not isinstance(reply.structuredContent, dict):
                raise Conflict("mcp_error")
            data = reply.structuredContent
            if not isinstance(data.get("message"), str):
                raise Conflict("mcp_invalid_result")
            return data

        super().__init__(
            name,
            definition.description or name,
            Input,
            invoke,
            ToolRisk.EXTERNAL,
            "mcp",
            definition.inputSchema,
        )


@asynccontextmanager
async def local_tools(registry, enabled, timeout=15):
    if not enabled:
        yield "disabled"
        return
    params = StdioServerParameters(
        command=sys.executable,
        args=["-s", "-X", "utf8", "-m", "adaptive_rag.mcp.server"],
    )
    stack = AsyncExitStack()
    try:
        streams = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(*streams))
        async with asyncio.timeout(timeout):
            await session.initialize()
            definitions = (await session.list_tools()).tools
        proxies = [
            MCPToolProxy(session, d, timeout)
            for d in definitions
            if d.name in MCP_NAMES
        ]
        if (
            {p.name for p in proxies} != MCP_NAMES
            or len(proxies) != 2
            or registry.names() & MCP_NAMES
        ):
            raise ValueError("MCP 工具冲突或缺失")
        for proxy in proxies:
            registry.register(proxy)
    except BaseException as err:
        await stack.aclose()
        if not isinstance(err, Exception):
            raise
        yield "unavailable:" + type(err).__name__
        return
    try:
        yield "ready"
    finally:
        await stack.aclose()
