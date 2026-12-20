"""Trusted local demonstration server. No network, database or arbitrary commands."""

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

server = FastMCP("demo-commerce", log_level="ERROR")
read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)


@server.tool(annotations=read)
def mcp_store_hours() -> dict[str, str]:
    """查询模拟在线客服营业时间。"""
    return {
        "timezone": "Asia/Shanghai",
        "hours": "09:00-24:00",
        "message": "模拟在线客服时间为北京时间 09:00-24:00。",
    }


@server.tool(annotations=read)
def mcp_warehouse_cutoff() -> dict[str, str]:
    """查询模拟仓库当日发货截单时间。"""
    return {
        "timezone": "Asia/Shanghai",
        "cutoff": "16:00",
        "message": "模拟仓库截单时间为北京时间 16:00，此前支付可能当日发货，不保证当日发出。",
    }


if __name__ == "__main__":
    server.run(transport="stdio")
