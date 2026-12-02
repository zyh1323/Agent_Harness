"""使用官方 Python MCP SDK 管理服务器连接与工具发现。"""

from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

import httpx2
from mcp import Client
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import streamable_http_client

from src.mcp.config import McpConfig, McpServerConfig
from src.mcp.errors import format_mcp_exception
from src.mcp.tool import McpServerHealth, McpToolProxy


@dataclass(frozen=True, slots=True)
class ConnectedMcpServer:
    """保存一个已连接 MCP 服务器及其工具快照。"""

    config: McpServerConfig
    client: Client
    tools: tuple[Any, ...]
    health: McpServerHealth


class McpRuntime:
    """管理配置中的 MCP 连接、SDK 生命周期与工具注册。"""

    _MAX_TOOL_LIST_PAGES = 100

    def __init__(
        self,
        config: McpConfig,
        *,
        max_consecutive_failures: int = 3,
    ) -> None:
        """创建尚未连接的 MCP 运行时。

        Args:
            config: 已校验的项目级 MCP 配置。
            max_consecutive_failures: 服务器进入故障状态前允许的连续失败次数。
        """
        if max_consecutive_failures < 1:
            raise ValueError("MCP 连续失败上限必须大于 0")
        self.config = config
        self.max_consecutive_failures = max_consecutive_failures
        self._stack = AsyncExitStack()
        self._servers: list[ConnectedMcpServer] = []
        self.failures: dict[str, str] = dict(config.failures)
        self._config_failures = dict(config.failures)
        self._started = False
        self.shutdown_failures: list[str] = []

    async def start(self) -> None:
        """连接配置中声明的全部服务器并发现其完整工具列表。

        Raises:
            RuntimeError: 必需服务器连接失败。
        """
        if self._started:
            return
        self._started = True
        self.shutdown_failures.clear()
        self.failures = dict(self._config_failures)
        for server in self.config.servers:
            if not server.enabled:
                continue  # 显式禁用的服务器不连接、不发现工具，也不产生连接警告。
            server_stack = AsyncExitStack()
            try:
                client = await self._connect(server, server_stack)
                tools = await self._list_all_tools(client, server)
            except Exception as exc:
                await server_stack.aclose()
                self.failures[server.name] = format_mcp_exception(exc)
                if server.required:
                    await self.close()
                    raise RuntimeError(
                        f"必需 MCP 服务器 {server.name!r} 连接失败：{exc}"
                    ) from exc
            else:
                self._stack.push_async_callback(server_stack.aclose)
                self._servers.append(
                    ConnectedMcpServer(
                        server,
                        client,
                        tools,
                        McpServerHealth(
                            max_consecutive_failures=self.max_consecutive_failures
                        ),
                    )
                )

    async def close(self) -> None:
        """关闭全部 MCP 资源；远程清理失败只记录，不允许带崩 CLI。"""
        try:
            await self._stack.aclose()
        except Exception as exc:
            self.shutdown_failures.append(format_mcp_exception(exc))
        finally:
            self._stack = AsyncExitStack()
            self._servers.clear()
            self._started = False

    def register_tools(
        self,
        registry: Any,
        *,
        requires_approval: bool = True,
    ) -> list[str]:
        """把已发现 MCP 工具注册到一个 PyHarness 工具注册表。

        Args:
            registry: 接收工具代理的 PyHarness 工具注册表。
            requires_approval: 是否让全部 MCP 工具进入统一审批管线。

        Returns:
            注册后的模型可见工具名称列表。
        """
        names: list[str] = []
        for server in self._servers:
            for tool in server.tools:
                proxy = McpToolProxy(
                    server.config,
                    tool,
                    server.client,
                    requires_approval=requires_approval,
                    health=server.health,
                )
                registry.register(proxy)
                names.append(proxy.spec.name)
        return names

    async def _connect(
        self,
        server: McpServerConfig,
        stack: AsyncExitStack,
    ) -> Client:
        """根据配置创建并进入官方 SDK 客户端上下文。

        Args:
            server: 已校验的单个服务器配置。
            stack: 仅管理该服务器资源的异步退出栈。

        Returns:
            已完成协议初始化的官方 SDK 客户端。
        """
        if server.transport == "stdio":
            target: Any = StdioServerParameters(
                command=server.command or "",
                args=list(server.args),
                env=server.expanded_env() or None,
                cwd=server.cwd,
            )
        elif server.transport == "sse":
            target = sse_client(
                url=server.url or "",
                headers=server.expanded_headers() or None,
                timeout=server.timeout_seconds,
                sse_read_timeout=server.read_timeout_seconds,
            )
        else:
            http_client = await stack.enter_async_context(
                httpx2.AsyncClient(
                    headers=server.expanded_headers(),
                    timeout=httpx2.Timeout(
                        server.timeout_seconds,
                        read=server.read_timeout_seconds,
                    ),
                )
            )
            target = streamable_http_client(
                url=server.url or "",
                http_client=http_client,
            )
        client = Client(target, read_timeout_seconds=server.read_timeout_seconds)
        return await stack.enter_async_context(client)

    @staticmethod
    async def _list_all_tools(
        client: Client,
        server: McpServerConfig,
    ) -> tuple[Any, ...]:
        """遍历官方 SDK 的分页接口并返回服务器公开的全部工具。"""
        tools: list[Any] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _ in range(McpRuntime._MAX_TOOL_LIST_PAGES):
            page = await client.list_tools(cursor=cursor)
            tools.extend(page.tools)
            cursor = page.next_cursor
            if not cursor:
                return tuple(tools)
            if cursor in seen_cursors:
                raise RuntimeError(
                    f"MCP 服务器 {server.name!r} 返回了重复分页游标"
                )
            seen_cursors.add(cursor)
        raise RuntimeError(
            f"MCP 服务器 {server.name!r} 的工具列表超过 "
            f"{McpRuntime._MAX_TOOL_LIST_PAGES} 页，已停止继续读取"
        )
