"""读取并校验项目级 MCP 服务器配置。"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any, Literal


McpTransport = Literal["stdio", "streamable-http", "sse"]
_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SERVER_FIELDS = {
    "transport",
    "type",
    "enabled",
    "required",
    "command",
    "args",
    "env",
    "cwd",
    "url",
    "headers",
    "timeoutSeconds",
    "timeout_seconds",
    "readTimeoutSeconds",
    "read_timeout_seconds",
}


def _string_mapping(value: object, field_name: str) -> dict[str, str]:
    """把 JSON 对象校验为字符串映射。

    Args:
        value: 待校验的 JSON 值。
        field_name: 用于错误消息的字段名称。

    Returns:
        规范化后的字符串映射。

    Raises:
        ValueError: 字段不是字符串映射。
    """
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(
        isinstance(key, str) and isinstance(item, str)
        for key, item in value.items()
    ):
        raise ValueError(f"{field_name} 必须是字符串到字符串的对象")
    return dict(value)


def _string_tuple(value: object, field_name: str) -> tuple[str, ...]:
    """把 JSON 数组校验为字符串元组。

    Args:
        value: 待校验的 JSON 值。
        field_name: 用于错误消息的字段名称。

    Returns:
        规范化后的字符串元组。

    Raises:
        ValueError: 字段不是字符串数组。
    """
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field_name} 必须是字符串数组")
    return tuple(value)


def _boolean(value: object, field_name: str, default: bool) -> bool:
    """校验可选布尔配置字段。

    Args:
        value: 待校验的 JSON 值。
        field_name: 用于错误消息的字段名称。
        default: 字段缺失时采用的默认值。

    Returns:
        校验后的布尔值。

    Raises:
        ValueError: 字段不是布尔值。
    """
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} 必须是布尔值")
    return value


def expand_environment(value: str) -> str:
    """展开配置字符串中的 ``${变量名}`` 环境变量引用。

    Args:
        value: 可能包含环境变量引用的字符串。

    Returns:
        完成展开的字符串。

    Raises:
        ValueError: 引用的环境变量不存在。
    """
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in os.environ:
            raise ValueError(f"MCP 配置引用了未设置的环境变量：{name}")
        return os.environ[name]

    return _ENV_REFERENCE.sub(replace, value)


@dataclass(frozen=True, slots=True)
class McpServerConfig:
    """只保存一个 MCP 服务器的连接与生命周期配置。"""

    name: str
    transport: McpTransport
    enabled: bool = True
    required: bool = False
    command: str | None = None
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    cwd: Path | None = None
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    timeout_seconds: float = 30.0
    read_timeout_seconds: float = 300.0

    def expanded_env(self) -> dict[str, str]:
        """返回已展开环境变量引用的 stdio 子进程环境。"""
        return {key: expand_environment(value) for key, value in self.env.items()}

    def expanded_headers(self) -> dict[str, str]:
        """返回已展开环境变量引用的 HTTP 请求头。"""
        return {
            key: expand_environment(value) for key, value in self.headers.items()
        }

    @classmethod
    def from_mapping(
        cls,
        name: str,
        raw: object,
        base_dir: Path,
    ) -> "McpServerConfig":
        """从一个 JSON 服务器对象构造配置。

        Args:
            name: 服务器公开名称。
            raw: JSON 中的服务器配置对象。
            base_dir: 解析相对工作目录的配置文件目录。

        Returns:
            已校验的服务器配置。

        Raises:
            ValueError: 配置字段缺失或类型错误。
        """
        if not isinstance(raw, dict):
            raise ValueError(f"MCP 服务器 {name!r} 的配置必须是对象")
        if not name.strip():
            raise ValueError("MCP 服务器名称不能为空")
        unknown_fields = sorted(set(raw) - _SERVER_FIELDS)
        if unknown_fields:
            rendered = "、".join(unknown_fields)
            raise ValueError(
                f"MCP 服务器 {name!r} 包含非连接字段：{rendered}；"
                "审批、并发和工具过滤必须由统一工具系统配置"
            )
        transport_value = raw.get("transport", raw.get("type"))
        if transport_value is not None and not isinstance(transport_value, str):
            raise ValueError(f"MCP 服务器 {name!r} 的 transport 必须是字符串")
        if transport_value in {"http", "streamable_http"}:
            transport_value = "streamable-http"
        if transport_value is None:
            transport_value = "stdio" if raw.get("command") else "streamable-http"
        if transport_value not in {"stdio", "streamable-http", "sse"}:
            raise ValueError(f"MCP 服务器 {name!r} 的 transport 无效：{transport_value!r}")

        command = raw.get("command")
        url = raw.get("url")
        if (
            transport_value == "stdio"
            and (not isinstance(command, str) or not command.strip())
        ):
            raise ValueError(f"stdio MCP 服务器 {name!r} 缺少 command")
        if (
            transport_value != "stdio"
            and (not isinstance(url, str) or not url.strip())
        ):
            raise ValueError(f"网络 MCP 服务器 {name!r} 缺少 url")

        cwd_value = raw.get("cwd")
        if cwd_value is not None and not isinstance(cwd_value, str):
            raise ValueError(f"MCP 服务器 {name!r} 的 cwd 必须是字符串")
        cwd = None
        if cwd_value:
            candidate = Path(cwd_value).expanduser()
            cwd = (
                (base_dir / candidate).resolve()
                if not candidate.is_absolute()
                else candidate.resolve()
            )

        timeout = raw.get("timeoutSeconds", raw.get("timeout_seconds", 30.0))
        read_timeout = raw.get(
            "readTimeoutSeconds",
            raw.get("read_timeout_seconds", 300.0),
        )
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError(f"MCP 服务器 {name!r} 的 timeoutSeconds 必须为正数")
        if not isinstance(read_timeout, (int, float)) or read_timeout <= 0:
            raise ValueError(f"MCP 服务器 {name!r} 的 readTimeoutSeconds 必须为正数")
        return cls(
            name=name,
            transport=transport_value,
            enabled=_boolean(raw.get("enabled"), f"{name}.enabled", True),
            required=_boolean(raw.get("required"), f"{name}.required", False),
            command=command if isinstance(command, str) else None,
            args=_string_tuple(raw.get("args"), f"{name}.args"),
            env=_string_mapping(raw.get("env"), f"{name}.env"),
            cwd=cwd,
            url=url if isinstance(url, str) else None,
            headers=_string_mapping(raw.get("headers"), f"{name}.headers"),
            timeout_seconds=float(timeout),
            read_timeout_seconds=float(read_timeout),
        )


@dataclass(frozen=True, slots=True)
class McpConfig:
    """保存项目级 MCP 服务器配置集合。"""

    path: Path
    servers: tuple[McpServerConfig, ...] = ()
    failures: tuple[tuple[str, str], ...] = ()

    @classmethod
    def load(cls, path: Path) -> "McpConfig":
        """读取 MCP JSON 配置。

        Args:
            path: MCP 配置文件路径。

        Returns:
            已校验的 MCP 配置；文件不存在时返回空配置。

        Raises:
            ValueError: JSON 格式或服务器配置无效。
        """
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            return cls(path=resolved)
        try:
            payload: Any = json.loads(resolved.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"MCP 配置不是有效 JSON：{exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("MCP 配置根节点必须是对象")
        raw_servers = payload.get("mcpServers", payload.get("mcp_servers", {}))
        if not isinstance(raw_servers, dict):
            raise ValueError("mcpServers 必须是对象")
        servers: list[McpServerConfig] = []
        failures: list[tuple[str, str]] = []
        for name, raw in raw_servers.items():
            if not isinstance(name, str):
                failures.append((str(name), "服务器名称必须是字符串"))
                continue
            try:
                servers.append(
                    McpServerConfig.from_mapping(name, raw, resolved.parent)
                )
            except (TypeError, ValueError) as exc:
                if isinstance(raw, dict) and raw.get("required") is True:
                    raise ValueError(
                        f"必需 MCP 服务器 {name!r} 配置无效：{exc}"
                    ) from exc
                failures.append((name, str(exc)))
        return cls(
            path=resolved,
            servers=tuple(servers),
            failures=tuple(failures),
        )
