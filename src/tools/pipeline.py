"""工具执行管线使用的稳定领域对象。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.tools.base import ToolContext, ToolSpec


@dataclass(frozen=True, slots=True)
class ToolExecution:
    """一次已经解析、准备进入策略管线的工具调用。"""

    call_id: str
    name: str
    arguments: dict[str, Any]
    spec: ToolSpec


@dataclass(frozen=True, slots=True)
class ToolResult:
    """区分程序值、模型内容和诊断元数据的工具结果。"""

    ok: bool
    value: Any = None
    model_content: Any = None
    error_code: str | None = None
    error_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_value(cls, value: Any) -> "ToolResult":
        """把旧工具返回值适配成标准结果。

        Args:
            value: 工具原始返回值。

        Returns:
            保持原有模型可见内容的标准结果。
        """
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            ok = bool(value.get("ok", not bool(value.get("error"))))
            raw_error = value.get("error")
            error_message = (
                str(raw_error) if raw_error is not None and raw_error != "" else None
            )
            content = dict(value)
            error_code = None if ok else str(
                value.get("error_code") or value.get("code") or "TOOL_REPORTED_ERROR"
            )
            if error_code is not None:
                content.setdefault("error_code", error_code)
            return cls(
                ok=ok,
                value=value,
                model_content=content,
                error_code=error_code,
                error_message=error_message,
            )
        return cls(ok=True, value=value, model_content=value)

    @classmethod
    def failure(
        cls,
        code: str,
        message: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> "ToolResult":
        """构造模型可理解的标准失败结果。

        Args:
            code: 稳定的机器可读错误码。
            message: 面向模型和人的错误说明。
            metadata: 不直接参与错误文本的诊断元数据。

        Returns:
            标准失败结果。
        """
        content = {"ok": False, "error_code": code, "error": message}
        return cls(
            ok=False,
            value=None,
            model_content=content,
            error_code=code,
            error_message=message,
            metadata=dict(metadata or {}),
        )

    def with_model_content(
        self,
        content: Any,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> "ToolResult":
        """替换模型投影，同时保留完整程序值。

        Args:
            content: 新的模型可见内容。
            metadata: 要合并的诊断元数据。

        Returns:
            新的不可变结果。
        """
        merged = {**self.metadata, **(metadata or {})}
        return ToolResult(
            ok=self.ok,
            value=self.value,
            model_content=content,
            error_code=self.error_code,
            error_message=self.error_message,
            metadata=merged,
        )

    def event_payload(self) -> dict[str, Any]:
        """返回不会重复携带完整大结果的事件投影。

        Returns:
            适合 JSONL 事件日志的字典。
        """
        return {
            "ok": self.ok,
            "content": self.model_content,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "metadata": deepcopy(self.metadata),
        }


ToolGuard = Callable[
    [ToolExecution, "ToolContext"],
    Awaitable[str | None],
]
ToolNext = Callable[[ToolExecution, "ToolContext"], Awaitable[ToolResult]]
ToolMiddleware = Callable[
    [ToolExecution, "ToolContext", ToolNext],
    Awaitable[ToolResult],
]
ToolObserver = Callable[
    [ToolExecution, ToolResult, "ToolContext"],
    Awaitable[None],
]

