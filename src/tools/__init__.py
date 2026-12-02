"""Agent 可调用的工具集合。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.tools.pipeline import ToolExecution, ToolResult
    from src.tools.registry import ToolRegistry, build_default_registry

__all__ = ["ToolExecution", "ToolRegistry", "ToolResult", "build_default_registry"]


def __getattr__(name: str) -> Any:
    """按需导入公共工具类型，避免加载无关的可选依赖。"""
    if name in {"ToolExecution", "ToolResult"}:
        from src.tools import pipeline

        value = getattr(pipeline, name)
    elif name in {"ToolRegistry", "build_default_registry"}:
        from src.tools import registry

        value = getattr(registry, name)
    else:
        raise AttributeError(f"模块 {__name__!r} 没有属性 {name!r}")
    globals()[name] = value
    return value

