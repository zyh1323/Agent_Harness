"""MCP 异常的稳定、可读表示。"""

from __future__ import annotations


def format_mcp_exception(exc: BaseException) -> str:
    """展开异常组并返回适合日志与模型阅读的根因摘要。"""
    leaves: list[str] = []
    visited: set[int] = set()

    def visit(current: BaseException) -> None:
        if id(current) in visited:
            return
        visited.add(id(current))
        if isinstance(current, BaseExceptionGroup):
            for child in current.exceptions:
                visit(child)
            return
        message = str(current).strip()
        exception_type = type(current)
        rendered = exception_type.__name__
        if exception_type.__module__ not in {"builtins", "__main__"}:
            rendered = f"{exception_type.__module__}.{rendered}"
        if message:
            rendered = f"{rendered}: {message}"
        if rendered not in leaves:
            leaves.append(rendered)
        cause = current.__cause__
        if cause is not None:
            visit(cause)

    visit(exc)
    return "；".join(leaves) or type(exc).__name__
