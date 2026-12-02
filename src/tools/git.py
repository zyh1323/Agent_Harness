"""受限的只读 Git 工具。"""

from __future__ import annotations

from typing import Any

from src.tools.base import BaseTool, ToolContext, ToolSpec, object_schema
from src.sandbox.policy import CommandPolicy


class GitTool(BaseTool):
    """只暴露 status、diff、log 和 show 四类只读操作。"""

    _ALLOWED = {"status", "diff", "log", "show"}
    spec = ToolSpec(
        name="git",
        description=(
            "通过内置安全参数免审批执行只读 Git 操作："
            "status、diff、log 或 show。"
        ),
        parameters=object_schema(
            {
                "operation": {"type": "string", "enum": sorted(_ALLOWED)},
                "args": {"type": "array", "items": {"type": "string"}},
            },
            ["operation"],
        ),
        parallel_safe=False,
    )

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        """执行白名单内的 Git 子命令。

        Args:
            arguments: 操作名及附加参数。
            context: 工具上下文。

        Returns:
            Git 退出码和输出。
        """
        operation = str(arguments["operation"])
        if operation not in self._ALLOWED:
            raise ValueError(f"不允许的 Git 操作：{operation}")
        extra_args = arguments.get("args", [])
        if not isinstance(extra_args, list) or not all(isinstance(item, str) for item in extra_args):
            raise ValueError("args 必须是字符串数组")
        if not CommandPolicy.git_args_are_read_only(operation, extra_args):
            raise ValueError("Git 参数不满足只读策略")
        repository_guards = [
            "-c", "core.fsmonitor=false",
            "-c", "diff.external=",
            "-c", "log.showSignature=false",
        ]
        safety_args = ["--no-ext-diff", "--no-textconv"] if operation in {
            "diff", "log", "show"
        } else []
        result = await context.executor.execute(
            [
                "git",
                "--no-optional-locks",
                *repository_guards,
                operation,
                *safety_args,
                *extra_args,
            ],
            context.workspace,
            context.workspace,
            context.tool_timeout_seconds,
        )
        return {
            "ok": result.exit_code == 0,
            "exit_code": result.exit_code,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "stdout_truncated": result.stdout_truncated,
            "stderr_truncated": result.stderr_truncated,
        }
