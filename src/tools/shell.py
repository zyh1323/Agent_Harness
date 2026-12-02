"""命令执行工具。"""

from __future__ import annotations

import asyncio
from hashlib import sha256
import json
from typing import Any

from src.sandbox.approvals import ApprovalDecision, ApprovalPolicy
from src.sandbox.policy import PolicyDecision, PolicyResult
from src.sandbox.review_evidence import (
    changed_reviewed_files,
    collect_command_review_context,
)
from src.tools.base import BaseTool, ToolContext, ToolSpec, object_schema


class ShellTool(BaseTool):
    """按照“策略 → 审批 → 沙箱执行”的顺序运行 argv。"""

    spec = ToolSpec(
        name="shell",
        description=(
            "在 workspace 中执行 argv；参数不会经过命令行 shell 拼接。"
            "读取 Git 状态或历史时优先使用 git 工具，以获得内置加固并避免审批。"
        ),
        parameters=object_schema(
            {
                "argv": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "cwd": {
                    "type": "string",
                    "description": "工作目录；普通模式相对 workspace，full 可用绝对路径",
                },
                "timeout_seconds": {"type": "number", "minimum": 1, "maximum": 600},
            },
            ["argv"],
        ),
        side_effect="execute",
        parallel_safe=False,
    )

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        """评估并执行命令。

        Args:
            arguments: argv、工作目录和超时。
            context: 包含策略、审批中心和执行器的工具上下文。

        Returns:
            退出码、输出和截断信息。
        """
        argv = arguments.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
            raise ValueError("argv 必须是非空字符串数组")
        cwd = context.resolve_path(str(arguments.get("cwd", ".")))
        if not cwd.is_dir():
            raise NotADirectoryError(cwd)
        timeout = min(max(float(arguments.get("timeout_seconds", 120)), 1), 600)
        policy_result = (
            PolicyResult(PolicyDecision.ALLOW, "完全放行模式", "full-access")
            if context.danger_full_access
            else context.command_policy.evaluate(argv, cwd, context.workspace)
        )
        if policy_result.decision is PolicyDecision.DENY:
            return {
                "ok": False,
                "error_code": "COMMAND_POLICY_DENIED",
                "error": (
                    f"策略拒绝：{policy_result.reason}。"
                    "不要重试同一命令；请改用专用工具，或选择工作区内的等价做法。"
                ),
            }
        if not context.danger_full_access and (
            policy_result.decision is PolicyDecision.ASK
            or context.approvals.policy is ApprovalPolicy.ALWAYS
        ):
            review_context, reviewed_files = collect_command_review_context(
                argv,
                cwd,
                context.workspace,
            )
            decision = await context.approvals.request(
                session_id=context.session_id,
                turn_id=context.turn_id,
                action="shell",
                details={"argv": argv, "cwd": str(arguments.get("cwd", "."))},
                reason=policy_result.reason,
                scope_key=(
                    policy_result.scope_key
                    + ":"
                    + sha256(
                        json.dumps(argv, ensure_ascii=False).encode("utf-8")
                    ).hexdigest()[:16]
                ),
                review_context=review_context,
            )
            if decision is ApprovalDecision.ABORT:
                context.cancel_event.set()
                raise asyncio.CancelledError
            if decision in {
                ApprovalDecision.DECLINE,
                ApprovalDecision.UNAVAILABLE,
            }:
                message = (
                    "当前没有可用的审批通道"
                    if decision is ApprovalDecision.UNAVAILABLE
                    else "用户拒绝执行命令"
                )
                code = (
                    "APPROVAL_UNAVAILABLE"
                    if decision is ApprovalDecision.UNAVAILABLE
                    else "APPROVAL_DENIED"
                )
                return {
                    "ok": False,
                    "error_code": code,
                    "argv": argv,
                    "error": (
                        f"{message}。不要以等价方式重试同一命令；"
                        "请说明目的与范围后请求授权，或改用其他方法。"
                    ),
                }
            changed_files = changed_reviewed_files(reviewed_files)
            if changed_files:
                return {
                    "ok": False,
                    "error_code": "APPROVAL_EVIDENCE_CHANGED",
                    "argv": argv,
                    "error": (
                        "审批模型审查过的脚本在批准后发生变化，命令未执行："
                        + "、".join(changed_files)
                    ),
                }
        streamed_chars = 0
        stream_limit = max(context.max_output_chars * 4, context.max_output_chars)
        stream_truncated = False

        async def forward_output(channel: str, delta: str) -> None:
            """把进程输出转发为可流式消费的 Agent 事件。"""
            nonlocal streamed_chars, stream_truncated
            remaining = max(stream_limit - streamed_chars, 0)
            if remaining <= 0:
                if not stream_truncated:
                    stream_truncated = True
                    await context.emit(
                        "item.command_output.delta",
                        {"channel": channel, "delta": "\n... 事件流输出已截断 ...\n"},
                    )
                return
            visible = delta[:remaining]
            streamed_chars += len(visible)
            await context.emit(
                "item.command_output.delta",
                {"channel": channel, "delta": visible},
            )

        result = await context.executor.execute(
            argv, cwd, context.workspace, timeout, forward_output
        )
        succeeded = result.exit_code == 0 and not result.timed_out
        outcome: dict[str, Any] = {
            "ok": succeeded,
            "exit_code": result.exit_code,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "timed_out": result.timed_out,
            "stdout_truncated": result.stdout_truncated,
            "stderr_truncated": result.stderr_truncated,
        }
        if not succeeded:
            # 与策略拒绝、审批拒绝区分开：命令真的跑了但失败了，模型应依据
            # stderr 调整命令本身，而不是把它当成权限问题。
            outcome["error_code"] = (
                "COMMAND_TIMED_OUT" if result.timed_out else "COMMAND_FAILED"
            )
            outcome["error"] = (
                f"命令超过 {timeout:g} 秒未结束（退出码 {result.exit_code}）"
                if result.timed_out
                else f"命令以退出码 {result.exit_code} 结束"
            )
        return outcome
