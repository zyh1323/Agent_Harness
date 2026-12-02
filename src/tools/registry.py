"""工具注册、schema 暴露与并发调度。"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from src.context.truncate import truncate_text
from src.model.responses import ToolCall
from src.sandbox.approvals import ApprovalDecision, ApprovalPolicy
from src.tools.base import BaseTool, ToolContext
from src.tools.pipeline import (
    ToolExecution,
    ToolGuard,
    ToolMiddleware,
    ToolNext,
    ToolObserver,
    ToolResult,
)


@dataclass(frozen=True, slots=True)
class ToolView:
    """一次模型步骤冻结的工具暴露视图。"""

    schemas: tuple[dict[str, Any], ...]
    names: frozenset[str]


class AsyncReadWriteLock:
    """写优先的异步读写锁，防止副作用调用与读取重叠。"""

    def __init__(self) -> None:
        """初始化空闲锁状态。"""
        self._condition = asyncio.Condition()
        self._readers = 0
        self._writer = False
        self._waiting_writers = 0

    @asynccontextmanager
    async def read(self) -> AsyncIterator[None]:
        """允许多个只读调用重叠。"""
        async with self._condition:
            await self._condition.wait_for(
                lambda: not self._writer and self._waiting_writers == 0
            )
            self._readers += 1
        try:
            yield
        finally:
            async with self._condition:
                self._readers -= 1
                self._condition.notify_all()

    @asynccontextmanager
    async def write(self) -> AsyncIterator[None]:
        """让一个副作用或非并发安全调用独占执行。"""
        async with self._condition:
            self._waiting_writers += 1
            try:
                await self._condition.wait_for(
                    lambda: not self._writer and self._readers == 0
                )
                self._writer = True
            finally:
                self._waiting_writers -= 1
        try:
            yield
        finally:
            async with self._condition:
                self._writer = False
                self._condition.notify_all()


class ToolRegistry:
    """保存工具，并通过验证、策略、中间件和观察器执行调用。"""

    def __init__(self, execution_lock: AsyncReadWriteLock | None = None) -> None:
        """创建空注册表和空执行管线。"""
        self._tools: dict[str, BaseTool] = {}
        self._validators: dict[str, Draft202012Validator] = {}
        self._guards: list[ToolGuard] = []
        self._middlewares: list[ToolMiddleware] = []
        self._observers: list[ToolObserver] = []
        self._execution_lock = execution_lock or AsyncReadWriteLock()

    def register(self, tool: BaseTool) -> None:
        """注册工具并预编译参数校验器。

        Args:
            tool: 要注册的工具实例。

        Raises:
            ValueError: 工具名称冲突或参数 schema 非法时抛出。
        """
        if tool.spec.name in self._tools:
            raise ValueError(f"工具名称冲突：{tool.spec.name}")
        try:
            Draft202012Validator.check_schema(tool.spec.parameters)
        except SchemaError as exc:
            raise ValueError(
                f"工具 {tool.spec.name} 的参数 schema 非法：{exc.message}"
            ) from exc
        self._tools[tool.spec.name] = tool
        self._validators[tool.spec.name] = Draft202012Validator(tool.spec.parameters)

    def add_guard(self, guard: ToolGuard) -> None:
        """注册只能拒绝、不能扩大权限的单调 guard。

        Args:
            guard: 返回拒绝原因或 ``None`` 的异步函数。
        """
        self._guards.append(guard)

    def add_middleware(self, middleware: ToolMiddleware) -> None:
        """注册包裹工具分发阶段的异步中间件。

        Args:
            middleware: 可实现指标、重试或跟踪的 around middleware。
        """
        self._middlewares.append(middleware)

    def add_observer(self, observer: ToolObserver) -> None:
        """注册只观察最终不可变结果的异步回调。

        Args:
            observer: 最终结果观察器。
        """
        self._observers.append(observer)

    def model_schemas(self) -> list[dict[str, Any]]:
        """返回全部模型可见工具定义。

        Returns:
            保持注册顺序的工具 schema。
        """
        return [
            tool.spec.to_model_schema()
            for tool in self._tools.values()
            if tool.spec.model_visible
        ]

    def capture_model_view(self) -> ToolView:
        """冻结一个步骤中组装请求与派发共用的工具视图。"""
        schemas = tuple(self.model_schemas())
        return ToolView(
            schemas=schemas,
            names=frozenset(str(schema["name"]) for schema in schemas),
        )

    def is_parallel_safe(self, name: str) -> bool:
        """判断工具是否允许与同组调用并发。

        Args:
            name: 工具名称。

        Returns:
            工具存在且声明并发安全时返回 ``True``。
        """
        tool = self._tools.get(name)
        return bool(tool and tool.spec.parallel_safe)

    async def execute(
        self,
        call: ToolCall,
        context: ToolContext,
        *,
        allowed_tools: frozenset[str] | None = None,
    ) -> ToolResult:
        """通过完整管线执行一次工具调用。

        Args:
            call: 模型工具调用。
            context: 工具执行上下文。

        Returns:
            区分完整值和模型投影的标准结果。
        """
        if call.parse_error:
            result = ToolResult.failure("INVALID_ARGUMENTS", call.parse_error)
            await context.emit(
                "tool.started",
                {"call_id": call.call_id, "name": call.name, "arguments": call.arguments},
            )
            await context.emit(
                "tool.completed",
                {
                    "call_id": call.call_id,
                    "name": call.name,
                    "result": result.event_payload(),
                },
            )
            return result
        tool = self._tools.get(call.name)
        if allowed_tools is not None and call.name not in allowed_tools:
            tool = None
        if tool is None:
            result = ToolResult.failure("UNKNOWN_TOOL", f"未知工具：{call.name}")
            await context.emit(
                "tool.started",
                {"call_id": call.call_id, "name": call.name, "arguments": call.arguments},
            )
            await context.emit(
                "tool.completed",
                {
                    "call_id": call.call_id,
                    "name": call.name,
                    "result": result.event_payload(),
                },
            )
            return result
        execution = ToolExecution(call.call_id, call.name, dict(call.arguments), tool.spec)
        await context.emit(
            "tool.started",
            {"call_id": call.call_id, "name": call.name, "arguments": call.arguments},
        )
        try:
            result = await self._prepare_and_dispatch(execution, tool, context)
            result = await self._retain_large_result(execution, result, context)
        except asyncio.CancelledError:
            await context.emit(
                "tool.aborted",
                {"call_id": call.call_id, "name": call.name},
            )
            raise
        except Exception as exc:
            result = ToolResult.failure(
                "TOOL_PIPELINE_ERROR",
                f"{type(exc).__name__}: {exc}",
            )
        for observer in self._observers:
            try:
                await observer(execution, result, context)
            except Exception as exc:
                await context.emit(
                    "tool.observer_failed",
                    {
                        "call_id": call.call_id,
                        "name": call.name,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
        await context.emit(
            "tool.completed",
            {
                "call_id": call.call_id,
                "name": call.name,
                "result": result.event_payload(),
            },
        )
        return result

    async def _prepare_and_dispatch(
        self,
        execution: ToolExecution,
        tool: BaseTool,
        context: ToolContext,
    ) -> ToolResult:
        """完成参数、审批、guard、checkpoint 和实际分发。"""
        try:
            self._validators[execution.name].validate(execution.arguments)
        except ValidationError as exc:
            location = ".".join(str(part) for part in exc.absolute_path) or "<root>"
            return ToolResult.failure(
                "INVALID_ARGUMENTS",
                f"工具参数不符合 schema：{location}: {exc.message}",
            )
        if context.cancel_event.is_set():
            raise asyncio.CancelledError
        for guard in self._guards:
            reason = await guard(execution, context)
            if reason:
                return ToolResult.failure("GUARD_DENIED", reason)
        must_approve = not context.danger_full_access and (
            tool.spec.requires_approval
            or (
                context.approvals.policy is ApprovalPolicy.ALWAYS
                and tool.spec.side_effect not in {"read", "execute"}
            )
        )
        if must_approve:
            scope_digest = sha256(
                json.dumps(
                    execution.arguments,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                ).encode("utf-8")
            ).hexdigest()[:16]
            decision = await context.approvals.request(
                session_id=context.session_id,
                turn_id=context.turn_id,
                action=execution.name,
                details=execution.arguments,
                reason=f"{tool.spec.side_effect} 工具需要授权",
                scope_key=f"tool:{execution.name}:{scope_digest}",
            )
            if decision is ApprovalDecision.ABORT:
                context.cancel_event.set()
                raise asyncio.CancelledError
            if decision in {
                ApprovalDecision.DECLINE,
                ApprovalDecision.UNAVAILABLE,
            }:
                code = (
                    "APPROVAL_UNAVAILABLE"
                    if decision is ApprovalDecision.UNAVAILABLE
                    else "APPROVAL_DECLINED"
                )
                message = (
                    "当前没有可用的审批通道"
                    if decision is ApprovalDecision.UNAVAILABLE
                    else "用户拒绝执行"
                )
                return ToolResult.failure(code, message)
        if tool.spec.side_effect != "read" and context.session is not None:
            await asyncio.to_thread(
                context.session.checkpoint,
                {
                    "call_id": execution.call_id,
                    "name": execution.name,
                    "arguments": execution.arguments,
                    "side_effect": tool.spec.side_effect,
                },
            )
            await context.emit(
                "tool.checkpointed",
                {
                    "call_id": execution.call_id,
                    "name": execution.name,
                    "side_effect": tool.spec.side_effect,
                },
            )

        async def invoke(
            current: ToolExecution,
            current_context: ToolContext,
        ) -> ToolResult:
            """执行工具体并应用统一超时。"""
            timeout = current.spec.timeout_seconds or current_context.tool_timeout_seconds
            operation = asyncio.create_task(
                tool.run(current.arguments, current_context)
            )
            try:
                async with asyncio.timeout(timeout):
                    raw = await asyncio.shield(operation)
                return ToolResult.from_value(raw)
            except TimeoutError:
                if current.spec.side_effect == "write":
                    # asyncio 取消无法停止 ``to_thread`` 中已经开始的文件写入。
                    # 若在这里返回超时并释放写锁，后台线程仍可能继续改文件，
                    # 模型重试后就会出现两个写者。因此写类工具一旦开始，必须
                    # 等到真实结果确定后再释放锁；超时只作为诊断元数据保留。
                    result = ToolResult.from_value(await operation)
                    return result.with_model_content(
                        result.model_content,
                        metadata={"completed_after_timeout_seconds": timeout},
                    )
                operation.cancel()
                await asyncio.gather(operation, return_exceptions=True)
                return ToolResult.failure(
                    "TOOL_TIMEOUT",
                    f"工具执行超过 {timeout:g} 秒限制",
                    metadata={"timeout_seconds": timeout},
                )
            except asyncio.CancelledError:
                if current.spec.side_effect == "write":
                    # 先收敛已经启动的写操作，再传播取消；不能让后台写越过锁。
                    try:
                        await asyncio.shield(operation)
                    except Exception:
                        pass
                else:
                    operation.cancel()
                    await asyncio.gather(operation, return_exceptions=True)
                raise
            except Exception as exc:
                return ToolResult.failure(
                    "TOOL_EXECUTION_ERROR",
                    f"{type(exc).__name__}: {exc}",
                )

        next_call: ToolNext = invoke
        for middleware in reversed(self._middlewares):
            downstream = next_call

            async def wrapped(
                current: ToolExecution,
                current_context: ToolContext,
                *,
                layer: ToolMiddleware = middleware,
                following: ToolNext = downstream,
            ) -> ToolResult:
                """把一个中间件闭包接入调用链。"""
                return await layer(current, current_context, following)

            next_call = wrapped
        if tool.spec.parallel_safe and tool.spec.side_effect == "read":
            async with self._execution_lock.read():
                return await next_call(execution, context)
        if not tool.spec.uses_execution_lock:
            # 等待子 Agent 或用户输入的阻塞式控制工具不能占着全局工具锁：
            # 根 Agent 与子 Agent 共用同一把锁，持锁等待会让子 Agent 的
            # 每次工具调用都被挡到父级超时为止。上游把这类调用当成不占
            # 用并发预算的屏障，此处等价地让它不进入锁区间。
            return await next_call(execution, context)
        async with self._execution_lock.write():
            return await next_call(execution, context)

    async def _retain_large_result(
        self,
        execution: ToolExecution,
        result: ToolResult,
        context: ToolContext,
    ) -> ToolResult:
        """保存完整大结果，并仅向模型暴露有界预览。"""
        serialized = json.dumps(
            result.model_content,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        if len(serialized) <= context.max_output_chars:
            return result
        # read_file 自己用行窗口和字节预算控制输出。这里必须原样保留该窗口：
        # 再次截断既会破坏模型刚请求的内容，也可能形成 read → spill → read 循环。
        if execution.name == "read_file":
            return result
        digest = sha256(
            f"{context.session_id}:{context.turn_id}:{execution.call_id}".encode()
        ).hexdigest()[:24]
        relative = Path(".pyharness") / "artifacts" / "tool-results" / f"{digest}.json"
        target = context.workspace / relative
        try:
            await asyncio.to_thread(self._write_artifact, target, serialized)
        except Exception as exc:
            # spill 是保留大结果的辅助步骤，不得把已经成功、甚至已经产生
            # 外部副作用的工具改写为失败，否则模型可能重复执行该副作用。
            return result.with_model_content(
                result.model_content,
                metadata={"artifact_error": f"{type(exc).__name__}: {exc}"},
            )
        preview, _ = truncate_text(
            serialized,
            context.max_output_chars,
            preserve_tail=context.max_output_chars // 2,
        )
        scalar_fields: dict[str, Any] = {}
        if isinstance(result.model_content, dict):
            scalar_fields = {
                key: value
                for key, value in result.model_content.items()
                if value is None or isinstance(value, (bool, int, float))
            }
        model_content = {
            **scalar_fields,
            "ok": result.ok,
            "error_code": result.error_code,
            "error": result.error_message,
            "truncated": True,
            "original_characters": len(serialized),
            "original_bytes": len(serialized.encode("utf-8")),
            "artifact": relative.as_posix(),
            "preview": preview,
            "hint": (
                "完整工具结果已保存到 artifact；可使用 read_file 的 "
                "start_line/start_character/max_lines 分页读取，或使用 search 定位内容。"
            ),
        }
        return result.with_model_content(
            model_content,
            metadata={
                "artifact": relative.as_posix(),
                "original_characters": len(serialized),
                "original_bytes": len(serialized.encode("utf-8")),
            },
        )

    @staticmethod
    def _write_artifact(path: Path, content: str) -> None:
        """通过同目录原子替换写入完整工具结果。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)


def build_default_registry(
    *,
    approve_writes: bool = False,
    include_skills: bool = False,
    include_multi_agent: bool = False,
    include_ask_user: bool = True,
    execution_lock: AsyncReadWriteLock | None = None,
) -> ToolRegistry:
    """创建内置工具注册表。

    Args:
        approve_writes: 文件写入是否需要人工审批。

    Returns:
        已注册全部内置工具的注册表。
    """
    from src.tools.apply_patch import ApplyPatchTool
    from src.tools.ask_user import AskUserTool
    from src.tools.git import GitTool
    from src.tools.plan import PlanTool
    from src.tools.read_file import ReadFileTool
    from src.tools.search import SearchTool
    from src.tools.shell import ShellTool
    from src.tools.view_image import ViewImageTool

    registry = ToolRegistry(execution_lock)

    async def emit_metrics(
        execution: ToolExecution,
        context: ToolContext,
        next_call: ToolNext,
    ) -> ToolResult:
        """测量实际分发阶段耗时并发布结构化指标。"""
        started = time.perf_counter()
        result = await next_call(execution, context)
        await context.emit(
            "tool.metrics",
            {
                "call_id": execution.call_id,
                "name": execution.name,
                "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                "ok": result.ok,
            },
        )
        return result

    registry.add_middleware(emit_metrics)

    async def require_observed_patch(
        execution: ToolExecution,
        context: ToolContext,
        *,
        verify_content: bool = False,
    ) -> str | None:
        """要求更新和删除使用刚读取过的同一文件版本。"""
        if execution.name != "apply_patch":
            return None
        from src.tools.apply_patch import parse_patch

        try:
            operations = parse_patch(str(execution.arguments.get("patch", "")))
        except (ValueError, RuntimeError) as exc:
            return f"补丁无法解析：{exc}"
        for operation in operations:
            path = context.resolve_path(operation.path)
            if operation.kind == "add":
                if path.exists():
                    return (
                        f'新增目标已经存在："{operation.path}"；'
                        "请先读取并使用 Update File"
                    )
            else:
                if verify_content:
                    reason = await asyncio.to_thread(
                        context.file_observations.validate_existing,
                        path,
                        verify_content=True,
                    )
                else:
                    reason = context.file_observations.validate_existing(path)
                if reason:
                    return reason
            if operation.move_path:
                destination = context.resolve_path(operation.move_path)
                if destination.exists():
                    return f'移动目标已经存在："{operation.move_path}"'
        return None

    async def enforce_observed_patch(
        execution: ToolExecution,
        context: ToolContext,
        next_call: ToolNext,
    ) -> ToolResult:
        """在写锁内复核文件版本，消除检查到提交之间的竞态。"""
        reason = await require_observed_patch(
            execution,
            context,
            verify_content=True,
        )
        if reason:
            return ToolResult.failure("GUARD_DENIED", reason)
        return await next_call(execution, context)

    registry.add_guard(require_observed_patch)
    registry.add_middleware(enforce_observed_patch)
    tools: list[BaseTool] = [
        ReadFileTool(),
        SearchTool(),
        ApplyPatchTool(requires_approval=approve_writes),
        GitTool(),
        PlanTool(),
        ShellTool(),
        ViewImageTool(),
    ]
    if include_ask_user:
        tools.append(AskUserTool())
    if include_skills:
        from src.skills.tool import LoadSkillTool

        tools.append(LoadSkillTool())
    if include_multi_agent:
        from src.tools.multi_agent import (
            InterruptAgentTool,
            ListAgentsTool,
            SendAgentTool,
            SpawnAgentTool,
            WaitAgentTool,
        )

        tools.extend(
            [
                SpawnAgentTool(),
                SendAgentTool(),
                WaitAgentTool(),
                ListAgentsTool(),
                InterruptAgentTool(),
            ]
        )
    for tool in tools:
        registry.register(tool)
    return registry
