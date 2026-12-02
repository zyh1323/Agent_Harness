"""提供模型可见的学习级多 Agent 控制工具。"""

from __future__ import annotations

from typing import Any

from src.tools.base import BaseTool, ToolContext, ToolSpec, object_schema


def _manager(context: ToolContext):
    if context.agent_manager is None or context.session is None:
        raise RuntimeError("当前运行时没有启用 multi-agent")
    return context.agent_manager


class SpawnAgentTool(BaseTool):
    spec = ToolSpec(
        name="spawn_agent",
        description="派生一个具有父会话历史的子 Agent，并异步开始任务。",
        parameters=object_schema(
            {"task": {"type": "string"}, "name": {"type": "string"}},
            ["task"],
        ),
        side_effect="control",
        parallel_safe=False,
    )

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        record = await _manager(context).spawn(
            context.session,
            str(arguments["task"]),
            str(arguments["name"]) if arguments.get("name") else None,
        )
        await context.emit("agent.spawned", record.snapshot())
        return {"ok": True, **record.snapshot()}


class SendAgentTool(BaseTool):
    spec = ToolSpec(
        name="send_agent",
        description=(
            "向运行中的子 Agent 发送 steering，或继续一个未做完的子 Agent。"
            "状态为 incomplete 或 interrupted 表示它保留着已有进展，应当继续"
            "而不是重新 spawn 重做。"
        ),
        parameters=object_schema(
            {
                "target": {"type": "string"},
                "message": {"type": "string"},
                "wake": {
                    "type": "boolean",
                    "description": "false 时只进入 mailbox，不启动或 steer 回合",
                },
            },
            ["target", "message"],
        ),
        side_effect="control",
        parallel_safe=False,
    )

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        record = await _manager(context).send(
            str(arguments["target"]),
            str(arguments["message"]),
            wake=bool(arguments.get("wake", True)),
            caller_id=context.session.id,
        )
        await context.emit("agent.message.sent", record.snapshot())
        return {"ok": True, **record.snapshot()}


class WaitAgentTool(BaseTool):
    spec = ToolSpec(
        name="wait_agent",
        description=(
            "等待任一指定子 Agent 完成，或在超时后返回全部快照。"
            "返回快照中的 status=incomplete 表示该 Agent 未失败但未做完，"
            "配合 resumable_agents 用 send_agent 继续它，不要整段重做。"
        ),
        parameters=object_schema(
            {
                "targets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                },
                "timeout_seconds": {"type": "number", "minimum": 0, "maximum": 300},
            },
            ["targets"],
        ),
        side_effect="control",
        parallel_safe=False,
    )

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        targets = arguments["targets"]
        if not isinstance(targets, list) or not all(isinstance(item, str) for item in targets):
            raise ValueError("targets 必须是字符串数组")
        timeout = arguments.get("timeout_seconds", 120.0)
        agents = await _manager(context).wait(
            targets,
            float(timeout),
            caller_id=context.session.id,
        )
        return {"ok": True, "agents": agents}


class ListAgentsTool(BaseTool):
    spec = ToolSpec(
        name="list_agents",
        description="列出当前父会话创建的子 Agent 及其状态。",
        parameters=object_schema({}),
    )

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        return {
            "ok": True,
            "agents": _manager(context).list(context.session.id),
        }


class InterruptAgentTool(BaseTool):
    spec = ToolSpec(
        name="interrupt_agent",
        description="中断一个正在工作的子 Agent。",
        parameters=object_schema({"target": {"type": "string"}}, ["target"]),
        side_effect="control",
        parallel_safe=False,
    )

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        snapshot = _manager(context).interrupt(
            str(arguments["target"]), caller_id=context.session.id
        )
        await context.emit("agent.interrupted", snapshot)
        return {"ok": bool(snapshot.get("interrupted")), **snapshot}
