"""Agent 计划状态工具。"""

from __future__ import annotations

from typing import Any

from src.tools.base import BaseTool, ToolContext, ToolSpec, object_schema


class PlanTool(BaseTool):
    """发布多步骤任务的当前计划。"""

    spec = ToolSpec(
        name="update_plan",
        description="更新多步骤任务计划；任意时刻最多一个步骤处于 in_progress。",
        parameters=object_schema(
            {
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "step": {"type": "string"},
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed"],
                            },
                        },
                        "required": ["step", "status"],
                        "additionalProperties": False,
                    },
                }
            },
            ["steps"],
        ),
        side_effect="control",
        parallel_safe=False,
    )

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        """校验并发布计划更新。

        Args:
            arguments: 包含步骤和状态的数组。
            context: 工具上下文。

        Returns:
            接受后的规范化计划。
        """
        steps = arguments.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError("steps 必须是非空数组")
        active_count = sum(
            1 for item in steps
            if isinstance(item, dict) and item.get("status") == "in_progress"
        )
        if active_count > 1:
            raise ValueError("最多只能有一个 in_progress 步骤")
        await context.emit("item.plan.updated", {"steps": steps})
        return {"ok": True, "steps": steps}

