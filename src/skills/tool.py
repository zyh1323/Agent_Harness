"""提供按需加载技能指令的模型工具。"""

from __future__ import annotations

from typing import Any

from src.tools.base import BaseTool, ToolContext, ToolSpec, object_schema


class LoadSkillTool(BaseTool):
    """加载一个已发现技能的完整指令。"""

    spec = ToolSpec(
        name="load_skill",
        description="按名称加载一个已发现技能的完整 SKILL.md 指令。",
        parameters=object_schema({"name": {"type": "string"}}, ["name"]),
    )

    async def run(
        self, arguments: dict[str, Any], context: ToolContext
    ) -> dict[str, Any]:
        if context.skills is None:
            return {"ok": False, "error": "当前会话没有配置技能目录"}
        skill = context.skills.get(str(arguments["name"]))
        await context.emit(
            "skill.loaded",
            {"name": skill.name, "path": str(skill.path)},
        )
        instructions, truncated = context.clip_output(skill.instructions)
        return {
            "ok": True,
            "name": skill.name,
            "description": skill.description,
            "path": str(skill.path),
            "instructions": instructions,
            "truncated": truncated,
        }
