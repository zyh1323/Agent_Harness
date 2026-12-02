"""把工作区中的本地图片附加到下一次模型请求。"""

from __future__ import annotations

from typing import Any

from src.model.images import inspect_local_image
from src.tools.base import BaseTool, ToolContext, ToolSpec, object_schema
from src.tools.pipeline import ToolResult


class ViewImageTool(BaseTool):
    """校验本地图片并返回不含图片字节的附件描述。"""

    spec = ToolSpec(
        name="view_image",
        description=(
            "把 workspace 内的本地图片附加到下一次模型请求，以便视觉模型分析；"
            "参数是本地文件路径，不要使用 shell 或 read_file 读取图片。"
        ),
        parameters=object_schema(
            {
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "description": "workspace 内的 PNG、JPEG、WEBP 或 GIF 文件路径",
                },
                "detail": {
                    "type": "string",
                    "enum": ["auto", "low", "high", "original"],
                    "description": "图片细节级别，默认 auto",
                },
            },
            ["path"],
        ),
        side_effect="read",
        parallel_safe=True,
    )

    async def run(
        self,
        arguments: dict[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        """验证能力与图片文件，成功时返回供 Loop 附加的元数据。"""
        model = context.model or "当前模型"
        if context.vision_supported is False:
            return ToolResult.failure(
                "VISION_UNSUPPORTED",
                f"当前模型 {model} 暂不支持视觉理解",
            )
        path = context.resolve_path(str(arguments["path"]))
        detail = str(arguments.get("detail", "auto"))
        attachment = inspect_local_image(
            path,
            context.workspace,
            detail=detail,
        )
        return ToolResult(
            ok=True,
            value=attachment,
            model_content={
                "ok": True,
                "path": attachment["path"],
                "media_type": attachment["media_type"],
                "size_bytes": attachment["size_bytes"],
                "sha256": attachment["sha256"],
                "detail": attachment["detail"],
                "message": "图片已附加到下一次模型请求",
            },
            metadata={"local_image": attachment},
        )
