"""通过 stdio 暴露桌面截图能力的最小 MCP 服务器。"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from mcp.server.mcpserver import MCPServer
import pyautogui


SCREENSHOT_DIRECTORY = Path.cwd() / ".pyharness" / "screenshots"

mcp = MCPServer(
    name="pyharness-desktop-tools",
    description="为 PyHarness 提供访问当前图形桌面的本地自动化工具。",
    instructions=(
        "本服务器提供的工具可能读取屏幕内容或操作桌面环境。"
        "调用任何工具前必须确认它与用户当前任务直接相关，并避免无必要地"
        "捕获、保存或泄露屏幕中的敏感信息。"
    ),
)


@mcp.tool(
    title="截取当前桌面",
    description=(
        "截取 MCP 服务器所在计算机的完整桌面，将图片保存到本地 PNG 文件，"
        "并返回文件绝对路径、UTC 捕获时间和图片尺寸。"
    ),
    structured_output=True,
)
async def screen_shot() -> dict[str, Any]:
    """截取当前桌面并保存为 PNG 文件。

    截图保存到当前工作目录的 ``.pyharness/screenshots``。文件名包含 UTC
    时间和随机标识，因此连续或并发调用不会互相覆盖。

    Returns:
        截图绝对路径、捕获时间以及图片宽高。

    Raises:
        RuntimeError: 当前环境无法访问桌面，或 PNG 文件保存失败。
    """
    captured_at = datetime.now(timezone.utc)
    filename = (
        f"screenshot_{captured_at.strftime('%Y%m%dT%H%M%S_%fZ')}_"
        f"{uuid4().hex[:8]}.png"
    )
    save_path = (SCREENSHOT_DIRECTORY / filename).resolve()
    try:
        SCREENSHOT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        screenshot = await asyncio.to_thread(pyautogui.screenshot)
        await asyncio.to_thread(screenshot.save, save_path, format="PNG")
    except Exception as exc:
        raise RuntimeError(
            f"截图失败：{type(exc).__name__}: {exc}"
        ) from exc
    return {
        "path": str(save_path),
        "captured_at": captured_at.isoformat(),
        "width": int(screenshot.width),
        "height": int(screenshot.height),
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
