"""通过 Streamable HTTP 暴露简易桌面鼠标控制能力。"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
import pyautogui


HTTP_HOST = "127.0.0.1"
HTTP_PORT = 8080
HTTP_PATH = "/mcp"
SCREENSHOT_DIRECTORY = Path.cwd() / ".pyharness" / "screenshots"

_DESKTOP_ACTION_LOCK = asyncio.Lock()

mcp = MCPServer(
    name="pyharness-computer-easyuse-http",
    description=(
        "为 PyHarness 提供鼠标坐标换算、鼠标移动、鼠标单击和操作后截图能力。"
    ),
    instructions=(
        "本服务器会真实操作 MCP 服务器所在计算机的鼠标并读取屏幕。"
        "调用前必须确认操作与用户任务直接相关；应先通过坐标换算工具确定目标，"
        "移动后检查截图，确认位置正确后再单击。不得根据不确定的视觉判断盲目点击。"
    ),
)


def _validate_ratio(value: float, field_name: str) -> float:
    """校验一个位于闭区间 ``[0, 1]`` 的屏幕位置比例。"""
    ratio = float(value)
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError(f"{field_name} 必须是 0 到 1 之间的有限数值")
    return ratio


def _validate_coordinate(
    x: int,
    y: int,
    screen_width: int,
    screen_height: int,
) -> tuple[int, int]:
    """校验目标坐标确实位于当前主屏幕范围内。"""
    target_x = int(x)
    target_y = int(y)
    if not 0 <= target_x < screen_width:
        raise ValueError(
            f"x 坐标越界：{target_x}；当前合法范围是 0 到 {screen_width - 1}"
        )
    if not 0 <= target_y < screen_height:
        raise ValueError(
            f"y 坐标越界：{target_y}；当前合法范围是 0 到 {screen_height - 1}"
        )
    return target_x, target_y


async def _screen_size() -> tuple[int, int]:
    """在线程中读取主屏幕尺寸，避免阻塞 MCP 事件循环。"""
    size = await asyncio.to_thread(pyautogui.size)
    return int(size.width), int(size.height)


async def _capture_screen(action: str) -> dict[str, Any]:
    """保存完整桌面截图并返回可供 ``view_image`` 使用的文件信息。"""
    captured_at = datetime.now(timezone.utc)
    filename = (
        f"{action}_{captured_at.strftime('%Y%m%dT%H%M%S_%fZ')}_"
        f"{uuid4().hex[:8]}.png"
    )
    save_path = (SCREENSHOT_DIRECTORY / filename).resolve()
    SCREENSHOT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    screenshot = await asyncio.to_thread(pyautogui.screenshot)
    await asyncio.to_thread(screenshot.save, save_path, format="PNG")
    return {
        "path": str(save_path),
        "captured_at": captured_at.isoformat(),
        "width": int(screenshot.width),
        "height": int(screenshot.height),
        "next_action": "使用 view_image 读取 path 指向的截图并确认当前鼠标位置。",
    }


@mcp.tool(
    title="计算鼠标屏幕坐标",
    description=(
        "输入目标相对于主屏幕宽度和高度的比例，返回可用于 move_mouse 的准确整数坐标。"
        "比例 0 表示最左侧或最上侧，1 表示最右侧或最下侧。"
    ),
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
    structured_output=True,
)
async def calculate_mouse_coordinates(
    horizontal_ratio: float,
    vertical_ratio: float,
) -> dict[str, Any]:
    """依据当前主屏幕分辨率把位置比例换算成鼠标像素坐标。

    Args:
        horizontal_ratio: 水平位置比例，必须位于 0 到 1 之间。
        vertical_ratio: 垂直位置比例，必须位于 0 到 1 之间。

    Returns:
        主屏幕尺寸、规范化比例以及可直接传给 ``move_mouse`` 的坐标。

    Raises:
        ValueError: 任意比例不是有限数值或超出合法区间。
        RuntimeError: 当前环境无法读取屏幕分辨率。
    """
    x_ratio = _validate_ratio(horizontal_ratio, "horizontal_ratio")
    y_ratio = _validate_ratio(vertical_ratio, "vertical_ratio")
    try:
        screen_width, screen_height = await _screen_size()
    except Exception as exc:
        raise RuntimeError(
            f"读取屏幕分辨率失败：{type(exc).__name__}: {exc}"
        ) from exc
    x = round(x_ratio * max(screen_width - 1, 0))
    y = round(y_ratio * max(screen_height - 1, 0))
    return {
        "x": x,
        "y": y,
        "horizontal_ratio": x_ratio,
        "vertical_ratio": y_ratio,
        "screen_width": screen_width,
        "screen_height": screen_height,
    }


@mcp.tool(
    title="移动鼠标并截图",
    description=(
        "把鼠标移动到主屏幕上的指定整数坐标，随后截取完整桌面。"
        "返回实际鼠标位置和截图绝对路径；应使用 view_image 检查截图后再决定是否点击。"
    ),
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
    structured_output=True,
)
async def move_mouse(
    x: int,
    y: int,
    duration_seconds: float = 0.2,
) -> dict[str, Any]:
    """移动鼠标到指定坐标并保存操作后的桌面截图。

    Args:
        x: 主屏幕水平坐标，从 0 开始。
        y: 主屏幕垂直坐标，从 0 开始。
        duration_seconds: 鼠标移动动画时间，允许 0 到 5 秒。

    Returns:
        目标坐标、实际坐标、屏幕尺寸和截图信息。

    Raises:
        ValueError: 坐标越界或移动时间不合法。
        RuntimeError: 桌面操作或截图失败。
    """
    duration = float(duration_seconds)
    if not math.isfinite(duration) or not 0.0 <= duration <= 5.0:
        raise ValueError("duration_seconds 必须是 0 到 5 之间的有限数值")
    async with _DESKTOP_ACTION_LOCK:
        try:
            screen_width, screen_height = await _screen_size()
            target_x, target_y = _validate_coordinate(
                x,
                y,
                screen_width,
                screen_height,
            )
            await asyncio.to_thread(
                pyautogui.moveTo,
                target_x,
                target_y,
                duration,
            )
            actual = await asyncio.to_thread(pyautogui.position)
            screenshot = await _capture_screen("mouse_moved")
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"移动鼠标或截图失败：{type(exc).__name__}: {exc}"
            ) from exc
    return {
        "target": {"x": target_x, "y": target_y},
        "actual": {"x": int(actual.x), "y": int(actual.y)},
        "screen": {"width": screen_width, "height": screen_height},
        "screenshot": screenshot,
    }


@mcp.tool(
    title="单击鼠标并截图",
    description=(
        "在鼠标当前所在位置单击一次指定按键，随后截取完整桌面。"
        "调用前应先使用 move_mouse，并根据其截图确认目标位置正确。"
    ),
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=False,
    ),
    structured_output=True,
)
async def click_mouse(
    button: Literal["left", "right", "middle"] = "left",
) -> dict[str, Any]:
    """在当前鼠标位置执行一次单击并保存操作后的桌面截图。

    Args:
        button: 要单击的鼠标按键，默认是左键。

    Returns:
        单击按键、单击坐标以及操作后的截图信息。

    Raises:
        RuntimeError: 当前环境无法控制鼠标或保存截图。
    """
    async with _DESKTOP_ACTION_LOCK:
        try:
            before = await asyncio.to_thread(pyautogui.position)
            await asyncio.to_thread(pyautogui.click, button=button)
            screenshot = await _capture_screen("mouse_clicked")
        except Exception as exc:
            raise RuntimeError(
                f"单击鼠标或截图失败：{type(exc).__name__}: {exc}"
            ) from exc
    return {
        "button": button,
        "position": {"x": int(before.x), "y": int(before.y)},
        "screenshot": screenshot,
    }


if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host=HTTP_HOST,
        port=HTTP_PORT,
        streamable_http_path=HTTP_PATH,
    )
