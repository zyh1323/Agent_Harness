"""本地图片附件的校验、持久化描述与模型请求物化。"""

from __future__ import annotations

import base64
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable


MAX_LOCAL_IMAGE_BYTES = 20 * 1024 * 1024
_SUPPORTED_SUFFIXES = {".gif", ".jpeg", ".jpg", ".png", ".webp"}


def inspect_local_image(
    path: Path,
    workspace: Path,
    *,
    detail: str = "auto",
) -> dict[str, Any]:
    """验证工作区图片并返回不含 Base64 的稳定附件描述。"""
    root = workspace.resolve()
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"图片路径越过 workspace：{path}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"图片文件不存在：{path}")
    suffix = resolved.suffix.casefold()
    if suffix not in _SUPPORTED_SUFFIXES:
        raise ValueError("仅支持 PNG、JPEG、WEBP 和 GIF 图片")
    size = resolved.stat().st_size
    if size <= 0:
        raise ValueError(f"图片文件为空：{path}")
    if size > MAX_LOCAL_IMAGE_BYTES:
        raise ValueError(
            f"图片超过本地输入上限 {MAX_LOCAL_IMAGE_BYTES // 1024 // 1024} MiB：{path}"
        )
    raw = resolved.read_bytes()
    media_type = _detect_media_type(raw)
    expected = {
        ".gif": "image/gif",
        ".jpeg": "image/jpeg",
        ".jpg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }[suffix]
    if media_type != expected:
        raise ValueError(
            f"图片扩展名与文件内容不一致：{path}（检测为 {media_type or '未知格式'}）"
        )
    return {
        "type": "local_image",
        "path": relative.as_posix(),
        "media_type": media_type,
        "size_bytes": size,
        "sha256": sha256(raw).hexdigest(),
        "detail": detail,
    }


def local_image_message(attachment: dict[str, Any]) -> dict[str, Any]:
    """构造可持久化但尚未编码的模型历史消息。"""
    path = str(attachment["path"])
    return {
        "role": "user",
        "content": [
            {
                "type": "input_text",
                "text": f'<local_image path="{path}">图片已由 view_image 工具附加。</local_image>',
            },
            dict(attachment),
        ],
    }


def materialize_local_images(
    history: Iterable[dict[str, Any]],
    workspace: Path,
    *,
    vision_supported: bool | None,
    model: str,
) -> list[dict[str, Any]]:
    """把历史中的本地路径附件转换成当前请求使用的 Base64 数据 URL。

    Base64 只存在于临时 ``ModelRequest``，不会写入 Session 事件流。模型明确
    不支持视觉时，本地附件会降级为说明文本，避免旧图片阻塞后续纯文本对话。
    """
    root = workspace.resolve()
    materialized: list[dict[str, Any]] = []
    for item in history:
        current = dict(item)
        content = current.get("content")
        if not isinstance(content, list):
            materialized.append(current)
            continue
        parts: list[dict[str, Any]] = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "local_image":
                parts.append(dict(part) if isinstance(part, dict) else part)
                continue
            relative = str(part.get("path", ""))
            if vision_supported is False:
                parts.append({
                    "type": "input_text",
                    "text": f"[当前模型 {model} 暂不支持视觉理解，未发送图片：{relative}]",
                })
                continue
            converted = _materialize_one(part, root)
            parts.append(converted)
        current["content"] = parts
        materialized.append(current)
    return materialized


def contains_image_input(history: Iterable[dict[str, Any]]) -> bool:
    """判断已经物化的请求历史是否包含图片内容。"""
    return any(
        isinstance(part, dict) and part.get("type") == "input_image"
        for item in history
        for part in (
            item.get("content", [])
            if isinstance(item.get("content"), list)
            else []
        )
    )


def _materialize_one(part: dict[str, Any], workspace: Path) -> dict[str, Any]:
    """校验持久化附件身份并生成一个标准 ``input_image`` 内容块。"""
    relative = str(part.get("path", ""))
    candidate = (workspace / relative).resolve()
    try:
        candidate.relative_to(workspace)
    except ValueError:
        return _unavailable_image(relative, "路径越过 workspace")
    try:
        raw = candidate.read_bytes()
    except OSError as exc:
        return _unavailable_image(relative, f"无法读取：{type(exc).__name__}")
    expected_size = int(part.get("size_bytes", -1))
    expected_digest = str(part.get("sha256", ""))
    if len(raw) != expected_size or sha256(raw).hexdigest() != expected_digest:
        return _unavailable_image(relative, "文件自附加后已经变化")
    media_type = str(part.get("media_type", ""))
    if _detect_media_type(raw) != media_type:
        return _unavailable_image(relative, "文件格式校验失败")
    encoded = base64.b64encode(raw).decode("ascii")
    return {
        "type": "input_image",
        "image_url": f"data:{media_type};base64,{encoded}",
        "detail": str(part.get("detail", "auto")),
    }


def _unavailable_image(path: str, reason: str) -> dict[str, str]:
    """把已经丢失或变化的附件安全降级为文本事实。"""
    return {
        "type": "input_text",
        "text": f"[本地图片不可用：{path}；{reason}]",
    }


def _detect_media_type(raw: bytes) -> str | None:
    """通过文件头识别允许的图片类型，不信任扩展名或 MIME 声明。"""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None
