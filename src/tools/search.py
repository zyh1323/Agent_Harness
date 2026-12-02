"""workspace 文本搜索工具。"""

from __future__ import annotations

import asyncio
from pathlib import Path
import time
from typing import Any

import regex

from src.tools.base import BaseTool, ToolContext, ToolSpec, object_schema
from src.tools.read_file import _is_sensitive_path


_MAX_SEARCH_FILES = 10_000
_MAX_SEARCH_FILE_BYTES = 2_000_000
_MAX_SEARCH_TOTAL_BYTES = 50_000_000
_MAX_PATTERN_LENGTH = 2_000
_SEARCH_TIMEOUT_SECONDS = 10.0


class SearchTool(BaseTool):
    """使用正则表达式搜索 UTF-8 文本文件。"""

    spec = ToolSpec(
        name="search",
        description=(
            "在目录中搜索 Python 正则表达式；普通模式限制在 workspace，"
            "full 权限也接受 workspace 外的绝对起点。"
        ),
        parameters=object_schema(
            {
                "pattern": {"type": "string"},
                "path": {"type": "string", "description": "搜索起点，默认为 ."},
                "glob": {"type": "string", "description": "文件 glob，默认为 *"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
            },
            ["pattern"],
        ),
    )

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        """搜索文件并返回带行号的匹配结果。

        Args:
            arguments: 搜索表达式、目录、glob 和结果上限。
            context: 工具上下文。

        Returns:
            匹配项列表和截断标记。
        """
        pattern_text = str(arguments["pattern"])
        if len(pattern_text) > _MAX_PATTERN_LENGTH:
            raise ValueError(f"正则表达式超过 {_MAX_PATTERN_LENGTH} 字符限制")
        root = context.resolve_path(str(arguments.get("path", ".")))
        glob = str(arguments.get("glob", "*"))
        glob_path = Path(glob)
        if glob_path.is_absolute() or ".." in glob_path.parts:
            raise ValueError(f"glob 必须相对搜索起点且不能包含 ..：{glob}")
        limit = min(max(int(arguments.get("limit", 100)), 1), 1000)
        return await asyncio.to_thread(
            _search_with_timeout,
            pattern_text,
            root,
            glob,
            limit,
            None if context.danger_full_access else context.workspace.resolve(),
        )


def _search_with_timeout(
    pattern_text: str,
    root: Path,
    glob: str,
    limit: int,
    workspace: Path | None,
) -> dict[str, Any]:
    """使用支持原生超时的正则库搜索，避免失控回溯与残留进程。"""
    return _search_files(pattern_text, root, glob, limit, workspace)


def _search_files(
    pattern_text: str,
    root: Path,
    glob: str,
    limit: int,
    workspace: Path | None,
) -> dict[str, Any]:
    """在线程中执行带资源上限的文件搜索。"""
    pattern = regex.compile(pattern_text)
    deadline = time.monotonic() + _SEARCH_TIMEOUT_SECONDS
    matches: list[dict[str, Any]] = []
    scanned_files = 0
    scanned_bytes = 0
    for path in root.rglob(glob):
        if (
            scanned_files >= _MAX_SEARCH_FILES
            or scanned_bytes >= _MAX_SEARCH_TOTAL_BYTES
        ):
            return {"ok": True, "matches": matches, "truncated": True}
        resolved = path.resolve()
        if workspace is None:
            try:
                relative = resolved.relative_to(root.resolve())
            except ValueError:
                relative = resolved
        else:
            try:
                relative = resolved.relative_to(workspace)
            except ValueError:
                continue
        if (
            not resolved.is_file()
            or ".git" in relative.parts
            or ".pyharness" in relative.parts
            or (
                workspace is not None
                and _is_sensitive_path(resolved, workspace)
            )
        ):
            continue
        try:
            size = resolved.stat().st_size
            if size > _MAX_SEARCH_FILE_BYTES:
                continue
            scanned_files += 1
            scanned_bytes += size
            lines = resolved.read_text(encoding="utf-8").split("\n")
        except (OSError, UnicodeDecodeError):
            continue
        for line_number, line in enumerate(lines, 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"搜索超过 {_SEARCH_TIMEOUT_SECONDS:g} 秒，可能是正则回溯或目录过大"
                )
            try:
                matched = pattern.search(line, timeout=remaining)
            except TimeoutError as exc:
                raise TimeoutError(
                    f"搜索超过 {_SEARCH_TIMEOUT_SECONDS:g} 秒，可能是正则回溯或目录过大"
                ) from exc
            if matched:
                matches.append({
                    "path": relative.as_posix(),
                    "line": line_number,
                    "text": line[:500],
                })
                if len(matches) > limit:
                    return {
                        "ok": True,
                        "matches": matches[:limit],
                        "truncated": True,
                    }
    return {"ok": True, "matches": matches, "truncated": False}

