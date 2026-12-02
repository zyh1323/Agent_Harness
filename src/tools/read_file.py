"""受 workspace 边界约束的文本文件读取工具。"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

from src.tools.base import BaseTool, ToolContext, ToolSpec, object_schema


_DEFAULT_MAX_LINES = 400
_MAX_LINES = 2000
_MAX_OUTPUT_BYTES = 51_200
_MAX_LINE_CHARACTERS = 2000
_HASH_CHUNK_BYTES = 1024 * 1024
_LINE_MARKER_RESERVE_BYTES = 128


class ReadFileTool(BaseTool):
    """按可选行号范围读取 UTF-8 文件。"""

    spec = ToolSpec(
        name="read_file",
        description=(
            "读取 UTF-8 文本文件，可指定起始行和最大行数；普通模式限制在"
            " workspace，full 权限也接受绝对路径。"
        ),
        parameters=object_schema(
            {
                "path": {
                    "type": "string",
                    "description": "文件路径；普通模式相对 workspace，full 可用绝对路径",
                },
                "start_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "从第几行开始读取，1 表示文件第一行",
                },
                "max_lines": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": _MAX_LINES,
                    "description": "本次最多读取的行数；需要更多内容时按 next_start_line 继续",
                },
                "start_character": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "从 start_line 的第几个字符开始；用于继续读取超长单行",
                },
            },
            ["path"],
        ),
    )

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        """读取文件并添加稳定行号。

        Args:
            arguments: 包含路径和可选行号范围。
            context: 工具上下文。

        Returns:
            文件内容、实际范围和截断标记。
        """
        relative_path = str(arguments["path"])
        path = context.resolve_path(relative_path)
        if (
            not context.danger_full_access
            and _is_sensitive_path(path, context.workspace)
        ):
            raise PermissionError(f"禁止通过模型文件工具读取敏感文件：{relative_path}")
        start = max(int(arguments.get("start_line", 1)), 1)
        start_character = max(int(arguments.get("start_character", 1)), 1)
        limit = min(
            max(int(arguments.get("max_lines", _DEFAULT_MAX_LINES)), 1),
            _MAX_LINES,
        )
        window = await asyncio.to_thread(
            _read_stable_window,
            path,
            start=start,
            start_character=start_character,
            limit=limit,
            max_bytes=_MAX_OUTPUT_BYTES,
        )
        fingerprint = window[7]
        context.file_observations.observe(path, fingerprint)
        (
            numbered,
            end_line,
            total_lines,
            next_start_line,
            next_start_character,
            shortened_lines,
            output_bytes,
            _,
        ) = window
        try:
            display_path = path.relative_to(context.workspace).as_posix()
        except ValueError:
            display_path = str(path)
        return {
            "ok": True,
            "path": display_path,
            "start_line": start,
            "start_character": start_character,
            "end_line": end_line,
            "total_lines": total_lines,
            "next_start_line": next_start_line,
            "next_start_character": next_start_character,
            "max_output_bytes": _MAX_OUTPUT_BYTES,
            "output_bytes": output_bytes,
            "shortened_lines": shortened_lines,
            "content": numbered,
            "truncated": next_start_line is not None or shortened_lines > 0,
            "hint": (
                (
                    f"继续读取请设置 start_line={next_start_line}, "
                    f"start_character={next_start_character}。"
                )
                if next_start_line is not None
                else "已到文件末尾。"
            ),
        }


def _read_stable_window(
    path: Path,
    *,
    start: int,
    start_character: int,
    limit: int,
    max_bytes: int,
) -> tuple[str, int, int, int | None, int | None, int, int, tuple[int, int, str]]:
    """以常量级内存读取一个窗口，并为超长单行提供字符续读坐标。"""
    before = path.stat()
    digest = hashlib.sha256()
    newline_count = 0
    with path.open("rb") as stream:
        while chunk := stream.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
            newline_count += chunk.count(b"\n")
    total_lines = newline_count + 1 if before.st_size else 0

    rendered: list[str] = []
    used_bytes = 0
    shortened_lines = 0
    next_line: int | None = None
    next_character: int | None = None
    end_line = start - 1
    with path.open("r", encoding="utf-8", newline="") as stream:
        for number in range(1, total_lines + 1):
            selected = number >= start and len(rendered) < limit
            column = start_character - 1 if number == start else 0
            total_characters = 0
            captured: list[str] = []
            captured_bytes = 0
            prefix = f"{number:>6} | "
            separator_bytes = 1 if rendered else 0
            available = (
                max_bytes
                - used_bytes
                - separator_bytes
                - len(prefix.encode("utf-8"))
                - _LINE_MARKER_RESERVE_BYTES
            )
            while True:
                piece = stream.readline(_MAX_LINE_CHARACTERS + 1)
                if piece == "":
                    ended = True
                    content = ""
                else:
                    ended = piece.endswith("\n")
                    content = piece[:-1] if ended else piece
                    if ended and content.endswith("\r"):
                        content = content[:-1]
                piece_start = total_characters
                total_characters += len(content)
                if selected and available >= 0 and len(captured) < _MAX_LINE_CHARACTERS:
                    local_start = max(column - piece_start, 0)
                    for character in content[local_start:]:
                        encoded_size = len(character.encode("utf-8"))
                        if (
                            len(captured) >= _MAX_LINE_CHARACTERS
                            or captured_bytes + encoded_size > available
                        ):
                            break
                        captured.append(character)
                        captured_bytes += encoded_size
                if ended or piece == "":
                    break
            if not selected:
                continue
            if available < 0:
                next_line, next_character = number, column + 1
                break
            text = "".join(captured)
            consumed = len(text)
            remaining = max(total_characters - column - consumed, 0)
            if (
                remaining
                and column == 0
                and total_characters <= _MAX_LINE_CHARACTERS
                and rendered
            ):
                # 普通短行只是因为窗口总字节预算不足时，不要留下半行；
                # 下一页从该行开头继续，保持传统 start_line 分页语义。
                next_line, next_character = number, 1
                break
            marker = ""
            if remaining:
                marker = f" [... 本行另有 {remaining} 个字符未显示 ...]"
                shortened_lines += 1
            formatted = prefix + text + marker
            formatted_bytes = len(formatted.encode("utf-8"))
            rendered.append(formatted)
            used_bytes += separator_bytes + formatted_bytes
            end_line = number
            if remaining:
                next_line, next_character = number, column + consumed + 1
                break
            if len(rendered) >= limit and number < total_lines:
                next_line, next_character = number + 1, 1
                break
        else:
            next_line = None
            next_character = None
    after = path.stat()
    before_fingerprint = before.st_size, before.st_mtime_ns
    after_fingerprint = after.st_size, after.st_mtime_ns
    if before_fingerprint != after_fingerprint:
        raise RuntimeError(f"文件在读取期间发生变化，请重试：{path}")
    content = "\n".join(rendered)
    return (
        content,
        end_line,
        total_lines,
        next_line,
        next_character,
        shortened_lines,
        len(content.encode("utf-8")),
        (*after_fingerprint, digest.hexdigest()),
    )


def _render_window(
    lines: list[str],
    *,
    start: int,
    limit: int,
    max_bytes: int,
) -> tuple[str, int, int]:
    """在行数和 UTF-8 字节双重预算内渲染一个可继续读取的窗口。"""
    rendered: list[str] = []
    used_bytes = 0
    shortened_lines = 0
    for number, original in enumerate(lines[start - 1 : start - 1 + limit], start):
        line = original
        if len(line) > _MAX_LINE_CHARACTERS:
            omitted = len(line) - _MAX_LINE_CHARACTERS
            line = (
                line[:_MAX_LINE_CHARACTERS]
                + f" [... 本行另有 {omitted} 个字符未显示 ...]"
            )
            shortened_lines += 1
        formatted = f"{number:>6} | {line}"
        separator_bytes = 1 if rendered else 0
        formatted_bytes = len(formatted.encode("utf-8"))
        if rendered and used_bytes + separator_bytes + formatted_bytes > max_bytes:
            break
        if not rendered and formatted_bytes > max_bytes:
            encoded = formatted.encode("utf-8")[:max_bytes]
            formatted = encoded.decode("utf-8", errors="ignore")
            shortened_lines += 1
            formatted_bytes = len(formatted.encode("utf-8"))
        rendered.append(formatted)
        used_bytes += separator_bytes + formatted_bytes
    return "\n".join(rendered), len(rendered), shortened_lines


def _is_sensitive_path(path: Path, workspace: Path) -> bool:
    """判断路径是否属于不应暴露给模型的凭据文件。"""
    resolved = path.resolve()
    relative = resolved.relative_to(workspace.resolve())
    name = relative.name.casefold()
    if name == ".env.example":
        return False
    return (
        name == ".env"
        or name.startswith(".env.")
        or name in {"credentials", "credentials.json", "id_rsa", "id_ed25519"}
        or resolved.suffix.casefold() in {".pem", ".key", ".p12", ".pfx"}
    )

