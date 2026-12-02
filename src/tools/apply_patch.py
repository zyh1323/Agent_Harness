"""提供兼容 Codex 的结构化补丁解析与应用能力。

解析器和行匹配规则移植自 ``openai/codex`` 的 ``codex-rs/apply-patch`` crate。
工作区和控制面检查属于 Python harness 的安全层；上游在文件系统沙箱中实施这些
约束，而不是把它们放进补丁语法。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable

from src.tools.base import BaseTool, ToolContext, ToolSpec, object_schema


@dataclass(frozen=True, slots=True)
class UpdateChunk:
    """表示 Codex 补丁语法中的一个有序更新块。"""

    change_context: str | None = None
    old_lines: tuple[str, ...] = ()
    new_lines: tuple[str, ...] = ()
    context_line_indices: tuple[tuple[int, int], ...] = ()
    is_end_of_file: bool = False


@dataclass(frozen=True, slots=True)
class PatchOperation:
    """表示一个文件级补丁操作。

    ``old_text`` 和 ``new_text`` 用于兼容直接构造简单操作的调用方；通过语法
    解析得到的更新操作使用 ``chunks``。
    """

    kind: str
    path: str
    old_text: str = ""
    new_text: str = ""
    move_path: str | None = None
    chunks: tuple[UpdateChunk, ...] = ()


class PatchApplyError(RuntimeError):
    """表示执行失败，并携带失败前已提交的变更。"""

    def __init__(self, message: str, changes: list[dict[str, str]]) -> None:
        super().__init__(message)
        self.changes = changes


def _unwrap_lenient_heredoc(patch: str) -> list[str]:
    lines = [
        line[:-1] if line.endswith("\r") else line
        for line in patch.strip().split("\n")
    ]
    if (
        len(lines) >= 4
        and lines[0] in {"<<EOF", "<<'EOF'", '<<"EOF"'}
        and lines[-1].endswith("EOF")
    ):
        lines = lines[1:-1]
    return lines


def parse_patch(patch: str) -> list[PatchOperation]:
    """把 Codex ``*** Begin Patch`` 格式解析为有序操作。

    Args:
        patch: 完整的补丁文本。

    Returns:
        按输入顺序排列的补丁操作。

    Raises:
        ValueError: 补丁格式无效。
    """
    lines = _unwrap_lenient_heredoc(patch)
    if not lines or lines[0].strip() != "*** Begin Patch":
        raise ValueError("补丁必须以 '*** Begin Patch' 开始")
    if lines[-1].strip() != "*** End Patch":
        raise ValueError("补丁必须以 '*** End Patch' 结束")

    operations: list[PatchOperation] = []
    index = 1
    environment_seen = False
    headers = ("*** Add File: ", "*** Delete File: ", "*** Update File: ")
    while index < len(lines) - 1:
        raw = lines[index]
        trimmed = raw.strip()
        if not trimmed:
            raise ValueError(f"第 {index + 1} 行不是有效的文件操作头")
        if trimmed.startswith("*** Environment ID:") and not operations:
            if environment_seen:
                raise ValueError("Environment ID 不能重复指定")
            if not trimmed.removeprefix("*** Environment ID:").strip():
                raise ValueError("Environment ID 不能为空")
            environment_seen = True
            index += 1
            continue

        if trimmed.startswith("*** Add File: "):
            path = trimmed.removeprefix("*** Add File: ")
            index += 1
            added: list[str] = []
            while index < len(lines) - 1:
                line = lines[index]
                if line.strip().startswith(headers):
                    break
                if not line.startswith("+"):
                    raise ValueError(f"第 {index + 1} 行不是有效的新增文件内容")
                added.append(line[1:] + "\n")
                index += 1
            if not added:
                raise ValueError(f"新增文件 {path!r} 不包含内容")
            operations.append(PatchOperation("add", path, new_text="".join(added)))
            continue

        if trimmed.startswith("*** Delete File: "):
            operations.append(PatchOperation("delete", trimmed.removeprefix("*** Delete File: ")))
            index += 1
            continue

        if trimmed.startswith("*** Update File: "):
            path = trimmed.removeprefix("*** Update File: ")
            index += 1
            move_path: str | None = None
            chunks: list[UpdateChunk] = []
            current: dict[str, Any] | None = None

            def finish_chunk() -> None:
                nonlocal current
                if current is None:
                    return
                if not current["old_lines"] and not current["new_lines"]:
                    raise ValueError(f"更新文件 {path!r} 包含空 hunk")
                chunks.append(
                    UpdateChunk(
                        change_context=current["change_context"],
                        old_lines=tuple(current["old_lines"]),
                        new_lines=tuple(current["new_lines"]),
                        context_line_indices=tuple(current["context_line_indices"]),
                        is_end_of_file=current["is_end_of_file"],
                    )
                )
                current = None

            def start_chunk(context: str | None = None) -> dict[str, Any]:
                return {
                    "change_context": context,
                    "old_lines": [],
                    "new_lines": [],
                    "context_line_indices": [],
                    "is_end_of_file": False,
                }

            while index < len(lines) - 1:
                line = lines[index]
                update_line = line.rstrip()
                if update_line.startswith(headers):
                    break
                if current is not None and current["is_end_of_file"] and not update_line:
                    index += 1
                    continue
                if (
                    not chunks
                    and current is None
                    and move_path is None
                    and update_line.startswith("*** Move to: ")
                ):
                    move_path = update_line.removeprefix("*** Move to: ")
                    index += 1
                    continue
                if update_line == "@@" or update_line.startswith("@@ "):
                    finish_chunk()
                    current = start_chunk(None if update_line == "@@" else update_line[3:])
                    index += 1
                    continue
                if update_line == "*** End of File":
                    if current is None or (
                        not current["old_lines"] and not current["new_lines"]
                    ):
                        raise ValueError(
                            f"第 {index + 1} 行的 End of File 没有对应变更"
                        )
                    current["is_end_of_file"] = True
                    index += 1
                    continue
                if current is not None and current["is_end_of_file"]:
                    raise ValueError(f"第 {index + 1} 行应开始新的 @@ hunk")
                if current is None:
                    current = start_chunk()
                if line == "":
                    old_index = len(current["old_lines"])
                    new_index = len(current["new_lines"])
                    current["old_lines"].append("")
                    current["new_lines"].append("")
                    current["context_line_indices"].append((old_index, new_index))
                elif line.startswith(" "):
                    old_index = len(current["old_lines"])
                    new_index = len(current["new_lines"])
                    value = line[1:]
                    current["old_lines"].append(value)
                    current["new_lines"].append(value)
                    current["context_line_indices"].append((old_index, new_index))
                elif line.startswith("+"):
                    current["new_lines"].append(line[1:])
                elif line.startswith("-"):
                    current["old_lines"].append(line[1:])
                else:
                    raise ValueError(
                        f"第 {index + 1} 行不是有效的更新内容：{line!r}"
                    )
                index += 1
            finish_chunk()
            if not chunks:
                raise ValueError(f"更新文件 {path!r} 的 hunk 为空")
            operations.append(
                PatchOperation(
                    "update", path, move_path=move_path, chunks=tuple(chunks)
                )
            )
            continue

        raise ValueError(f"第 {index + 1} 行不是有效的文件操作头：{raw!r}")
    return operations


_UNICODE_NORMALIZATION = str.maketrans(
    {
        "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
        "‘": "'", "’": "'", "‚": "'", "‛": "'",
        "“": '"', "”": '"', "„": '"', "‟": '"',
        "\u00a0": " ", "\u2002": " ", "\u2003": " ", "\u2004": " ",
        "\u2005": " ", "\u2006": " ", "\u2007": " ", "\u2008": " ",
        "\u2009": " ", "\u200a": " ", "\u202f": " ", "\u205f": " ",
        "\u3000": " ",
    }
)


def seek_sequence(
    lines: list[str],
    pattern: Iterable[str],
    start: int = 0,
    eof: bool = False,
) -> int | None:
    """使用 Codex 的四级递减严格度查找行序列。

    Args:
        lines: 待搜索的源文件行。
        pattern: 要匹配的行序列。
        start: 开始搜索的行索引。
        eof: 是否把搜索起点限制到文件末尾候选位置。

    Returns:
        首个匹配位置；没有匹配时返回 ``None``。
    """
    wanted = list(pattern)
    if not wanted:
        return start
    if len(wanted) > len(lines):
        return None
    first = max(start, len(lines) - len(wanted)) if eof else start
    limit = len(lines) - len(wanted)
    comparators = (
        lambda value: value,
        lambda value: value.rstrip(),
        lambda value: value.strip(),
        lambda value: value.strip().translate(_UNICODE_NORMALIZATION),
    )
    for normalize in comparators:
        normalized_pattern = [normalize(value) for value in wanted]
        for index in range(first, limit + 1):
            if [
                normalize(value)
                for value in lines[index : index + len(wanted)]
            ] == normalized_pattern:
                return index
    return None


@dataclass(slots=True)
class _SourceLine:
    text: str
    ending: str | None


@dataclass(slots=True)
class _SourceFile:
    lines: list[_SourceLine]
    preferred_ending: str = "\n"

    @classmethod
    def parse(cls, contents: str) -> "_SourceFile":
        lines: list[_SourceLine] = []
        preferred: str | None = None
        start = 0
        cursor = 0
        while cursor < len(contents):
            if contents.startswith("\r\n", cursor):
                ending = "\r\n"
            elif contents[cursor] in "\r\n":
                ending = contents[cursor]
            else:
                cursor += 1
                continue
            preferred = preferred or ending
            lines.append(_SourceLine(contents[start:cursor], ending))
            cursor += len(ending)
            start = cursor
        if start < len(contents):
            lines.append(_SourceLine(contents[start:], None))
        return cls(lines, preferred or "\n")

    def apply_replacements(
        self, replacements: list[tuple[int, int, list[str]]]
    ) -> str:
        output: list[_SourceLine] = []
        source_index = 0
        preserve_missing_final_newline = bool(
            self.lines and self.lines[-1].ending is None
        )
        for start, old_len, new_lines in sorted(
            replacements, key=lambda item: (item[0], item[1])
        ):
            output.extend(
                _SourceLine(line.text, line.ending)
                for line in self.lines[source_index:start]
            )
            if output and output[-1].ending is None and new_lines:
                output[-1].ending = self.preferred_ending
            output.extend(
                _SourceLine(text, self.preferred_ending) for text in new_lines
            )
            source_index = start + old_len
        output.extend(
            _SourceLine(line.text, line.ending)
            for line in self.lines[source_index:]
        )
        if preserve_missing_final_newline and output:
            output[-1].ending = None
        return "".join(
            line.text + (line.ending or "") for line in output
        )


def _derive_new_contents(
    contents: str, path: str, chunks: tuple[UpdateChunk, ...]
) -> str:
    source = _SourceFile.parse(contents)
    original_lines = [line.text for line in source.lines]
    replacements: list[tuple[int, int, list[str]]] = []
    line_index = 0
    for chunk in chunks:
        if chunk.change_context is not None:
            found_context = seek_sequence(
                original_lines, [chunk.change_context], line_index
            )
            if found_context is None:
                raise ValueError(
                    f"无法在 {path} 中找到上下文 {chunk.change_context!r}"
                )
            line_index = found_context + 1
        if not chunk.old_lines:
            replacements.append((line_index, 0, list(chunk.new_lines)))
            continue
        pattern = list(chunk.old_lines)
        new_lines = list(chunk.new_lines)
        found = seek_sequence(
            original_lines, pattern, line_index, chunk.is_end_of_file
        )
        if found is None and pattern and pattern[-1] == "":
            pattern = pattern[:-1]
            if new_lines and new_lines[-1] == "":
                new_lines = new_lines[:-1]
            if pattern:
                found = seek_sequence(
                    original_lines, pattern, line_index, chunk.is_end_of_file
                )
        if found is None:
            raise ValueError(
                f"无法在 {path} 中找到预期行：\n" + "\n".join(chunk.old_lines)
            )

        old_start = 0
        new_start = 0
        for old_context, new_context in chunk.context_line_indices:
            if old_context >= len(pattern) or new_context >= len(new_lines):
                break
            if old_start != old_context or new_start != new_context:
                replacements.append(
                    (
                        found + old_start,
                        old_context - old_start,
                        new_lines[new_start:new_context],
                    )
                )
            old_start = old_context + 1
            new_start = new_context + 1
        if old_start != len(pattern) or new_start != len(new_lines):
            replacements.append(
                (
                    found + old_start,
                    len(pattern) - old_start,
                    new_lines[new_start:],
                )
            )
        line_index = found + len(pattern)
    return source.apply_replacements(replacements)


def _safe_path(
    root: Path,
    raw_path: str,
    *,
    danger_full_access: bool = False,
) -> Path:
    candidate = Path(raw_path)
    path = (
        candidate.resolve()
        if candidate.is_absolute()
        else (root / candidate).resolve()
    )
    if danger_full_access:
        return path
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"补丁路径越过 workspace：{raw_path}") from exc
    # Codex 把这项检查交给文件系统沙箱；本 harness 没有逐工具权限配置，
    # 因此在这里保留等价保护。
    if any(
        part.casefold() in {".git", ".pyharness"}
        for part in relative.parts
    ):
        raise ValueError(f"补丁不得修改控制面路径：{raw_path}")
    return path


def _read_text_preserving_endings(path: Path) -> str:
    """读取 UTF-8 文本且不触发 Python 通用换行转换。

    Args:
        path: 要读取的文件路径。

    Returns:
        保留原始换行符的文本。
    """
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return handle.read()
    except UnicodeDecodeError as exc:
        raise ValueError(f"补丁仅支持 UTF-8 文本文件：{path}") from exc


def _atomic_write_text(path: Path, contents: str, mode: int | None = None) -> None:
    """通过同目录临时文件原子替换 UTF-8 文本。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None:
            temporary.chmod(mode)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _snapshot_paths(paths: set[Path]) -> dict[Path, tuple[bytes, int] | None]:
    """保存事务涉及路径的原始字节和权限。"""
    snapshots: dict[Path, tuple[bytes, int] | None] = {}
    for path in paths:
        if path.exists():
            stat = path.stat()
            snapshots[path] = (path.read_bytes(), stat.st_mode)
        else:
            snapshots[path] = None
    return snapshots


def _restore_snapshots(
    snapshots: dict[Path, tuple[bytes, int] | None]
) -> list[str]:
    """尽力恢复事务前文件状态并返回恢复失败说明。"""
    failures: list[str] = []
    for path, snapshot in snapshots.items():
        try:
            if snapshot is None:
                path.unlink(missing_ok=True)
                continue
            data, mode = snapshot
            path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{path.name}.", suffix=".rollback", dir=path.parent
            )
            temporary = Path(temporary_name)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.chmod(mode)
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        except Exception as exc:
            failures.append(f"{path}: {type(exc).__name__}: {exc}")
    return failures


def apply_operations(
    workspace: Path,
    operations: list[PatchOperation],
    *,
    danger_full_access: bool = False,
) -> list[dict[str, str]]:
    """先验证完整工具调用，再按顺序提交准备好的变更。

    Args:
        workspace: 限定所有补丁路径的工作区根目录。
        operations: 已解析的补丁操作列表。

    Returns:
        已应用变更的结构化摘要。

    Raises:
        ValueError: 操作无效或目标越过安全边界。
        PatchApplyError: 提交过程中发生错误。
    """
    if not operations:
        raise ValueError("补丁不包含任何文件操作")
    root = workspace.resolve()
    prepared: list[
        tuple[PatchOperation, Path, Path | None, str | None, int | None]
    ] = []
    seen: set[Path] = set()
    for operation in operations:
        path = _safe_path(
            root,
            operation.path,
            danger_full_access=danger_full_access,
        )
        if path in seen:
            raise ValueError(f"多个操作指向同一路径：{operation.path}")
        seen.add(path)
        destination = (
            _safe_path(
                root,
                operation.move_path,
                danger_full_access=danger_full_access,
            )
            if operation.move_path
            else None
        )
        if destination is not None:
            if destination == path:
                raise ValueError(f"移动目标不能与源文件相同：{operation.path}")
            if destination in seen:
                raise ValueError(
                    f"移动目标与其他操作冲突：{operation.move_path}"
                )
            seen.add(destination)
            if destination.exists():
                raise ValueError(f"移动目标已经存在：{operation.move_path}")
        if operation.kind == "add":
            if path.exists():
                raise ValueError(f"新增文件已经存在：{operation.path}")
            new_contents = operation.new_text
            mode = None
        elif operation.kind == "delete":
            if not path.is_file():
                raise ValueError(f"目标文件不存在：{operation.path}")
            _read_text_preserving_endings(path)
            new_contents = None
            mode = path.stat().st_mode
        elif operation.kind == "update":
            if not path.is_file():
                raise ValueError(f"目标文件不存在：{operation.path}")
            contents = _read_text_preserving_endings(path)
            if operation.chunks:
                new_contents = _derive_new_contents(
                    contents, operation.path, operation.chunks
                )
            else:
                count = contents.count(operation.old_text)
                if count != 1:
                    raise ValueError(
                        f"{operation.path} 的更新上下文匹配 {count} 次，预期为 1 次"
                    )
                new_contents = contents.replace(
                    operation.old_text, operation.new_text, 1
                )
            mode = path.stat().st_mode
        else:
            raise ValueError(f"不支持的补丁操作：{operation.kind}")
        prepared.append((operation, path, destination, new_contents, mode))

    changes: list[dict[str, str]] = []
    touched = {
        target
        for _, path, destination, _, _ in prepared
        for target in (path, destination)
        if target is not None
    }
    snapshots = _snapshot_paths(touched)
    try:
        for operation, path, destination, new_contents, mode in prepared:
            if operation.kind == "delete":
                path.unlink()
                changes.append(
                    {"operation": "delete", "path": operation.path}
                )
            elif destination is not None:
                if new_contents is None:
                    raise RuntimeError("移动操作缺少待写入内容")
                _atomic_write_text(destination, new_contents, mode)
                path.unlink()
                changes.append(
                    {
                        "operation": "update",
                        "path": operation.path,
                        "move_path": operation.move_path or "",
                    }
                )
            else:
                if new_contents is None:
                    raise RuntimeError("新增或更新操作缺少待写入内容")
                _atomic_write_text(path, new_contents, mode)
                changes.append(
                    {"operation": operation.kind, "path": operation.path}
                )
    except Exception as exc:
        rollback_failures = _restore_snapshots(snapshots)
        detail = str(exc)
        if rollback_failures:
            detail += "；回滚失败：" + " | ".join(rollback_failures)
        # 把提交阶段已经落盘、随后又被回滚的变更交给调用方：模型需要据此
        # 知道哪些文件没打成补丁，否则只能整段重发同一个补丁并反复失败。
        # ``changes`` 的顺序就是提交顺序，因此它同时也是失败发生的进度指示。
        attempted = [
            {
                "operation": operation.kind,
                "path": operation.path,
                "rolled_back": "true",
            }
            for operation, _path, _destination, _contents, _mode in prepared
        ]
        committed = len(changes)
        changes = [
            {**item, "rolled_back": "true"} for item in changes
        ] + attempted[committed:]
        raise PatchApplyError(detail, changes) from exc
    return changes


class ApplyPatchTool(BaseTool):
    """提供带工作区边界保护且兼容 Codex 的结构化补丁工具。"""

    def __init__(self, requires_approval: bool = False) -> None:
        self.spec = ToolSpec(
            name="apply_patch",
            description=(
                "应用 Codex *** Begin Patch 格式，支持多 hunk、移动和"
                "模糊上下文匹配；普通模式限制在 workspace，full 可使用绝对路径。"
            ),
            parameters=object_schema(
                {"patch": {"type": "string"}}, ["patch"]
            ),
            side_effect="write",
            parallel_safe=False,
            requires_approval=requires_approval,
        )

    async def run(
        self, arguments: dict[str, Any], context: ToolContext
    ) -> dict[str, Any]:
        patch = str(arguments["patch"])
        operations = parse_patch(patch)
        try:
            changes = await asyncio.to_thread(
                apply_operations,
                context.workspace,
                operations,
                danger_full_access=context.danger_full_access,
            )
        except PatchApplyError as exc:
            await context.emit(
                "turn.diff.updated",
                {
                    "changes": exc.changes,
                    "patch": patch,
                    "exact": False,
                },
            )
            return {
                "ok": False,
                "error": str(exc),
                "changes": exc.changes,
                "exact": False,
            }
        await context.emit(
            "turn.diff.updated",
            {"changes": changes, "patch": patch, "exact": True},
        )
        return {"ok": True, "changes": changes, "exact": True}
