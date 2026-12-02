"""为权限审查收集有边界、不可执行的本地文件证据。"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any


_MAX_EVIDENCE_FILES = 3
_MAX_SCRIPT_BYTES = 32 * 1024
_SCRIPT_SUFFIXES = {
    ".bat",
    ".cmd",
    ".js",
    ".mjs",
    ".cjs",
    ".php",
    ".pl",
    ".ps1",
    ".py",
    ".pyw",
    ".rb",
    ".sh",
    ".ts",
}
_SENSITIVE_NAMES = {
    ".env",
    "credentials",
    "credentials.json",
    "id_ed25519",
    "id_rsa",
}
_SENSITIVE_SUFFIXES = {".key", ".p12", ".pem", ".pfx"}


@dataclass(frozen=True, slots=True)
class ReviewedFile:
    """审批模型实际看过的完整文件及其内容摘要。"""

    path: Path
    relative_path: str
    sha256: str


def collect_command_review_context(
    argv: list[str],
    cwd: Path,
    workspace: Path,
) -> tuple[dict[str, Any], tuple[ReviewedFile, ...]]:
    """收集命令显式引用的工作区脚本文本。

    这里只读取 argv 中直接出现的、位于工作区内的小型文本脚本。不会解析
    import、模块搜索路径、shell 展开或配置文件，以免证据收集本身扩大权限面。
    """
    root = workspace.resolve()
    resolved_cwd = cwd.resolve()
    files: list[dict[str, Any]] = []
    reviewed: list[ReviewedFile] = []
    seen: set[Path] = set()

    for argument in argv[1:]:
        if len(files) >= _MAX_EVIDENCE_FILES:
            break
        candidate = _resolve_script_argument(argument, resolved_cwd, root)
        if candidate is None or candidate in seen:
            continue
        seen.add(candidate)
        relative_path = candidate.relative_to(root).as_posix()
        entry: dict[str, Any] = {
            "argument": argument,
            "path": relative_path,
        }
        if _is_sensitive(candidate):
            entry["status"] = "omitted_sensitive_file"
            files.append(entry)
            continue
        try:
            size = candidate.stat().st_size
        except OSError as exc:
            entry.update(
                status="unreadable",
                error=f"{type(exc).__name__}: {exc}",
            )
            files.append(entry)
            continue
        entry["size_bytes"] = size
        if size > _MAX_SCRIPT_BYTES:
            entry.update(
                status="omitted_too_large",
                limit_bytes=_MAX_SCRIPT_BYTES,
            )
            files.append(entry)
            continue
        try:
            raw = candidate.read_bytes()
            if b"\0" in raw:
                raise ValueError("文件包含 NUL 字节，不是可审查的文本脚本")
            content = raw.decode("utf-8-sig")
        except (OSError, UnicodeError, ValueError) as exc:
            entry.update(
                status="unreadable_text",
                error=f"{type(exc).__name__}: {exc}",
            )
            files.append(entry)
            continue
        digest = sha256(raw).hexdigest()
        entry.update(
            status="complete",
            sha256=digest,
            content=content,
        )
        files.append(entry)
        reviewed.append(ReviewedFile(candidate, relative_path, digest))

    context: dict[str, Any] = {
        "workspace": str(root),
        "resolved_cwd": str(resolved_cwd),
        "evidence_policy": (
            "只包含 argv 直接引用的工作区内小型文本脚本；不包含用户消息，"
            "也不递归解析 import、依赖、动态加载或 shell 展开。"
        ),
        "referenced_scripts": files,
    }
    if len(seen) > len(files):
        context["evidence_limit_reached"] = True
    return context, tuple(reviewed)


def changed_reviewed_files(reviewed: tuple[ReviewedFile, ...]) -> list[str]:
    """返回审批后内容已经变化、消失或不可读的文件。"""
    changed: list[str] = []
    for item in reviewed:
        try:
            current = sha256(item.path.read_bytes()).hexdigest()
        except OSError:
            changed.append(item.relative_path)
            continue
        if current != item.sha256:
            changed.append(item.relative_path)
    return changed


def _resolve_script_argument(
    argument: str,
    cwd: Path,
    workspace: Path,
) -> Path | None:
    """把一个显式脚本参数解析为工作区内的普通文件。"""
    if not argument or argument.startswith("-"):
        return None
    raw = Path(argument)
    if raw.suffix.casefold() not in _SCRIPT_SUFFIXES:
        return None
    try:
        candidate = (raw if raw.is_absolute() else cwd / raw).resolve()
        candidate.relative_to(workspace)
    except (OSError, ValueError):
        return None
    if not candidate.is_file():
        return None
    return candidate


def _is_sensitive(path: Path) -> bool:
    """避免把显式凭据文件内容复制给审批模型。"""
    name = path.name.casefold()
    return (
        name in _SENSITIVE_NAMES
        or name.startswith(".env.") and name != ".env.example"
        or path.suffix.casefold() in _SENSITIVE_SUFFIXES
    )
