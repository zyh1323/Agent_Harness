"""项目级 AGENTS.md 指令发现与组装。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_PROJECT_DOC = "AGENTS.md"
LOCAL_PROJECT_DOC = "AGENTS.override.md"
PROJECT_DOC_SEPARATOR = "\n\n--- project-doc ---\n\n"


@dataclass(frozen=True, slots=True)
class ProjectInstructions:
    """一次项目指令发现的结果。"""

    text: str = ""
    sources: tuple[Path, ...] = ()
    truncated: bool = False

    def as_user_message(self, directory: Path | None = None) -> dict[str, str] | None:
        """按上游 contextual user fragment 格式渲染项目指令。"""
        if not self.text.strip():
            return None
        suffix = f" for {directory}" if directory is not None else ""
        return {
            "role": "user",
            "content": (
                f"# AGENTS.md instructions{suffix}\n\n"
                f"<INSTRUCTIONS>\n{self.text}\n</INSTRUCTIONS>"
            ),
        }


def load_project_instructions(
    workspace: Path,
    cwd: Path | None = None,
    *,
    max_bytes: int = 32 * 1024,
    fallback_filenames: Iterable[str] = (),
    project_root_markers: Iterable[str] = (".git",),
) -> ProjectInstructions:
    """从最近项目根到 cwd 分层加载项目指令。

    每一级目录优先使用 ``AGENTS.override.md``，其次使用 ``AGENTS.md``，
    再尝试只包含文件名的 fallback。项目根是从 cwd 向上找到的最近标记；
    找不到标记时只检查 cwd。workspace 是本 Python harness 的沙箱上界。
    """
    root = workspace.resolve()
    selected_cwd = (cwd or root).resolve()
    try:
        selected_cwd.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"AGENTS.md 搜索目录越过 workspace：{selected_cwd}") from exc

    filenames = [LOCAL_PROJECT_DOC, DEFAULT_PROJECT_DOC]
    for raw_name in fallback_filenames:
        name = str(raw_name).strip()
        if (
            name
            and name not in filenames
            and name not in {".", ".."}
            and not any(character in name for character in ("/", "\\", ":", "\0"))
        ):
            filenames.append(name)

    markers = tuple(name for name in project_root_markers if str(name).strip())
    project_root: Path | None = None
    if markers:
        cursor = selected_cwd
        while True:
            if any((cursor / marker).exists() for marker in markers):
                project_root = cursor
                break
            if cursor == root:
                break
            cursor = cursor.parent

    directories: list[Path] = [selected_cwd]
    if project_root is not None:
        directories = []
        cursor = selected_cwd
        while True:
            directories.append(cursor)
            if cursor == project_root:
                break
            cursor = cursor.parent
        directories.reverse()

    remaining = max(max_bytes, 0)
    chunks: list[str] = []
    sources: list[Path] = []
    truncated = False
    for directory in directories:
        selected: Path | None = None
        for filename in filenames:
            candidate = directory / filename
            if candidate.is_file():
                resolved_candidate = candidate.resolve()
                try:
                    resolved_candidate.relative_to(root)
                except ValueError:
                    # 仓库内的 AGENTS.md 可能是指向宿主机文件的符号链接；
                    # 项目指令会自动进入模型上下文，因此必须在读取前拒绝越界。
                    continue
                selected = resolved_candidate
                break
        if selected is None:
            continue
        if remaining == 0:
            truncated = True
            break
        data = selected.read_bytes()
        if len(data) > remaining:
            data = data[:remaining]
            truncated = True
        text = data.decode("utf-8", errors="replace").strip()
        if text:
            chunks.append(text)
            sources.append(selected)
        remaining -= len(data)
    return ProjectInstructions(
        text=PROJECT_DOC_SEPARATOR.join(chunks),
        sources=tuple(sources),
        truncated=truncated,
    )

