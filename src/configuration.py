"""统一解析项目运行配置文件的位置。"""

from __future__ import annotations

import os
from pathlib import Path


CONFIG_DIRECTORY = "config"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def find_config_file(
    filename: str,
    *,
    workspace: Path | None = None,
    explicit: Path | None = None,
    environment_variable: str | None = None,
) -> Path | None:
    """按显式路径、环境变量、项目根目录、workspace 的顺序查找配置。"""
    environment_path: Path | None = None
    if environment_variable:
        environment_value = os.getenv(environment_variable, "").strip()
        if environment_value:
            environment_path = Path(environment_value)
    candidates = [
        explicit,
        environment_path,
        PROJECT_ROOT / CONFIG_DIRECTORY / filename,
        workspace / CONFIG_DIRECTORY / filename if workspace is not None else None,
    ]
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate is None:
            continue
        path = candidate.expanduser().resolve()
        if path in seen:
            continue
        seen.add(path)
        if path.is_file():
            return path
    return None


def default_project_config_path(filename: str) -> Path:
    """返回项目配置目录中某个文件的规范默认路径。"""
    return (PROJECT_ROOT / CONFIG_DIRECTORY / filename).resolve()
