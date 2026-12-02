"""提供学习级 Codex 技能发现与按需指令加载能力。"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import frontmatter


_MAX_DISCOVERED_SKILLS = 256
_MAX_SKILL_FILE_BYTES = 1024 * 1024
_MAX_INVENTORY_CHARACTERS = 32 * 1024


def builtin_skills_root() -> Path:
    """返回随当前项目提供的基础技能根目录。

    Returns:
        项目根目录下的 ``skills`` 路径。
    """
    return Path(__file__).resolve().parents[2] / "skills"


@dataclass(frozen=True, slots=True)
class Skill:
    """保存一个 ``SKILL.md`` 文件的元数据与完整指令。"""

    name: str
    description: str
    path: Path
    instructions: str


class SkillCatalog:
    """先发现技能元数据，再按需加载完整指令。

    该设计对应 Codex 的渐进式披露不变量：模型先看到精简清单，仅在选中技能后
    才注入其完整正文。
    """

    def __init__(self, skills: Iterable[Skill] = ()) -> None:
        self._skills = {skill.name: skill for skill in skills}

    @classmethod
    def discover(cls, roots: Iterable[Path]) -> "SkillCatalog":
        """递归发现可信根目录下的 ``SKILL.md`` 文件。

        Args:
            roots: 允许扫描的可信根目录集合。

        Returns:
            包含去重后技能的目录对象。
        """
        skills: list[Skill] = []
        seen: set[str] = set()
        for root in roots:
            resolved = root.resolve()
            if not resolved.is_dir():
                continue
            candidates = heapq.nsmallest(
                _MAX_DISCOVERED_SKILLS,
                (
                    path
                    for path in resolved.rglob("*")
                    if path.is_file() and path.name.casefold() == "skill.md"
                ),
                key=lambda path: str(path).casefold(),
            )
            for path in candidates:
                try:
                    path.resolve().relative_to(resolved)
                except ValueError:
                    continue
                try:
                    skill = _parse_skill(path)
                except (OSError, UnicodeError, ValueError):
                    continue
                if skill.name not in seen:
                    skills.append(skill)
                    seen.add(skill.name)
        return cls(skills)

    def list(self) -> tuple[Skill, ...]:
        """按确定性的名称顺序返回技能。

        Returns:
            按名称排序的技能元组。
        """
        return tuple(self._skills[name] for name in sorted(self._skills))

    def get(self, name: str) -> Skill:
        """根据精确的公开名称解析技能。

        Args:
            name: 技能的公开名称。

        Returns:
            匹配的技能。

        Raises:
            KeyError: 指定技能不存在。
        """
        try:
            return self._skills[name]
        except KeyError as exc:
            raise KeyError(f"技能不存在：{name}") from exc

    def inventory_text(self) -> str:
        """渲染模型可见元数据，但不提前注入技能正文。

        Returns:
            可放入模型上下文的技能清单文本。
        """
        if not self._skills:
            return ""
        lines = ["<available_skills>"]
        used = len(lines[0])
        for skill in self.list():
            line = f"- {skill.name}: {skill.description} (path: {skill.path})"
            if used + len(line) + 1 > _MAX_INVENTORY_CHARACTERS - 128:
                lines.append("- ... 技能清单已达到上下文预算，其余条目未注入 ...")
                break
            lines.append(line)
            used += len(line) + 1
        lines.append(
            "需要使用技能时，先调用 load_skill 获取完整 SKILL.md 指令。"
        )
        lines.append("</available_skills>")
        return "\n".join(lines)

    def explicitly_mentioned(self, text: str) -> tuple[Skill, ...]:
        """返回通过 Codex ``$name`` 语法显式引用的技能。

        Args:
            text: 待扫描的用户文本。

        Returns:
            按名称排序且确实存在的技能元组。
        """
        names = set(re.findall(r"(?<![\w-])\$([A-Za-z0-9_.:-]+)", text))
        return tuple(self._skills[name] for name in sorted(names) if name in self._skills)


def _parse_skill(path: Path) -> Skill:
    """通过 ``python-frontmatter`` 解析单个技能文件。

    Args:
        path: 技能文件路径。

    Returns:
        技能元数据。
    """
    if path.stat().st_size > _MAX_SKILL_FILE_BYTES:
        raise ValueError(f"SKILL.md 超过大小限制：{path}")
    text = path.read_text(encoding="utf-8")
    name = path.parent.name
    description = ""
    body = text
    try:
        document = frontmatter.loads(text)
    except Exception:
        # 非法 YAML 不应阻断其余技能发现，保持旧实现的宽容降级行为。
        document = None
    if document is not None:
        body = document.content
        raw_name = document.get("name")
        raw_description = document.get("description")
        if isinstance(raw_name, str) and raw_name.strip():
            name = raw_name.strip()
        if isinstance(raw_description, str):
            description = raw_description.strip()
    if not description:
        description = next(
            (line.lstrip("# ").strip() for line in body.splitlines() if line.strip()),
            name,
        )
    return Skill(name=name, description=description, path=path, instructions=text)
