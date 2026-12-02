"""按所有权和稳定序位组装系统提示词。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PromptSection:
    """一段由明确子系统拥有的提示词。"""

    name: str
    order: int
    owner: str
    text: str


class PromptAssembler:
    """拒绝重名段，并按序位与名称确定性组装提示词。"""

    def __init__(self) -> None:
        """创建空段注册表。"""
        self._sections: dict[str, PromptSection] = {}

    def register(self, section: PromptSection) -> None:
        """注册一段提示词。

        Args:
            section: 包含稳定名称、序位、所有者和正文的段。

        Raises:
            ValueError: 名称、所有者或正文为空，或名称重复时抛出。
        """
        if not section.name.strip() or not section.owner.strip():
            raise ValueError("提示词段名称和所有者不能为空")
        if not section.text.strip():
            return
        if section.name in self._sections:
            raise ValueError(f"提示词段名称冲突：{section.name}")
        self._sections[section.name] = section

    def render(self) -> str:
        """按 ``order``、``name`` 稳定排序并拼接正文。"""
        sections = sorted(
            self._sections.values(),
            key=lambda section: (section.order, section.name),
        )
        return "\n\n".join(section.text.strip() for section in sections)
