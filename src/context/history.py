"""模型可见历史记录。"""

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any, Iterable


def estimate_tokens(value: Any) -> int:
    """用统一保守规则估算任意模型请求片段。"""
    serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    ascii_chars = sum(1 for character in serialized if ord(character) < 128)
    non_ascii_chars = len(serialized) - ascii_chars
    return max(1, (ascii_chars + 3) // 4 + non_ascii_chars)


class History:
    """维护 Responses API 输入项，并隔离可变状态。"""

    def __init__(self, items: Iterable[dict[str, Any]] | None = None) -> None:
        """初始化历史记录。

        Args:
            items: 可选的初始响应项。
        """
        self._items = deepcopy(list(items or []))

    def append(self, item: dict[str, Any]) -> None:
        """追加一个历史项。

        Args:
            item: Responses API 兼容的输入或输出项。
        """
        self._items.append(deepcopy(item))

    def extend(self, items: Iterable[dict[str, Any]]) -> None:
        """按顺序追加多个历史项。

        Args:
            items: 待追加的输入或输出项。
        """
        self._items.extend(deepcopy(list(items)))

    def replace(self, items: Iterable[dict[str, Any]]) -> None:
        """完整替换当前历史。

        Args:
            items: 新的历史项序列。
        """
        self._items = deepcopy(list(items))

    def snapshot(self) -> list[dict[str, Any]]:
        """返回用于模型采样的隔离副本。

        Returns:
            历史项深拷贝。
        """
        return deepcopy(self._items)

    @property
    def estimated_tokens(self) -> int:
        """保守估算当前历史占用的 token 数。

        ASCII 文本按约四字符一个 token 计算；CJK、emoji 等非 ASCII
        字符至少按一个 token 计算，避免旧的统一 ``len / 4`` 在中文项目中
        严重低估上下文。
        """
        return estimate_tokens(self._items)

    def __len__(self) -> int:
        """返回历史项数量。"""
        return len(self._items)
