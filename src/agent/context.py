"""Agent 层的上下文窗口协调器。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.context.compact import CompactResult, compact_history
from src.context.history import History, estimate_tokens
from src.context.normalize import normalize_history

DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000
"""默认模型上下文窗口，与上游 DeepSeek 适配器声明的容量一致。"""

DEFAULT_COMPACT_RATIO = 0.8
"""默认压缩触发比例；保留区之外按比例提前压缩。"""

DEFAULT_COMPACT_HEADROOM_TOKENS = 65_536
"""默认压力余量；窗口较小时防止输出预留挤爆请求。"""

DEFAULT_COMPACT_KEEP_RECENT = 16
"""默认逐字保留的最近历史项数量。"""


@dataclass(slots=True)
class ContextWindow:
    """把历史记录与自动压缩阈值组合成一个明确边界。"""

    history: History
    max_tokens: int = DEFAULT_CONTEXT_WINDOW_TOKENS
    compact_ratio: float = DEFAULT_COMPACT_RATIO
    keep_recent: int = DEFAULT_COMPACT_KEEP_RECENT
    headroom_tokens: int = DEFAULT_COMPACT_HEADROOM_TOKENS

    def __post_init__(self) -> None:
        """在会话开始前校验阈值参数。"""
        if self.max_tokens <= 0:
            raise ValueError("context_window_tokens 必须大于 0")
        if not 0 < self.compact_ratio < 1:
            raise ValueError("compact_ratio 必须落在 (0, 1) 区间")
        if self.keep_recent < 1:
            raise ValueError("compact_keep_recent 必须至少为 1")
        if self.headroom_tokens < 0:
            raise ValueError("compact_headroom_tokens 不能为负数")

    @property
    def effective_headroom_tokens(self) -> int:
        """返回实际生效的压力余量，最多占窗口的一半。

        默认余量按大窗口（百万级）设定；窗口较小时直接减去余量会把压力
        预算压成零或负数，因此这里封顶到窗口的一半，让阈值始终为正。
        """
        return min(self.headroom_tokens, self.max_tokens // 2)

    @property
    def compact_threshold(self) -> int:
        """返回压缩触发阈值，取窗口比例与压力预算的较小值。

        与上游一致：窗口比例先到就按比例压缩；窗口较小时，压力预算
        （窗口减去生效余量）会先到，从而给输出留出余量。
        """
        return min(
            int(self.max_tokens * self.compact_ratio),
            self.max_tokens - self.effective_headroom_tokens,
        )

    @property
    def should_compact(self) -> bool:
        """判断是否到达自动压缩阈值。"""
        return self.history.estimated_tokens >= self.compact_threshold

    def request_should_compact(
        self,
        *,
        instructions: str,
        history: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> bool:
        """按真正发送的请求信封判断上下文压力。"""
        return estimate_tokens({
            "instructions": instructions,
            "input": history,
            "tools": tools,
        }) >= self.compact_threshold

    def compact(self) -> CompactResult:
        """压缩当前历史并原地替换。

        Returns:
            压缩详情。
        """
        result = compact_history(self.history.snapshot(), self.keep_recent)
        self.history.replace(result.items)
        return result

    def model_input(self) -> list[dict[str, Any]]:
        """返回可安全交给模型的历史副本。

        Returns:
            Responses API 输入项。
        """
        return normalize_history(self.history.snapshot())
