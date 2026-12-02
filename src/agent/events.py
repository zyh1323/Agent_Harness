"""Harness 事件协议和发布订阅总线。"""

from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# 与 Codex rollout policy 一致：增量、开始通知和原始流事件仅用于实时 UI，
# 不进入默认持久化日志。事实恢复依赖完成项和 Session rollout。
_DURABLE_EVENT_TYPES = {
    "guard.repeated_tool_call",
    "item.completed",
    "model.completed",
    "session.compacted",
    "session.instructions.loaded",
    "session.instructions.warning",
    "skill.loaded",
    "tool.completed",
    "turn.completed",
    "turn.failed",
    "turn.interrupted",
    "turn.incomplete",
    "turn.started",
}


def should_persist_event(event: "AgentEvent") -> bool:
    """判断运行时事件是否属于官方风格的耐久事件集合。

    Args:
        event: 已发布的运行时事件。

    Returns:
        完成项、回合边界或恢复所需标记返回 ``True``；流式 delta 返回
        ``False``。
    """
    return event.type in _DURABLE_EVENT_TYPES  # 流式 delta 只供实时显示，不写耐久日志。


@dataclass(slots=True)
class AgentEvent:
    """Agent 对外发布的一条结构化事件。"""

    type: str
    session_id: str
    turn_id: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    sequence: int = 0
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        """转换为可 JSON 序列化的字典。

        Returns:
            完整事件字段。
        """
        return asdict(self)


EventSink = Callable[[AgentEvent], Awaitable[None]]


class EventBus:
    """把事件广播给多个异步消费者。"""

    def __init__(
        self,
        sink: EventSink | None = None,
        replay_limit: int = 2000,
        start_sequence: int = 0,
    ) -> None:
        """初始化事件总线。

        Args:
            sink: 每个事件都会调用的可选持久化或输出回调。
            replay_limit: 内存中保留的最近事件数量。
            start_sequence: 恢复会话时沿用的最后事件序号。
        """
        self._sink = sink
        self._subscribers: set[asyncio.Queue[AgentEvent]] = set()
        self._sequence = start_sequence
        self._recent: deque[AgentEvent] = deque(maxlen=max(replay_limit, 0) or None)

    async def publish(self, event: AgentEvent) -> None:
        """为事件分配序号并广播。

        Args:
            event: 待发布事件。
        """
        self._sequence += 1  # EventBus 自己维护通知流序号，与 SessionEvent 序号无关。
        event.sequence = self._sequence  # 发布前统一编号，所有消费者看到同一序号。
        if self._recent.maxlen is not None:
            self._recent.append(event)  # 仅保存有限的近期事件供新订阅者补看。
        if self._sink is not None:
            await self._sink(event)  # 先完成配置的输出/持久化，再向订阅队列广播。
        for queue in tuple(self._subscribers):
            await queue.put(event)  # 每个订阅者拥有独立队列，互不消费对方消息。

    async def subscribe(self, after_sequence: int = 0) -> AsyncIterator[AgentEvent]:
        """订阅后续事件。

        Args:
            after_sequence: 先重放序号大于该值的内存事件。

        Yields:
            按发布时间排序的事件。
        """
        queue: asyncio.Queue[AgentEvent] = asyncio.Queue()
        self._subscribers.add(queue)  # 订阅期间注册，finally 中保证解除注册。
        try:
            for event in self._recent:
                if event.sequence > after_sequence:
                    yield event  # 先补发内存中比游标新的事件。
            while True:
                yield await queue.get()  # 补发结束后持续等待实时事件。
        finally:
            self._subscribers.discard(queue)


class EventLog:
    """仅持久化官方 rollout policy 风格的完成事件。"""

    def __init__(self, path: Path) -> None:
        """初始化事件日志。

        Args:
            path: JSONL 文件路径。
        """
        self.path = path
        self._lock = asyncio.Lock()

    async def append(self, event: AgentEvent) -> None:
        """过滤瞬态事件，并以单行 JSON 追加耐久事件。

        Args:
            event: 已经分配序号的 Agent 事件。
        """
        if not should_persist_event(event):  # 高频临时事件不进入 events.jsonl。
            return
        line = json.dumps(
            event.to_dict(),
            ensure_ascii=False,
            separators=(",", ":"),
        ) + "\n"
        async with self._lock:  # 防止多个异步发布者把 JSONL 行写乱。
            self.path.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(self._append_text, line)  # 同步文件 IO 移出事件循环线程。

    def read(self, after_sequence: int = 0) -> list[AgentEvent]:
        """读取并过滤持久化事件。

        Args:
            after_sequence: 只返回序号大于该值的事件。

        Returns:
            按写入顺序排列的事件。
        """
        if not self.path.exists():
            return []
        events: list[AgentEvent] = []
        with self.path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                data = json.loads(line)
                event = AgentEvent(**data)
                if event.sequence > after_sequence:  # 游标用于断线后只读取尚未处理的通知。
                    events.append(event)
        return events

    def last_sequence(self) -> int:
        """从文件尾部反向读取并返回最后一个合法序号。

        Returns:
            日志为空或不存在时返回 ``0``。
        """
        if not self.path.is_file():
            return 0
        with self.path.open("rb") as stream:
            stream.seek(0, 2)
            position = stream.tell()
            carry = b""
            while position > 0:
                block_size = min(64 * 1024, position)
                position -= block_size
                stream.seek(position)
                chunk = stream.read(block_size) + carry
                lines = chunk.split(b"\n")
                candidates = lines if position == 0 else lines[1:]
                for line in reversed(candidates):
                    if not line.strip():
                        continue
                    try:
                        return int(json.loads(line).get("sequence", 0))  # 从尾部找到首条合法记录即结束。
                    except (
                        UnicodeDecodeError,
                        TypeError,
                        ValueError,
                        json.JSONDecodeError,
                    ):
                        continue
                carry = lines[0]
        return 0

    def _append_text(self, text: str) -> None:
        """执行同步追加写入。"""
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(text)


def combine_sinks(*sinks: EventSink) -> EventSink:
    """把多个事件输出组合成单个回调。

    Args:
        sinks: 按顺序调用的事件输出。

    Returns:
        组合后的异步回调。
    """
    async def combined(event: AgentEvent) -> None:
        """按声明顺序调用全部事件输出。"""
        for sink in sinks:
            await sink(event)  # 保持声明顺序；前一个失败时不假装后续输出已成功。

    return combined
