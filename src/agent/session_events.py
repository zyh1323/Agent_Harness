"""会话事件模型、JSONL 存储与纯函数投影。

本模块是 harness 的"格式与算法"层，回答三个问题：

1. **一条事实长什么样** —— ``SessionEvent``：不可变、可无损 JSON 序列化；
2. **事实怎么落盘、怎么读回** —— ``SessionEventStore``：生命周期单写者租约、
   内存序号游标 + ``fsync``，读取时 fail-closed 校验；
3. **事实怎么变成"当前状态"** —— ``project_session``：一个不读文件、不看
   时钟、不调模型的纯函数。

配套的分工边界（容易混淆，值得先记住）：``session.py`` 负责"状态与编排"
（现在有几个回合、转向队列、何时写快照），本模块负责"格式与算法"
（事件字段、JSONL 编解码、投影）。同一份事件流永远投影出同一份状态，这是
整个事件溯源设计的地基。
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# 两个版本号含义不同，不要混用：
# * SESSION_EVENT_VERSION —— 内存中 SessionEvent 这个数据类自身的结构版本，
#   读取时要求"严格相等"，不做向前兼容（见 from_dict）。
# * SESSION_FORMAT_VERSION —— 写盘 JSONL 的传输层格式版本，支持通过
#   ROLLOUT_MIGRATORS 逐级升级。
SESSION_EVENT_VERSION = 1
SESSION_FORMAT_VERSION = 1
RolloutMigrator = Callable[[dict[str, Any]], dict[str, Any]]
ROLLOUT_MIGRATORS: dict[int, RolloutMigrator] = {}
"""``vN -> vN+1`` 的迁移器注册表。

⚠️ 当前是**空字典**：迁移框架搭好了但从未真正跑过。一旦把
``SESSION_FORMAT_VERSION`` 改成 2 而这里没有注册 v1->v2，旧会话会直接
读不出来（这是刻意的 fail-closed，不是缺陷）。
"""

LEGACY_IGNORABLE_EVENT_TYPES = {
    "tool.execution.checkpointed",
}
"""已知的历史事件类型：读取时降级为 ``event.ignored`` 并保留原始载荷。"""


class SessionAlreadyOwnedError(RuntimeError):
    """会话已经被当前进程或另一个进程以写模式打开。"""


_LEASE_REGISTRY_LOCK = threading.Lock()
_LEASE_REGISTRY: set[Path] = set()
"""补足 OS 文件锁的进程内语义，保证同一进程也只能有一个写者。"""


class SessionWriteLease:
    """在整个可写 Session 生命周期内持有的非阻塞独占租约。"""

    def __init__(self, event_path: Path) -> None:
        self.lock_path = event_path.with_suffix(event_path.suffix + ".lock").resolve()
        self._stream: Any | None = None
        self._registered = False

    def acquire(self) -> None:
        """立即取得独占租约；已有写者时直接失败而不是排队。"""
        with _LEASE_REGISTRY_LOCK:
            if self.lock_path in _LEASE_REGISTRY:
                raise SessionAlreadyOwnedError(
                    f"会话正在被当前进程中的另一个 Session 使用：{self.lock_path}"
                )
            _LEASE_REGISTRY.add(self.lock_path)
            self._registered = True
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.lock_path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                stream.seek(0, os.SEEK_END)
                if stream.tell() == 0:
                    stream.write(b"0")
                    stream.flush()
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            stream.close()
            self._unregister()
            raise SessionAlreadyOwnedError(
                f"会话正在被另一个进程使用：{self.lock_path}"
            ) from exc
        self._stream = stream

    def release(self) -> None:
        """释放租约；锁文件保留，但其中的 ``0`` 不表示占用状态。"""
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                if os.name == "nt":
                    import msvcrt

                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            finally:
                stream.close()
        self._unregister()

    def _unregister(self) -> None:
        """从进程内租约表移除当前路径。"""
        if self._registered:
            with _LEASE_REGISTRY_LOCK:
                _LEASE_REGISTRY.discard(self.lock_path)
            self._registered = False


def migrate_rollout_record(value: dict[str, Any]) -> dict[str, Any]:
    """通过相邻版本迁移链把 rollout 记录提升到当前格式。

    当前无旧的显式版本需要转换；历史无版本记录按 v1 读取。未来修改格式时，
    必须注册 ``vN -> vN+1`` 迁移器，不能在读取器中静默猜测。
    """
    record = deepcopy(value)
    version = int(record.get("format_version", 1))
    if version > SESSION_FORMAT_VERSION:
        raise ValueError(f"会话格式版本过新：{version}")
    while version < SESSION_FORMAT_VERSION:
        migrator = ROLLOUT_MIGRATORS.get(version)
        if migrator is None:
            raise ValueError(f"缺少会话格式 v{version} 到 v{version + 1} 的迁移器")
        record = migrator(record)
        version += 1
        record["format_version"] = version
    return record

KNOWN_SESSION_EVENT_TYPES = {
    # —— 会话边界：定义"这个线程是谁" ——
    "session.created",
    "session.seeded",
    # —— 历史变更：下面 8 种会追加历史项，见 HISTORY_APPEND_EVENT_TYPES ——
    "history.appended",
    "history.injected",
    "history.replaced",  # 唯一"替换区间"而非追加的事件，需要来源证明
    "user.message",
    "assistant.output",
    "tool.results",
    "guard.message",
    "steering.message",
    "recovery.tool_results",
    "recovery.corrupt_tail",
    # —— 用户在环与请求信封 ——
    "user.answer",
    "request.header",
    # —— 回合与步骤：只有 turn.* 会进投影，step.* 纯审计 ——
    "turn.started",
    "turn.completed",
    "turn.failed",
    "turn.interrupted",
    "turn.incomplete",
    "turn.context",
    "step.started",
    "step.completed",
    "step.retrying",
    # —— 压缩、计量与配置控制 ——
    "compaction.started",
    "compaction.completed",
    "compaction.failed",
    "token.usage",
    "memory.control.changed",
    "memory.query.rewritten",
    "memory.query.executed",
    "memory.query.read",
    "session.model.changed",
    "session.external_context.used",
    # —— 兼容占位：读到不认识但标了 ignorable 的类型时降级到这里 ——
    "event.ignored",
}

HISTORY_APPEND_EVENT_TYPES = {
    # 这 8 种只表达一件事："本条事件携带一个模型历史项 items[0]，追加到尾部。"
    # 因此它们序列化时强制 wire type = response_item，并且必须恰好带 1 个项
    # （见 SessionEvent.to_dict 与 project_session 的对应分支）。
    # history.replaced 刻意不在其中：它不是追加而是区间替换，塞进一维的
    # items 模型会被压扁，所以需要额外的 surface_op / source_event_sequences。
    "history.appended",
    "history.injected",
    "user.message",
    "assistant.output",
    "tool.results",
    "guard.message",
    "steering.message",
    "recovery.tool_results",
}


@dataclass(frozen=True, slots=True)
class SessionEvent:
    """一条不可修改、可无损 JSON 序列化的会话事实。

    ``frozen=True`` 保护的是"事实"这个身份：如果历史里的事件对象能被就地
    修改，"同样的事件流算出同样的状态"就不成立了。注意它只冻结字段的**指向**
    ——``data`` 里的 dict/list 仍然可变，真正的隔离靠读写边界上的 ``deepcopy``。

    持久化时必须过 :meth:`to_dict`：内存字段名与磁盘字段名**不是一套**，
    见该方法里的对照说明。
    """

    sequence: int
    """从 1 开始的连续序号，是本文件所有坐标系的基准。

    它同时被三处依赖，一旦出现空洞就一起失效：``source_event_sequences``
    的来源证明、``fork`` 的分叉点、``step.started`` 里"这一步用的哪版表层"。
    读取时逐行校验连续性（见 ``SessionEventStore._read_all_locked``）。
    """

    type: str
    """必须是 :data:`KNOWN_SESSION_EVENT_TYPES` 之一（或带 ignorable 标记）。"""

    session_id: str
    """事件所属会话；与文件名推断出的身份不一致时读取直接报错。"""

    data: dict[str, Any] = field(default_factory=dict)
    """载荷，必须可无损 JSON 序列化（写入前会用 allow_nan=False 试序列化）。"""

    turn_id: str | None = None
    """可选：把事件挂到某个回合。投影靠它把 turn.started 与终态配对。"""

    created_at: float = field(default_factory=time.time)
    """Unix 浮点秒；序列化成 ISO8601 毫秒（UTC，以 Z 结尾）。"""

    version: int = SESSION_EVENT_VERSION
    """内存事件结构版本；读取时要求严格相等，不做向前兼容。"""

    def to_dict(self) -> dict[str, Any]:
        """转换为 Codex rollout 风格的持久化字典。

        内存 → 磁盘的字段对照（调试时最容易踩的地方）：

        ==================  ==========================  ====================
        内存字段             磁盘字段                     换算
        ==================  ==========================  ====================
        ``sequence``        ``ordinal``                 磁盘 = 内存 - 1
        ``created_at``      ``timestamp``               浮点秒 → ISO8601
        ``type``            ``type``                    翻译成 6 种传输层类型
        ``data``            ``payload``                 按类型重新包装
        ``turn_id``         ``payload/metadata``        分类型存放
        ==================  ==========================  ====================

        6 种传输层 ``type`` 与内部事件的对应关系：``session_meta`` →
        session.created、``response_item`` → 那 8 种历史追加、``compacted`` →
        history.replaced、``turn_context`` → turn.context、``token_usage_record``
        → token.usage、``event_msg`` → 其余全部。

        Returns:
            使用 ``timestamp/ordinal/type/payload`` 外层结构的字典。
        """
        timestamp = datetime.fromtimestamp(
            self.created_at,
            tz=timezone.utc,
        ).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        record: dict[str, Any] = {
            "timestamp": timestamp,
            "ordinal": self.sequence - 1,
            "format_version": SESSION_FORMAT_VERSION,
        }
        if self.type == "session.created":
            config = deepcopy(self.data.get("config", {}))
            record.update({
                "type": "session_meta",
                "payload": {
                    "id": self.session_id,
                    "session_id": self.session_id,
                    "timestamp": timestamp,
                    "cwd": self.data.get("workspace", ""),
                    "originator": "pyharness",
                    "cli_version": "learning-harness",
                    "source": "cli",
                    "model_provider": "compatible",
                    "base_instructions": {
                        "text": str(config.get("instructions", "")),
                    },
                    "history_mode": "paginated",
                    "pyharness_config": config,
                    "memory_control": deepcopy(
                        self.data.get("memory_control", {})
                    ),
                    "created_at": self.data.get("created_at", self.created_at),
                    **{
                        key: deepcopy(value)
                        for key, value in self.data.items()
                        if key
                        not in {
                            "workspace",
                            "config",
                            "memory_control",
                            "created_at",
                        }
                    },
                },
            })
            return record
        if self.type in HISTORY_APPEND_EVENT_TYPES:
            items = self.data.get("items", [])
            if len(items) != 1:
                raise ValueError("response_item 事件必须且只能包含一个历史项")
            record.update({
                "type": "response_item",
                "payload": deepcopy(items[0]),
                "metadata": {
                    "pyharness_event_type": self.type,
                    "source": self.data.get("source", "runtime"),
                    "turn_id": self.turn_id,
                },
            })
            return record
        if self.type == "history.replaced":
            record.update({
                "type": "compacted",
                "payload": {
                    "message": str(self.data.get("summary", "")),
                    "replacement_history": deepcopy(self.data.get("items", [])),
                    "reason": self.data.get("reason", "context_compaction"),
                    "turn_id": self.turn_id,
                    "surface_op": deepcopy(self.data.get("surface_op")),
                    "source_event_sequences": deepcopy(
                        self.data.get("source_event_sequences", [])
                    ),
                },
            })
            return record
        if self.type == "turn.context":
            record.update({
                "type": "turn_context",
                "payload": {
                    "turn_id": self.turn_id,
                    **deepcopy(self.data),
                },
            })
            return record
        if self.type == "token.usage":
            record.update({
                "type": "token_usage_record",
                "payload": {
                    "turn_id": self.turn_id,
                    **deepcopy(self.data),
                },
            })
            return record
        # event_msg 是"其余全部"的兜底分支。注意这里的映射是**有损**的：
        # turn.completed / turn.failed / turn.incomplete 都翻成同一个
        # wire 层名字 "turn_complete"，所以反向读取时必须靠额外携带的
        # pyharness_event_type 字段才能还原出真实语义。这是兼容外部格式的
        # 经典代价：外层形状迎合上游，真正的语义得自带一份。
        event_names = {
            "turn.started": "turn_started",
            "turn.completed": "turn_complete",
            "turn.failed": "turn_complete",
            "turn.incomplete": "turn_complete",
            "turn.interrupted": "turn_aborted",
            "memory.control.changed": "thread_settings_applied",
        }
        record.update({
            "type": "event_msg",
            "payload": {
                "type": event_names.get(self.type, self.type.replace(".", "_")),
                "turn_id": self.turn_id,
                "pyharness_event_type": self.type,
                **deepcopy(self.data),
            },
        })
        return record

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
        *,
        default_session_id: str | None = None,
    ) -> "SessionEvent":
        """从持久化字典恢复事件。

        识别两种格式的判据是"这一行有没有 ``sequence`` 键"：没有就说明它是
        磁盘上的 rollout 记录（``ordinal``），先过迁移链再解析；有就直接
        按内存结构读取（兼容早期版本写的文件）。

        Args:
            value: JSONL 中的一行对象。

        Returns:
            完成基础版本校验的事件。
        """
        if "sequence" not in value:
            return cls._from_rollout_dict(
                migrate_rollout_record(value),
                default_session_id,
            )
        version = int(value.get("version", 1))
        if version != SESSION_EVENT_VERSION:
            raise ValueError(f"不支持的 SessionEvent 版本：{version}")
        event_type = str(value["type"])
        data = deepcopy(dict(value.get("data", {})))
        if event_type in LEGACY_IGNORABLE_EVENT_TYPES:
            data = {"event_type": event_type, "payload": data}
            event_type = "event.ignored"
        if event_type not in KNOWN_SESSION_EVENT_TYPES:
            if not bool(value.get("ignorable", False)):
                raise ValueError(f"不支持且不可忽略的 SessionEvent 类型：{event_type}")
            event_type = "event.ignored"
        return cls(
            sequence=int(value["sequence"]),
            type=event_type,
            session_id=str(value["session_id"]),
            data=data,
            turn_id=(
                str(value["turn_id"])
                if value.get("turn_id") is not None
                else None
            ),
            created_at=float(value.get("created_at", time.time())),
            version=version,
        )

    @classmethod
    def _from_rollout_dict(
        cls,
        value: dict[str, Any],
        default_session_id: str | None,
    ) -> "SessionEvent":
        """从官方风格 rollout 外层结构恢复内部事件。"""
        wire_type = str(value["type"])
        payload = deepcopy(dict(value.get("payload", {})))
        metadata = dict(value.get("metadata", {}))
        # 只有 session_meta 的 id 表示会话。其他记录的 id 可能是压缩、
        # 工具或消息标识，不能覆盖所属 JSONL 文件提供的会话身份。
        session_id = str(
            payload.get("session_id")
            or (
                payload.get("id")
                if wire_type == "session_meta"
                else None
            )
            or default_session_id
            or ""
        )
        if not session_id:
            raise ValueError("rollout 记录缺少会话标识")
        if wire_type == "session_meta":
            event_type = "session.created"
            data = {
                "workspace": payload.get("cwd", ""),
                "config": payload.get("pyharness_config", {}),
                "memory_control": payload.get("memory_control", {}),
                "created_at": payload.get("created_at"),
                **{
                    key: item
                    for key, item in payload.items()
                    if key
                    not in {
                        "id",
                        "session_id",
                        "timestamp",
                        "cwd",
                        "originator",
                        "cli_version",
                        "source",
                        "model_provider",
                        "base_instructions",
                        "history_mode",
                        "pyharness_config",
                        "memory_control",
                        "created_at",
                    }
                },
            }
            turn_id = None
        elif wire_type == "response_item":
            event_type = str(
                metadata.get("pyharness_event_type", "history.appended")
            )
            data = {
                "items": [payload],
                "source": metadata.get("source", "rollout"),
            }
            turn_id = metadata.get("turn_id")
        elif wire_type == "compacted":
            event_type = "history.replaced"
            data = {
                "items": payload.get("replacement_history", []),
                "summary": payload.get("message", ""),
                "reason": payload.get("reason", "context_compaction"),
                "surface_op": payload.get("surface_op"),
                "source_event_sequences": payload.get(
                    "source_event_sequences", []
                ),
            }
            turn_id = payload.get("turn_id")
        elif wire_type == "turn_context":
            event_type = "turn.context"
            turn_id = payload.pop("turn_id", None)
            data = payload
        elif wire_type == "token_usage_record":
            event_type = "token.usage"
            turn_id = payload.pop("turn_id", None)
            data = payload
        elif wire_type == "event_msg":
            event_type = str(
                payload.pop("pyharness_event_type", "")
                or {
                    "turn_started": "turn.started",
                    "turn_complete": "turn.completed",
                    "turn_aborted": "turn.interrupted",
                    "thread_settings_applied": "memory.control.changed",
                }.get(str(payload.get("type", "")), str(payload.get("type", "")))
            )
            payload.pop("type", None)
            turn_id = payload.pop("turn_id", None)
            data = payload
        else:
            if bool(value.get("ignorable", False)):
                event_type = "event.ignored"
                data = {"wire_type": wire_type, "payload": payload}
                turn_id = None
            else:
                raise ValueError(f"不支持的 rollout 记录类型：{wire_type}")
        if event_type not in KNOWN_SESSION_EVENT_TYPES:
            ignorable = bool(value.get("ignorable", False))
            if not ignorable:
                raise ValueError(f"不支持且不可忽略的会话事件类型：{event_type}")
            original_event_type = event_type
            event_type = "event.ignored"
            data = {"event_type": original_event_type, "payload": data}
        raw_timestamp = str(value.get("timestamp", ""))
        created_at = datetime.fromisoformat(
            raw_timestamp.replace("Z", "+00:00")
        ).timestamp()
        return cls(
            sequence=int(value["ordinal"]) + 1,
            type=event_type,
            session_id=session_id,
            data=data,
            turn_id=str(turn_id) if turn_id is not None else None,
            created_at=created_at,
        )


@dataclass(slots=True)
class SessionProjection:
    """由事件流计算出的当前会话状态。"""

    history: list[dict[str, Any]] = field(default_factory=list)
    history_sources: list[str] = field(default_factory=list)
    surface_sequences: list[int] = field(default_factory=list)
    turns: list[dict[str, Any]] = field(default_factory=list)
    user_answers: list[dict[str, Any]] = field(default_factory=list)
    request_header: dict[str, Any] = field(default_factory=dict)
    delegation_depth: int = 0
    parent_session_id: str | None = None
    memory_control: dict[str, bool] = field(
        default_factory=lambda: {"use_memories": True, "generate_memories": True}
    )
    used_external_context: bool = False
    status: str = "idle"
    model: str | None = None
    instructions: str | None = None
    _turn_indexes: dict[str, int] = field(default_factory=dict, repr=False)


def apply_session_event(
    projection: SessionProjection,
    event: SessionEvent,
) -> None:
    """把一条新事件增量折叠进已有投影。"""
    data = event.data
    if event.type == "session.created":
        config = data.get("config", {})
        if isinstance(config, dict):
            model = config.get("model")
            instructions = config.get("instructions")
            projection.model = str(model) if model is not None else None
            projection.instructions = (
                str(instructions) if instructions is not None else None
            )
        projection.delegation_depth = max(int(data.get("delegation_depth", 0)), 0)
        parent_id = data.get("parent_session_id")
        projection.parent_session_id = str(parent_id) if parent_id else None
        projection.memory_control = deepcopy(
            data.get("memory_control", projection.memory_control)
        )
        projection.history = deepcopy(data.get("history", []))
        projection.history_sources = ["legacy_session" for _ in projection.history]
        projection.surface_sequences = [event.sequence] * len(projection.history)
        projection.turns = deepcopy(data.get("turns", []))
        projection.user_answers = deepcopy(data.get("user_answers", []))
        projection.used_external_context = bool(
            data.get("used_external_context", False)
        )
        projection._turn_indexes = {
            str(turn["id"]): index
            for index, turn in enumerate(projection.turns)
            if turn.get("id")
        }
    elif event.type == "session.seeded":
        projection.delegation_depth = max(
            projection.delegation_depth,
            int(data.get("delegation_depth", projection.delegation_depth)),
        )
        projection.history = deepcopy(data.get("history", []))
        seeded_sources = data.get("history_sources", [])
        projection.history_sources = (
            [str(item) for item in seeded_sources]
            if isinstance(seeded_sources, list)
            and len(seeded_sources) == len(projection.history)
            else ["session_seed" for _ in projection.history]
        )
        projection.surface_sequences = [event.sequence] * len(projection.history)
        projection.turns = deepcopy(data.get("turns", []))
        projection.user_answers = deepcopy(data.get("user_answers", []))
        projection.memory_control = deepcopy(
            data.get("memory_control", projection.memory_control)
        )
        projection.used_external_context = bool(
            data.get("used_external_context", False)
        )
        projection._turn_indexes = {
            str(turn["id"]): index
            for index, turn in enumerate(projection.turns)
            if turn.get("id")
        }
    elif event.type in HISTORY_APPEND_EVENT_TYPES:
        appended = deepcopy(data.get("items", []))
        projection.history.extend(appended)
        projection.history_sources.extend(
            [str(data.get("source", event.type))] * len(appended)
        )
        projection.surface_sequences.extend([event.sequence] * len(appended))
    elif event.type == "history.replaced":
        replacement = deepcopy(data.get("items", []))
        surface_op = data.get("surface_op")
        if not isinstance(surface_op, dict):
            projection.history = replacement
            projection.history_sources = [
                str(data.get("reason", "context_compaction"))
                for _ in replacement
            ]
            projection.surface_sequences = [event.sequence] * len(replacement)
            return
        start = int(surface_op.get("start", -1))
        end = int(surface_op.get("end", -1))
        if start < 0 or end < start or end > len(projection.history):
            raise ValueError(
                f"非法 surface 替换范围：{start}:{end}/{len(projection.history)}"
            )
        expected_sources = projection.surface_sequences[start:end]
        actual_sources = [
            int(value) for value in data.get("source_event_sequences", [])
        ]
        if actual_sources and actual_sources != expected_sources:
            raise ValueError(
                "surface 替换来源与当前投影不一致："
                f"期望 {expected_sources}，实际 {actual_sources}"
            )
        projection.history[start:end] = replacement
        projection.history_sources[start:end] = [
            str(data.get("reason", "context_compaction"))
            for _ in replacement
        ]
        projection.surface_sequences[start:end] = [event.sequence] * len(replacement)
    elif event.type == "request.header":
        projection.request_header = deepcopy(data)
    elif event.type == "user.answer":
        projection.user_answers.append(deepcopy(data))
    elif event.type == "turn.started" and event.turn_id is not None:
        projection._turn_indexes[event.turn_id] = len(projection.turns)
        projection.turns.append({
            "id": event.turn_id,
            "status": "running",
            "input": str(data.get("input", "")),
            "output": "",
            "error": None,
        })
        projection.status = "running"
    elif event.type in {
        "turn.completed",
        "turn.interrupted",
        "turn.failed",
        "turn.incomplete",
    } and event.turn_id is not None:
        index = projection._turn_indexes.get(event.turn_id)
        if index is not None:
            record = projection.turns[index]
            terminal = event.type.removeprefix("turn.")
            record.update(
                status=terminal,
                output=str(data.get("output", record.get("output", ""))),
                error=data.get("error"),
            )
            if "usage" in data:
                record["usage"] = deepcopy(data["usage"])
            projection.status = "failed" if terminal == "failed" else "idle"
    elif event.type == "memory.control.changed":
        projection.memory_control.update({
            key: bool(value)
            for key, value in data.items()
            if key in {"use_memories", "generate_memories"}
        })
    elif event.type == "session.model.changed":
        projection.model = str(data["model"])
        projection.instructions = str(data["instructions"])
    elif event.type == "session.external_context.used":
        projection.used_external_context = True


class SessionEventStore:
    """使用生命周期写租约和连续序号保存会话事件。

    并发保护共三层，各防一类问题（缺一层就会出现静默的数据损坏）：

    ==========  ==========================================  ====================
    层次         手段                                         防的是
    ==========  ==========================================  ====================
    进程内线程    ``threading.RLock``                          同进程多线程同时追加
    跨进程        生命周期写租约 ``<log>.lock``                两个进程写同一会话
    逻辑层        启动时初始化、追加后推进的序号游标             同一写者内部乱序
    ==========  ==========================================  ====================

    读取策略是 **fail-closed**：任何一行解析失败、序号不连续、会话身份不匹配
    都直接抛错，不做"跳过坏行继续读"。这是刻意的——静默丢一条事件会让会话被
    重建成"看起来正常但实际是错的"状态，比直接报错危险得多。

    对照 ``agent/events.py`` 的 ``EventLog``：那边是给 UI 看的派生日志，读取时
    遇到坏行会 ``continue`` 跳过。**UI 事件可以丢，事实不能猜。**
    """

    def __init__(
        self,
        path: Path,
        session_id: str,
        *,
        acquire_writer: bool = False,
    ) -> None:
        """初始化事件存储。

        Args:
            path: JSONL 文件路径。
            session_id: 该文件唯一允许的会话标识。
        """
        self.path = path
        self.session_id = session_id
        self._lock = threading.RLock()
        self._write_lease: SessionWriteLease | None = None
        self.recovered_tail: dict[str, Any] | None = None
        # 三态字段：文件不存在或为空 → 0（确定"还没有事件"）；
        # 文件非空 → None（"还不知道最后一条是几号"，必须读一次磁盘才能确定）。
        self._last_sequence: int | None = (  # None 表示非空旧文件尚未扫描到末序号。
            0 if not path.is_file() or path.stat().st_size == 0 else None
        )
        if acquire_writer:
            self.acquire_write_lease()

    def acquire_write_lease(self) -> None:
        """取得并持有会话级写租约，直到 :meth:`close` 被调用。"""
        with self._lock:
            if self._write_lease is not None:
                return
            lease = SessionWriteLease(self.path)
            lease.acquire()
            self._write_lease = lease

    def close(self) -> None:
        """释放生命周期写租约；可重复调用。"""
        with self._lock:
            lease = self._write_lease
            self._write_lease = None
            if lease is not None:
                lease.release()

    def durability_barrier(self, *, expected_sequence: int) -> None:
        """确认当前写者此前追加的事件已经耐久化到指定序号。

        ``append_many`` 在推进 ``_last_sequence`` 前已经完成 ``flush + fsync``，
        因此这里不需要重写事件，更不需要生成 JSON 快照。取得同一把存储锁并
        核对游标，就能建立“此前追加先于后续副作用”的同步边界。

        Args:
            expected_sequence: 调用方内存投影当前应对应的最后事件序号。

        Raises:
            RuntimeError: 当前对象不是写者，或存储游标与投影不一致。
        """
        with self._lock:
            if self._write_lease is None:
                raise RuntimeError("只读事件存储不能建立写入耐久性屏障")
            if self._last_sequence is None:
                self._read_all_locked()
            actual_sequence = int(self._last_sequence or 0)
            if actual_sequence != expected_sequence:
                raise RuntimeError(
                    "会话检查点与事件存储游标不一致："
                    f"投影序号 {expected_sequence}，存储序号 {actual_sequence}"
                )

    def read_all(self) -> list[SessionEvent]:
        """读取并校验完整事件流。

        Returns:
            按连续序号排列的事件。
        """
        with self._lock:
            return self._read_all_locked()

    def _read_all_locked(self) -> list[SessionEvent]:
        """在已持有线程锁时读取完整事件流并初始化序号游标。"""
        if not self.path.is_file():
            self._last_sequence = 0
            return []
        events: list[SessionEvent] = []
        expected = 1
        mode = "r+b" if self._write_lease is not None else "rb"
        with self.path.open(mode) as stream:
            line_number = 0
            while True:
                line_start = stream.tell()
                raw_line = stream.readline()
                if not raw_line:
                    break
                line_number += 1
                if not raw_line.strip():
                    continue
                try:
                    event = SessionEvent.from_dict(
                        json.loads(raw_line.decode("utf-8")),
                        default_session_id=self.session_id,
                    )
                except (
                    KeyError,
                    TypeError,
                    ValueError,
                    UnicodeDecodeError,
                    json.JSONDecodeError,
                ) as exc:
                    # 只允许可写恢复截掉“文件末尾且没有换行”的半条记录。
                    # 中间损坏或完整换行的非法事件仍 fail-closed，不能猜测。
                    if self._write_lease is not None and not raw_line.endswith(b"\n"):
                        quarantine = self.path.with_name(
                            f"{self.path.name}.corrupt-tail.{time.time_ns()}"
                        )
                        quarantine.write_bytes(raw_line)
                        stream.seek(line_start)
                        stream.truncate()
                        stream.flush()
                        os.fsync(stream.fileno())
                        self.recovered_tail = {
                            "line": line_number,
                            "bytes": len(raw_line),
                            "quarantine": str(quarantine),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                        break
                    raise ValueError(
                        f"会话事件文件第 {line_number} 行损坏：{exc}"
                    ) from exc
                if event.session_id != self.session_id:  # 防止事件被误写进别的会话文件。
                    raise ValueError(
                        f"事件会话不匹配：{event.session_id} != {self.session_id}"
                    )
                if event.sequence != expected:  # 缺号、重号和乱序都视为事实流损坏。
                    raise ValueError(
                        "会话事件序号不连续："
                        f"期望 {expected}，实际 {event.sequence}"
                    )
                events.append(event)  # 只有通过结构与顺序校验的事件才能参与投影。
                expected += 1  # 下一条必须严格连续，不能依赖文件行号猜测。
        self._last_sequence = expected - 1
        return events

    def append(
        self,
        event_type: str,
        data: dict[str, Any],
        *,
        turn_id: str | None = None,
        expected_sequence: int,
    ) -> SessionEvent:
        """持久化一条事件并强制刷新到磁盘。

        Args:
            event_type: 稳定事件名称。
            data: 可 JSON 序列化的事件数据。
            turn_id: 可选回合标识。
            expected_sequence: 调用方期望写入的下一个连续序号。

        Returns:
            已持久化事件。
        """
        return self.append_many(
            [(event_type, data, turn_id)],
            expected_sequence=expected_sequence,
        )[0]

    def append_many(
        self,
        records: list[tuple[str, dict[str, Any], str | None]],
        *,
        expected_sequence: int,
    ) -> list[SessionEvent]:
        """按一个批次追加多个 canonical rollout 记录并刷新一次磁盘。

        Args:
            records: ``(事件类型, 数据, 回合标识)`` 三元组。
            expected_sequence: 本批次第一条记录的内部连续序号。

        Returns:
            已按顺序持久化的事件列表。
        """
        # —— 第一步：在内存里先把整批事件造好并逐条校验，此时还没碰磁盘 ——
        # 目的是让"类型非法 / 无法序列化"这类错误在写入前就暴露，
        # 避免写进去半批合法半批非法的记录。
        events: list[SessionEvent] = []
        for offset, (event_type, data, turn_id) in enumerate(records):
            if not event_type.strip():
                raise ValueError("SessionEvent 类型不能为空")
            if (
                event_type not in KNOWN_SESSION_EVENT_TYPES
                and not bool(data.get("ignorable", False))
            ):
                raise ValueError(f"不支持且不可忽略的 SessionEvent 类型：{event_type}")
            payload = deepcopy(data)  # 调用方后续修改原字典不会篡改待写事件。
            json.dumps(payload, ensure_ascii=False, allow_nan=False)  # 写盘前验证可序列化性。
            events.append(SessionEvent(
                sequence=expected_sequence + offset,
                type=event_type,
                session_id=self.session_id,
                data=payload,
                turn_id=turn_id,
            ))
        if not events:
            return []
        # 整批拼成一段文本，因此一批 N 条只需要一次 open/write/fsync。
        lines = "".join(
            json.dumps(
                event.to_dict(),
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ) + "\n"
            for event in events
        )
        # —— 第二步：在生命周期租约内用内存游标校验序号，然后追加 ——
        with self._lock:
            if self._write_lease is None:
                self.acquire_write_lease()  # 兼容直接使用 Store 的调用方，首次写时自动占有。
            if self._last_sequence is None:
                self._read_all_locked()  # 旧文件只在写者启动时扫描一次以初始化游标。
            actual_sequence = int(self._last_sequence or 0) + 1  # 由磁盘事实决定真正下一号。
            if actual_sequence != expected_sequence:
                raise RuntimeError(
                    "会话事件序号与写者游标不一致："
                    f"期望 {expected_sequence}，当前下一序号为 {actual_sequence}"
                )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(lines)  # 一个批次一次写入，避免主动留下半批业务事件。
                stream.flush()  # 先把 Python 用户态缓冲推到操作系统。
                # fsync 是"返回即落盘"这个契约的全部依据：没有它，数据只是
                # 进了内核缓冲，断电就没了。工具管线据此才敢在不可逆副作用
                # 之前依赖"前面的事件一定在盘上"。
                os.fsync(stream.fileno())  # 再要求操作系统把事件真正同步到磁盘。
            self._last_sequence = events[-1].sequence  # 成功落盘后才推进序号缓存。
        return events


def project_session(events: Iterable[SessionEvent]) -> SessionProjection:
    """通过确定性纯函数从事件流重建当前状态。

    "纯"体现在四件事上：**不读文件**（事件是入参）、**不看时钟**
    （``created_at`` 已经记在事件里）、**不调模型**、**不改入参**
    （每个分支先 ``deepcopy``）。因此同一份事件流永远投影出同一份状态，
    这是可重放、可审计、可修复三件事的共同前提。

    入参是 ``Iterable`` 而不是 list，所以 ``project_session(events[:k])``
    就是"第 k 条事件之后的世界"——``Session.fork()`` 正是靠这个性质实现的，
    不需要任何额外的快照或回滚机制。

    ⚠️ **只读视图与恢复视图可能不一致**：进程在回合中途被杀时，事件流末尾
    只有 ``turn.started`` 没有终态事件，这里算出的 ``status`` 是 ``running``。
    ``Session.inspect()``（只读）会原样返回它，``Session.load()`` 会先跑
    ``_repair_incomplete_work()`` 把悬空回合标成中断。同一会话两个答案，
    是刻意的取舍——写诊断工具时要记得用 ``inspect()``。

    Args:
        events: 按序排列的会话事件。

    Returns:
        模型历史、回合、记忆控制和状态投影。
    """
    projection = SessionProjection()  # 投影从空状态开始，事件顺序决定最终结果。
    # turn_indexes 是投影里唯一为性能做的结构：把"按 id 找回合"从线性搜索
    # 变成 O(1)。它同时是理解 turn.* 配对的关键——回合先在这里登记下标，
    # 终态事件再靠同一个 id 找回记录本体去改状态。
    turn_indexes: dict[str, int] = {}
    for event in events:  # 事件只能顺序折叠，交换两条可能得到不同状态。
        data = event.data  # 只读事件载荷；写入投影前按需 deepcopy。
        if event.type == "session.created":
            # 初始化分支：把会话的初始历史与身份一次性铺进投影。
            # 注意 surface_sequences 在这里整段填成**同一条事件**的序号，
            # 因为迁移/种子历史没有更细的来源信息（粒度代价）。
            config = data.get("config", {})
            if isinstance(config, dict):
                model = config.get("model")
                instructions = config.get("instructions")
                projection.model = str(model) if model is not None else None
                projection.instructions = (
                    str(instructions) if instructions is not None else None
                )
            projection.delegation_depth = max(
                int(data.get("delegation_depth", 0)),
                0,
            )
            parent_id = data.get("parent_session_id")
            projection.parent_session_id = str(parent_id) if parent_id else None
            projection.memory_control = deepcopy(
                data.get("memory_control", projection.memory_control)
            )
            projection.history = deepcopy(data.get("history", []))
            projection.history_sources = [
                "legacy_session" for _ in projection.history
            ]
            projection.surface_sequences = [event.sequence] * len(projection.history)  # 迁移历史统一归因到创建事件。
            projection.turns = deepcopy(data.get("turns", []))
            projection.user_answers = deepcopy(data.get("user_answers", []))
            projection.used_external_context = bool(
                data.get("used_external_context", False)
            )
            turn_indexes = {
                str(turn["id"]): index
                for index, turn in enumerate(projection.turns)
                if turn.get("id")
            }
        elif event.type == "session.seeded":
            projection.delegation_depth = max(
                projection.delegation_depth,
                int(data.get("delegation_depth", projection.delegation_depth)),
            )
            projection.history = deepcopy(data.get("history", []))
            seeded_sources = data.get("history_sources", [])
            projection.history_sources = (
                [str(item) for item in seeded_sources]
                if isinstance(seeded_sources, list)
                and len(seeded_sources) == len(projection.history)
                else ["session_seed" for _ in projection.history]
            )
            projection.surface_sequences = [event.sequence] * len(projection.history)
            projection.turns = deepcopy(data.get("turns", []))
            projection.user_answers = deepcopy(data.get("user_answers", []))
            projection.memory_control = deepcopy(
                data.get("memory_control", projection.memory_control)
            )
            projection.used_external_context = bool(
                data.get("used_external_context", False)
            )
            turn_indexes = {
                str(turn["id"]): index
                for index, turn in enumerate(projection.turns)
                if turn.get("id")
            }
        elif event.type in HISTORY_APPEND_EVENT_TYPES:
            # 唯一"往历史尾部追加"的分支：8 种事件共用。
            # 三个平行列表必须同步扩展，长度永远相等——这是后文
            # history.replaced 来源证明能成立的硬不变量。
            appended = deepcopy(data.get("items", []))
            projection.history.extend(appended)  # 追加事实只增长模型 Surface 的尾部。
            projection.history_sources.extend(
                [str(data.get("source", event.type))] * len(appended)
            )
            projection.surface_sequences.extend([event.sequence] * len(appended))
        elif event.type == "history.replaced":
            # ★ 本模块最核心的分支：区间替换 + 来源校验。
            # 如果只记"新的历史是 [摘要]"，重放时你能重建结果，却**无法验证**
            # 这次替换是否被记对了。有人手改日志、删一行、或把两条替换事件
            # 调换顺序，重放会静默算出错的历史——而错的历史比崩溃危险：
            # 崩溃你看得见，错的历史会被模型当真。
            replacement = deepcopy(data.get("items", []))
            surface_op = data.get("surface_op")
            if not isinstance(surface_op, dict):
                # 兼容旧版完整历史替换记录（没有 surface_op 的早期格式）。
                projection.history = replacement
                projection.history_sources = [
                    str(data.get("reason", "context_compaction"))
                    for _ in replacement
                ]
                projection.surface_sequences = [event.sequence] * len(replacement)
                continue
            start = int(surface_op.get("start", -1))
            end = int(surface_op.get("end", -1))
            if start < 0 or end < start or end > len(projection.history):
                raise ValueError(
                    f"非法 surface 替换范围：{start}:{end}/"
                    f"{len(projection.history)}"
                )
            # expected_sources 是"在重放到这条事件的那一刻、从前面所有事件
            # 算出来的"来源清单。拿它和事件自己声明的清单比对，就实现了
            # **日志自证**：不是"信任日志"，而是"日志必须前后一致"。
            expected_sources = projection.surface_sequences[start:end]  # 根据前序事件现场计算期望来源。
            actual_sources = [
                int(value) for value in data.get("source_event_sequences", [])
            ]
            # ⚠️ 已知边界：``actual_sources`` 为空列表时会**跳过校验**
            # （为兼容没有该字段的老日志）。而 replace_history_range 在
            # start == end 时正好产生空列表，此时 items 会被插入表层却没有
            # 任何证明。当前调用点不触发，但这是典型的"证明缺失"被当成
            # "证明为空"——补一条 len(actual_sources) == end - start 即可堵上。
            if actual_sources and actual_sources != expected_sources:
                raise ValueError(
                    "surface 替换来源与当前投影不一致："
                    f"期望 {expected_sources}，实际 {actual_sources}"
                )
            projection.history[start:end] = replacement  # 校验通过后才真正改变模型 Surface。
            projection.history_sources[start:end] = [
                str(data.get("reason", "context_compaction"))
                for _ in replacement
            ]
            # 新插入的区间整体归属这条替换事件自己的序号。
            projection.surface_sequences[start:end] = [event.sequence] * len(replacement)  # 新区间归因到本替换事件。
        elif event.type == "request.header":
            projection.request_header = deepcopy(data)  # 后写请求头覆盖旧值，保留当前采样环境。
        elif event.type == "user.answer":
            projection.user_answers.append(deepcopy(data))
        elif event.type == "turn.started" and event.turn_id is not None:
            turn_indexes[event.turn_id] = len(projection.turns)  # 预存下标供终态事件 O(1) 定位。
            projection.turns.append({
                "id": event.turn_id,
                "status": "running",
                "input": str(data.get("input", "")),
                "output": "",
                "error": None,
            })
            projection.status = "running"
        elif event.type in {
            "turn.completed",
            "turn.interrupted",
            "turn.failed",
            "turn.incomplete",
        } and event.turn_id is not None:
            # 回合终态：靠 turn_id 回到 turn_indexes 取本体的下标来改状态。
            # ``removeprefix("turn.")`` 把事件名直接变成状态名，所以事件名与
            # 状态值必须保持同名（completed/interrupted/failed/incomplete）。
            index = turn_indexes.get(event.turn_id)
            if index is not None:
                record = projection.turns[index]
                terminal = event.type.removeprefix("turn.")  # 事件后缀直接映射回合终态字符串。
                record.update(
                    status=terminal,
                    output=str(data.get("output", record.get("output", ""))),
                    error=data.get("error"),
                )
                if "usage" in data:
                    record["usage"] = deepcopy(data["usage"])
                # 会话级 status 只允许 idle/running/failed 三态（见
                # Session._runtime_status），所以"这个回合被中断过"只留在
                # turns[i]["status"] 里，不会把整个会话标成异常。
                projection.status = "failed" if terminal == "failed" else "idle"
        elif event.type == "memory.control.changed":
            projection.memory_control.update({
                key: bool(value)
                for key, value in data.items()
                if key in {"use_memories", "generate_memories"}
            })
        elif event.type == "session.model.changed":
            projection.model = str(data["model"])
            projection.instructions = str(data["instructions"])
        elif event.type == "session.external_context.used":
            projection.used_external_context = True
    projection._turn_indexes = turn_indexes  # 保留游标，恢复后新增终态事件可直接 O(1) 定位。
    return projection  # 返回派生状态；原始事件及磁盘都没有被修改。


def missing_tool_outputs(history: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """为没有持久化结果的工具调用生成保守恢复项。

    这是崩溃恢复的**事实层**：harness 可能已经执行了 ``apply_patch`` 改了
    文件，却还没把结果写进历史，重启后历史里就留下"有调用、没结果"。这种
    历史不能直接发给模型——服务端会拒绝，即使接受，模型也会以为文件还是
    旧的而重复修改。

    核心哲学：**"未知"不是一种状态，而是一条事实。** 系统既不假设工具没执行
    （危险：文件可能真被改了，重试会重复写），也不假设成功（更危险），而是把
    "我不知道"显式写进历史，并把风险说给模型听。

    ⚠️ 注意调用侧还有第二层修复：``context/normalize.py`` 在**每次**发请求前
    做请求层的配对修补。两层的目标不同——这里让**事实**完整可审计（会落盘），
    那里让**这一份请求**合法（不落盘）。

    Args:
        history: 当前投影出的模型历史。

    Returns:
        可追加到历史的 ``function_call_output`` 项。
    """
    items = list(history)
    # 调用侧键取 ``call_id or id``：Responses 协议用 call_id，另一套用 id，
    # 两种都要兼容，否则会漏判并重复生成恢复项。
    calls = {  # 收集模型发出的全部工具调用。
        str(item.get("call_id") or item.get("id")): item
        for item in items
        if item.get("type") == "function_call"
        and (item.get("call_id") or item.get("id"))
    }
    outputs = {  # 收集已经有持久化结果的调用 ID。
        str(item.get("call_id"))
        for item in items
        if item.get("type") == "function_call_output" and item.get("call_id")
    }
    return [
        {
            "type": "function_call_output",
            "call_id": call_id,
            "output": json.dumps(
                {
                    "ok": False,
                    "error_code": "TOOL_OUTCOME_UNKNOWN",
                    "error": (
                        f"工具 {call.get('name', '<unknown>')} 的结果未持久化；"
                        "外部副作用可能已经发生，重试前必须检查当前状态。"
                    ),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        }
        for call_id, call in calls.items()
        if call_id not in outputs  # 只为无法确定结果的调用生成保守恢复项。
    ]
