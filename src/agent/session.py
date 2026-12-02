"""事件溯源会话、回合互斥与 steering 队列。"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.agent.context import (
    DEFAULT_COMPACT_HEADROOM_TOKENS,
    DEFAULT_COMPACT_KEEP_RECENT,
    DEFAULT_COMPACT_RATIO,
    DEFAULT_CONTEXT_WINDOW_TOKENS,
    ContextWindow,
)
from src.agent.session_events import (
    HISTORY_APPEND_EVENT_TYPES,
    SessionEvent,
    SessionEventStore,
    SessionProjection,
    apply_session_event,
    missing_tool_outputs,
    project_session,
)
from src.context.history import History
from src.memory.models import MemoryControl
from src.sandbox.approvals import ApprovalPolicy, ApprovalsReviewer


class SessionStatus(str, Enum):
    """会话运行状态。"""

    IDLE = "idle"
    RUNNING = "running"
    FAILED = "failed"


_LEGACY_CONTEXT_WINDOW_DEFAULTS = {100_000: 0.85}
"""旧版上下文阈值的默认组合，用于识别需要迁移的早期会话配置。"""


def _migrate_context_thresholds(data: dict[str, Any]) -> None:
    """把早期版本的默认上下文阈值迁移到当前默认值。

    只有"窗口与比例**同时**恰好等于旧默认组合"的配置才迁移，其余一律
    保留。迁移时丢弃旧字段，让当前默认值统一生效，避免旧比例与新的压力
    余量叠加出比原来更低的阈值。

    Args:
        data: 待就地迁移的配置字典。
    """
    window = data.get("context_window_tokens")
    ratio = data.get("compact_ratio")
    if window is None or ratio is None:
        return
    try:
        ratio_value = float(ratio)
    except (TypeError, ValueError):
        return
    if _LEGACY_CONTEXT_WINDOW_DEFAULTS.get(int(window)) != ratio_value:
        return
    data.pop("context_window_tokens", None)
    data.pop("compact_ratio", None)
    data.pop("compact_headroom_tokens", None)


@dataclass(frozen=True, slots=True)
class SessionConfig:
    """创建会话后保持稳定的执行配置。"""

    model: str = "gpt-5.1-codex"
    instructions: str = ""
    prompt_config: str | None = None
    vision_mode: str = "auto"
    max_steps: int = 40
    context_window_tokens: int = DEFAULT_CONTEXT_WINDOW_TOKENS
    compact_ratio: float = DEFAULT_COMPACT_RATIO
    compact_keep_recent: int = DEFAULT_COMPACT_KEEP_RECENT
    compact_headroom_tokens: int = DEFAULT_COMPACT_HEADROOM_TOKENS
    model_retries: int = 2
    approval_policy: ApprovalPolicy = ApprovalPolicy.ON_REQUEST
    approvals_reviewer: ApprovalsReviewer = ApprovalsReviewer.USER
    danger_full_access: bool = False
    approve_writes: bool = False
    max_tool_output_chars: int = 40_000
    max_parallel_tool_calls: int = 8
    tool_timeout_seconds: float = 120.0
    repeat_tool_call_limit: int = 3
    tool_result_prune_threshold_chars: int = 8192
    tool_result_prune_head_chars: int = 4096
    tool_result_prune_tail_chars: int = 1024

    def __post_init__(self) -> None:
        """在会话开始前校验运行边界。"""
        if self.vision_mode not in {"auto", "on", "off"}:
            raise ValueError("vision_mode 只能是 auto、on 或 off")
        if self.max_steps < 1:
            raise ValueError("max_steps 必须至少为 1")
        if self.model_retries < 0:
            raise ValueError("model_retries 不能为负数")
        if self.max_tool_output_chars <= 0:
            raise ValueError("max_tool_output_chars 必须大于 0")
        if self.max_parallel_tool_calls < 1:
            raise ValueError("max_parallel_tool_calls 必须至少为 1")
        if self.context_window_tokens <= 0:
            raise ValueError("context_window_tokens 必须大于 0")
        if not 0 < self.compact_ratio < 1:
            raise ValueError("compact_ratio 必须落在 (0, 1) 区间")
        if self.compact_keep_recent < 1:
            raise ValueError("compact_keep_recent 必须至少为 1")
        if self.compact_headroom_tokens < 0:
            raise ValueError("compact_headroom_tokens 不能为负数")
        if self.tool_timeout_seconds <= 0:
            raise ValueError("tool_timeout_seconds 必须大于 0")
        if self.repeat_tool_call_limit < 2:
            raise ValueError("repeat_tool_call_limit 必须至少为 2")
        if self.tool_result_prune_threshold_chars <= 0:
            raise ValueError("工具结果修剪阈值必须大于 0")
        if min(
            self.tool_result_prune_head_chars,
            self.tool_result_prune_tail_chars,
        ) < 0:
            raise ValueError("工具结果头尾保留字符数不能为负数")
        if (
            self.tool_result_prune_head_chars
            + self.tool_result_prune_tail_chars
            >= self.tool_result_prune_threshold_chars
        ):
            raise ValueError("工具结果头尾保留区必须小于修剪阈值")

    def to_dict(self) -> dict[str, Any]:
        """转换为可持久化字典。

        Returns:
            包含枚举字符串值的配置字典。
        """
        result = asdict(self)
        result["approval_policy"] = self.approval_policy.value
        result["approvals_reviewer"] = self.approvals_reviewer.value
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SessionConfig":
        """从持久化字典恢复配置。

        缺失字段按当前默认值补齐，因此旧版本会话仍可恢复；早期版本的
        默认上下文阈值会被显式迁移到当前默认值，用户显式设过的阈值
        一律保留。

        Args:
            value: 配置字典。

        Returns:
            恢复后的配置对象。
        """
        data = dict(value)
        data["approval_policy"] = ApprovalPolicy(
            data.get("approval_policy", ApprovalPolicy.ON_REQUEST.value)
        )
        data["approvals_reviewer"] = ApprovalsReviewer(
            data.get("approvals_reviewer", ApprovalsReviewer.USER.value)
        )
        data.setdefault("danger_full_access", False)
        # 先迁移早期默认阈值，再补齐缺失字段：被迁移掉的键会由下面回填为
        # 当前默认值，而用户显式设过的组合不受影响。
        _migrate_context_thresholds(data)
        data.setdefault("context_window_tokens", DEFAULT_CONTEXT_WINDOW_TOKENS)
        data.setdefault("compact_ratio", DEFAULT_COMPACT_RATIO)
        data.setdefault("compact_keep_recent", DEFAULT_COMPACT_KEEP_RECENT)
        data.setdefault("compact_headroom_tokens", DEFAULT_COMPACT_HEADROOM_TOKENS)
        return cls(**data)


@dataclass(slots=True)
class Session:
    """一个以追加事件日志为事实源的可恢复 Agent 对话线程。

    ``*.session.jsonl`` 是唯一事实源，``*.json`` 只是可删除、可重建的
    查询缓存。同一会话最多运行一个回合；回合运行期间的新用户输入进入
    steering 队列，并在相邻模型采样之间合并到上下文。

    字段按用途分三组，理解这个划分就理解了本类为什么长这样：

    ==================  ====================================================
    分组                 说明
    ==================  ====================================================
    **投影出来的状态**    id 之后到 updated_at 之前的字段。恢复时全量重放一次，
                        运行时每次 append 只折叠新增事件（见
                        _apply_incremental_event）。想改状态就去 append 事件。
    **进程内运行时**      lock / steering / cancel_event / active_task /
                        active_turn_id。这些不可序列化、也不该恢复，全部
                        repr=False。
    **持久化协作件**      events（内存事件缓存）、_event_store（JSONL 写入器）、
                        _event_lock（进程内线程锁）。
    ==================  ====================================================
    """

    id: str
    workspace: Path
    config: SessionConfig
    state_dir: Path
    context: ContextWindow
    surface_sequences: list[int] = field(default_factory=list)
    """与 context.history 逐项平行的来源坐标：第 i 格存"历史第 i 项来自哪条事件"。

    它和 history_sources 一起被要求**长度永远等于历史项数**，所有改变历史的
    分支都必须成对维护。压缩时的来源证明（见 session_events 的 history.replaced）
    就建立在这个不变量上。
    """

    history_sources: list[str] = field(default_factory=list)
    """与历史逐项平行的来源说明（user / model / tool_runtime / 压缩 reason 等）。

    调试"模型为什么忘了某件事"时，这是第一个该看的地方：能逐项看出这一项
    是原文、剪枝结果还是摘要。
    """

    request_header: dict[str, Any] = field(default_factory=dict)
    """最近一次采样用的"请求信封"：model / instructions / tools / runtime_context。

    由 request.header 事件投影而来，**内容没变时不会重复落盘**（见
    record_request_header），所以 40 个 step 通常只留 1 条事件。
    这也是 runtime_context 不进历史的实现基础：每次组装请求时把它拼在
    history 前面即可，不必重复追加进历史。
    """

    delegation_depth: int = 0
    """当前会话在委派树中的深度；0 表示根 Agent。

    它同时决定要不要向模型暴露 ask_user 工具（只有根 Agent 能问用户）。
    """

    parent_session_id: str | None = None
    status: SessionStatus = SessionStatus.IDLE
    turns: list[dict[str, Any]] = field(default_factory=list)
    """回合列表，每项形如 {id, status, input, output, error, usage?}。"""

    user_answers: list[dict[str, Any]] = field(default_factory=list)
    """ask_user 收到的回答。进投影，但**不进模型历史**。"""

    memory_control: MemoryControl = field(default_factory=MemoryControl)
    used_external_context: bool = False
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    """会话互斥：保证同一会话同时最多一个回合（见 AgentLoop.run）。

    两个回合并发跑同一会话会互相污染历史，事件流的 sequence 也会打架。
    """

    steering: asyncio.Queue[str] = field(default_factory=asyncio.Queue, repr=False)
    """回合进行中用户插话的队列；由 AgentLoop 在自然步骤边界取走。"""

    cancel_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    """协作式取消信号：回合循环每步开头检查它，从而有机会体面收尾。"""

    active_task: asyncio.Task[Any] | None = field(default=None, repr=False)
    """当前回合的 asyncio 任务引用；interrupt() 需要它才能 task.cancel()。"""

    active_turn_id: str | None = field(default=None, repr=False)
    events: list[SessionEvent] = field(default_factory=list, repr=False)
    """本会话已写入事件的**内存缓存**；每次 append 后就地扩展，不重读磁盘。"""

    _event_store: SessionEventStore | None = field(default=None, repr=False)
    _projection: SessionProjection = field(
        default_factory=SessionProjection,
        repr=False,
    )
    _closed: bool = field(default=False, repr=False)
    _event_lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    """进程内线程锁，防止同进程多线程同时追加事件。"""

    @classmethod
    def create(
        cls,
        workspace: Path,
        config: SessionConfig,
        state_dir: Path | None = None,
        memory_control: MemoryControl | None = None,
        delegation_depth: int = 0,
        parent_session_id: str | None = None,
    ) -> "Session":
        """创建并立即持久化新会话。

        Args:
            workspace: Agent 工作区。
            config: 会话配置。
            state_dir: 会话状态目录，默认位于 ``.pyharness/sessions``。
            memory_control: 当前聊天独立的记忆读取与贡献开关。
            delegation_depth: 当前会话在委派树中的持久深度。
            parent_session_id: 创建该会话的直接父会话标识。

        Returns:
            新会话对象。
        """
        root = workspace.resolve()  # 会话绑定规范化后的绝对工作区，避免相对路径漂移。
        if not root.is_dir():
            raise NotADirectoryError(root)
        resolved_state_dir = state_dir or root / ".pyharness" / "sessions"
        now = time.time()
        session = cls(
            id=f"session_{uuid4().hex}",
            workspace=root,
            config=config,
            state_dir=resolved_state_dir,
            context=ContextWindow(
                history=History(),
                max_tokens=config.context_window_tokens,
                compact_ratio=config.compact_ratio,
                keep_recent=config.compact_keep_recent,
                headroom_tokens=config.compact_headroom_tokens,
            ),
            memory_control=memory_control or MemoryControl(),
            delegation_depth=max(int(delegation_depth), 0),
            parent_session_id=parent_session_id,
            created_at=now,
            updated_at=now,
        )
        session._event_store = SessionEventStore(
            session.event_file,
            session.id,
            acquire_writer=True,
        )  # 创建时先取得生命周期写租约，避免另一个进程抢写同一会话。
        try:
            session.append_event(  # 创建动作本身也是事件流中的第一条事实。
                "session.created",
                {
                    "workspace": str(root),
                    "config": config.to_dict(),
                    "memory_control": session.memory_control.to_dict(),
                    "created_at": now,
                    "delegation_depth": session.delegation_depth,
                    "parent_session_id": parent_session_id,
                },
            )
            session.persist()  # 创建完成是第一个明确检查点，生成一次可丢弃快照。
        except Exception:
            session._event_store.close()
            raise
        return session

    @classmethod
    def load(cls, session_file: Path) -> "Session":
        """从事件流恢复会话，或将旧 JSON 快照迁移成事件流。

        Args:
            session_file: 事件文件或旧快照文件路径。

        Returns:
            由事件重放得到的会话。
        """
        session_file = session_file.resolve()
        if session_file.name.endswith(".session.jsonl"):
            event_file = session_file
            session_id = session_file.name.removesuffix(".session.jsonl")
            snapshot_file = session_file.parent / f"{session_id}.json"
        else:
            snapshot_file = session_file
            if not snapshot_file.is_file():
                raise FileNotFoundError(snapshot_file)
            session_id = snapshot_file.stem
            event_file = session_file.parent / f"{session_id}.session.jsonl"
            if not event_file.is_file():
                snapshot = json.loads(snapshot_file.read_text(encoding="utf-8"))
                session_id = str(snapshot["id"])
                event_file = session_file.parent / f"{session_id}.session.jsonl"

        if event_file.is_file() and event_file.stat().st_size:  # 非空事件流永远高于快照。
            # 恢复优先级是硬规则：只要事件文件存在且非空，快照就被**完全忽略**。
            session = cls._from_event_file(event_file, session_id)  # 全量重放权威日志。
        else:
            # 唯一例外：事件文件缺失/为空时，把旧 JSON 快照一次性迁移成事件流。
            if not snapshot_file.is_file():
                raise FileNotFoundError(event_file)
            session = cls._migrate_legacy_snapshot(snapshot_file)  # 旧快照仅允许迁移一次。
        # ⚠️ load() 有写副作用：它会补写崩溃恢复事件并刷新快照。
        # 所以"加载一个会话"和"看一眼会话"是两件事——只想读请用 inspect()。
        session._repair_incomplete_work()  # 把崩溃留下的悬空工具/步骤/回合写成新事件。
        session.persist()  # 修复完成后同步派生快照，方便查询而非恢复。
        return session

    @classmethod
    def inspect(cls, session_file: Path) -> dict[str, Any]:
        """只读投影会话，不修复状态也不写入任何文件。

        与 :meth:`load` 的关键区别：**不调用 _repair_incomplete_work()、
        不 persist()**。因此对同一个被杀死的会话，inspect() 会原样返回
        ``running`` 状态，而 load() 会把悬空回合标成中断。写诊断工具、
        或只是想知道"现在盘上是什么"时，用这个。
        """
        session_file = session_file.resolve()
        if session_file.name.endswith(".session.jsonl"):
            session_id = session_file.name.removesuffix(".session.jsonl")
            return cls._from_event_file(
                session_file,
                session_id,
                writable=False,
            ).to_dict()
        event_file = session_file.parent / f"{session_file.stem}.session.jsonl"
        if event_file.is_file():
            return cls._from_event_file(
                event_file,
                session_file.stem,
                writable=False,
            ).to_dict()
        if not session_file.is_file():
            raise FileNotFoundError(session_file)
        return json.loads(session_file.read_text(encoding="utf-8"))

    @classmethod
    def _from_event_file(
        cls,
        event_file: Path,
        session_id: str,
        *,
        writable: bool = True,
    ) -> "Session":
        """只使用事件日志构造运行时对象。"""
        store = SessionEventStore(
            event_file,
            session_id,
            acquire_writer=writable,
        )  # 可写恢复先取得租约，再读取一次全量事件初始化游标。
        try:
            events = store.read_all()  # 这里得到的事件顺序就是唯一允许的重放顺序。
        except Exception:
            store.close()
            raise
        created = next(
            (event for event in events if event.type == "session.created"),
            None,
        )
        if created is None:
            store.close()
            raise ValueError(f"会话事件缺少 session.created：{event_file}")
        try:
            projection = project_session(events)  # 纯函数把事件折叠成当前会话状态。
        except Exception:
            store.close()
            raise
        config = SessionConfig.from_dict(created.data["config"])
        if projection.model is not None and projection.instructions is not None:
            config = replace(
                config,
                model=projection.model,
                instructions=projection.instructions,
            )
        session = cls(
            id=session_id,
            workspace=Path(created.data["workspace"]).resolve(),
            config=config,
            state_dir=event_file.parent,
            context=ContextWindow(
                history=History(projection.history),
                max_tokens=config.context_window_tokens,
                compact_ratio=config.compact_ratio,
                keep_recent=config.compact_keep_recent,
                headroom_tokens=config.compact_headroom_tokens,
            ),
            surface_sequences=list(projection.surface_sequences),
            history_sources=list(projection.history_sources),
            request_header=deepcopy(projection.request_header),
            delegation_depth=projection.delegation_depth,
            parent_session_id=projection.parent_session_id,
            status=cls._runtime_status(projection.status),
            turns=deepcopy(projection.turns),
            user_answers=deepcopy(projection.user_answers),
            memory_control=MemoryControl.from_dict(projection.memory_control),
            used_external_context=projection.used_external_context,
            created_at=float(created.data.get("created_at", created.created_at)),
            updated_at=events[-1].created_at,
            events=events,
            _event_store=store,
            _projection=projection,
        )
        if writable and store.recovered_tail is not None:
            session.append_event("recovery.corrupt_tail", store.recovered_tail)
        return session

    @classmethod
    def _migrate_legacy_snapshot(cls, snapshot_file: Path) -> "Session":
        """把旧版可变快照一次性导入新的事件事实源。"""
        data = json.loads(snapshot_file.read_text(encoding="utf-8"))
        config = SessionConfig.from_dict(data["config"])
        memory_control = MemoryControl.from_dict(data.get("memory_control"))
        created_at = float(data.get("created_at", data.get("updated_at", time.time())))
        session = cls(
            id=str(data["id"]),
            workspace=Path(data["workspace"]).resolve(),
            config=config,
            state_dir=snapshot_file.parent,
            context=ContextWindow(
                history=History(),
                max_tokens=config.context_window_tokens,
                compact_ratio=config.compact_ratio,
                keep_recent=config.compact_keep_recent,
                headroom_tokens=config.compact_headroom_tokens,
            ),
            memory_control=memory_control,
            created_at=created_at,
        )
        session._event_store = SessionEventStore(
            session.event_file,
            session.id,
            acquire_writer=True,
        )
        session.append_event(
            "session.created",
            {
                "workspace": str(session.workspace),
                "config": config.to_dict(),
                "memory_control": memory_control.to_dict(),
                "created_at": created_at,
                "migration": "legacy_snapshot",
                "history": data.get("history", []),
                "turns": data.get("turns", []),
                "user_answers": data.get("user_answers", []),
                "used_external_context": bool(data.get("used_external_context", False)),
            },
        )
        return session

    @staticmethod
    def _runtime_status(value: str) -> SessionStatus:
        """把投影状态收敛为运行时允许的三种状态。"""
        if value == SessionStatus.RUNNING.value:
            return SessionStatus.RUNNING
        if value == SessionStatus.FAILED.value:
            return SessionStatus.FAILED
        return SessionStatus.IDLE

    def fork(self, config: SessionConfig | None = None) -> "Session":
        """从最近稳定边界创建具有独立事件流的子会话。

        活动回合中的模型输出和未配对工具调用不会进入子会话。若会话空闲，
        则使用完整事件流；若会话正在运行，则只投影该回合开始之前的事实。

        **一句话记住：fork 的不是文件，是"投影到某个序号为止"的状态。**
        没有任何回滚代码、没有额外快照机制——因为 project_session 的入参是
        Iterable，切一段事件就是"那一刻的世界"。
        """
        stable_events = self.events  # 空闲会话可以把当前全部事实作为分叉起点。
        if self.active_turn_id is not None:
            # 砍掉活动回合：那里面的东西都是未定的（模型可能还在流式输出，
            # 工具调用可能"已发出但结果未知"）。把这种不确定性复制给子 Agent，
            # 等于在更难观察的地方复制一份风险。
            active_start = next(
                (
                    index
                    for index, event in enumerate(self.events)
                    if event.type == "turn.started"
                    and event.turn_id == self.active_turn_id
                ),
                len(self.events),
            )
            stable_events = self.events[:active_start]  # 活动回合未定稿，不能复制给子会话。
        stable = project_session(stable_events)  # 截断事件流即可得到历史时点，无需回滚。
        child = Session.create(
            self.workspace,
            config or self.config,
            self.state_dir,
            MemoryControl.from_dict(self.memory_control.to_dict()),
            delegation_depth=self.delegation_depth + 1,
            parent_session_id=self.id,
        )
        # 子会话不是"共享"父会话，而是被**播种**：写一条 session.seeded 带上
        # 父级投影出来的状态。因此子会话不必复制父级整条事件流，代价是来源
        # 粒度只能到"这段历史来自那次 fork"（整段历史记成同一条事件序号），
        # 比父级"一项一条事件"粗。
        child.append_event(
            "session.seeded",
            {
                "history": stable.history,
                "history_sources": stable.history_sources,
                "turns": deepcopy(stable.turns),
                "user_answers": deepcopy(stable.user_answers),
                "memory_control": deepcopy(stable.memory_control),
                "used_external_context": stable.used_external_context,
                "source_session_id": self.id,
                "source_sequence": (
                    stable_events[-1].sequence if stable_events else 0
                ),
                "delegation_depth": self.delegation_depth + 1,
            },
        )
        child.persist()  # 播种完成是子会话的初始检查点，避免保留仅含 created 的旧快照。
        return child

    @property
    def state_file(self) -> Path:
        """返回派生快照缓存路径。"""
        return self.state_dir / f"{self.id}.json"

    @property
    def event_file(self) -> Path:
        """返回权威事件日志路径。"""
        return self.state_dir / f"{self.id}.session.jsonl"

    def append_event(
        self,
        event_type: str,
        data: dict[str, Any],
        *,
        turn_id: str | None = None,
    ) -> SessionEvent:
        """先可靠追加事件，再增量刷新内存投影。"""
        return self.append_events([(event_type, data, turn_id)])[0]

    def event_snapshot(self) -> list[SessionEvent]:
        """返回当前进程已经完整落盘的事件快照。

        精确历史查询读取当前会话时使用这个入口，避免另建读取器恰好撞上
        正在追加的文件尾。事件对象本身代表不可变事实，因此这里只复制列表。
        """
        with self._event_lock:
            return list(self.events)

    def append_events(
        self,
        records: list[tuple[str, dict[str, Any], str | None]],
    ) -> list[SessionEvent]:
        """批量追加 rollout 记录，并增量刷新内存投影。

        这是**唯一改变会话状态的入口**（append_event 只是它的单条包装）。
        执行顺序值得记牢：先把整批事件可靠落盘，再逐条折叠进现有投影。

        SessionEventStore 在会话启动时扫描一次文件并初始化序号游标；生命周期
        写租约保证游标存活期间没有第二个写者，所以热路径不再重读完整日志。
        """
        with self._event_lock:  # 同进程内保证“落盘—增量投影”不可交错。
            if self._closed:
                raise RuntimeError(f"会话已经关闭：{self.id}")
            store = self._event_store or SessionEventStore(
                self.event_file,
                self.id,
                acquire_writer=True,
            )  # 延迟补建存储器时也必须先取得生命周期写租约。
            self._event_store = store
            events = store.append_many(  # 先 fsync 权威事件，内存状态才允许前进。
                records,
                expected_sequence=len(self.events) + 1,
            )
            self.events.extend(events)  # 磁盘成功后再推进进程内事件缓存。
            for event in events:
                self._apply_incremental_event(event)  # 只折叠本批新增事实，不重放旧事件。
            self.updated_at = events[-1].created_at
            return events

    def _apply_incremental_event(self, event: SessionEvent) -> None:
        """把一条已落盘事件同步到投影与运行时缓存。"""
        old_history_length = len(self._projection.history)
        apply_session_event(self._projection, event)
        if event.type in {"session.created", "session.seeded"}:
            self._apply_projection(self._projection)  # 初始化和播种会整体改写状态。
        elif event.type in HISTORY_APPEND_EVENT_TYPES:
            self.context.history.extend(self._projection.history[old_history_length:])
            self.history_sources.extend(
                self._projection.history_sources[old_history_length:]
            )
            self.surface_sequences.extend(
                self._projection.surface_sequences[old_history_length:]
            )
        elif event.type == "history.replaced":
            self.context.history.replace(self._projection.history)
            self.history_sources = list(self._projection.history_sources)
            self.surface_sequences = list(self._projection.surface_sequences)
        elif event.type == "request.header":
            self.request_header = deepcopy(self._projection.request_header)
        elif event.type == "user.answer":
            self.user_answers.append(deepcopy(self._projection.user_answers[-1]))
        elif event.type == "turn.started":
            self.turns.append(deepcopy(self._projection.turns[-1]))
            self.status = SessionStatus.RUNNING
        elif event.type in {
            "turn.completed",
            "turn.interrupted",
            "turn.failed",
            "turn.incomplete",
        }:
            index = self._projection._turn_indexes.get(str(event.turn_id))
            if index is not None:
                self.turns[index] = deepcopy(self._projection.turns[index])
            self.status = self._runtime_status(self._projection.status)
        elif event.type == "memory.control.changed":
            self.memory_control = MemoryControl.from_dict(
                self._projection.memory_control
            )
        elif event.type == "session.model.changed":
            if (
                self._projection.model is not None
                and self._projection.instructions is not None
            ):
                self.config = replace(
                    self.config,
                    model=self._projection.model,
                    instructions=self._projection.instructions,
                )
        elif event.type == "session.external_context.used":
            self.used_external_context = True

    def _apply_projection(self, projection: SessionProjection) -> None:
        """用纯函数投影刷新可变的运行时缓存。

        这是"投影 → 内存字段"的唯一落点。注意它只覆盖**状态类**字段，
        不碰 lock / steering / active_task 那些进程内运行时字段——那正是
        上面 Session 字段分组的意义：可重算的才允许被投影覆盖。
        """
        if projection.model is not None and projection.instructions is not None:
            # config 是 frozen dataclass，所以这里必须是替换而非就地修改。
            self.config = replace(
                self.config,
                model=projection.model,
                instructions=projection.instructions,
            )
        self.context.history.replace(projection.history)  # 替换整个模型可见历史缓存。
        self.surface_sequences = list(projection.surface_sequences)  # 保存每项对应的事件序号。
        self.history_sources = list(projection.history_sources)  # 保存每项的人类可读来源。
        self.request_header = deepcopy(projection.request_header)
        self.delegation_depth = projection.delegation_depth
        self.parent_session_id = projection.parent_session_id
        self.turns = deepcopy(projection.turns)
        self.user_answers = deepcopy(projection.user_answers)
        self.memory_control = MemoryControl.from_dict(projection.memory_control)
        self.used_external_context = projection.used_external_context
        # 投影算出的 status 要再规约一次，只允许 idle/running/failed。
        self.status = self._runtime_status(projection.status)

    def persist(self) -> None:
        """原子写入可删除的状态快照缓存。

        此方法不产生业务事实；恢复时若存在事件文件，快照内容会被忽略。

        先写 ``.json.tmp`` 再 ``replace``，所以不会出现半写的快照；但它原子
        写入的是一份**投影结果**，不是事实。**谁图快直接读 .json 恢复，谁就
        同时绕过了来源校验和崩溃修复——架构在那一刻就塌了。**
        """
        with self._event_lock:  # 快照读取整份投影，不能与事件折叠或另一份快照交错。
            self.state_dir.mkdir(parents=True, exist_ok=True)
            temporary = self.state_file.with_suffix(".json.tmp")  # 临时文件防止崩溃留下半截 JSON。
            temporary.write_text(
                json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary.replace(self.state_file)  # 同目录原子替换正式快照。

    def close(self) -> None:
        """刷新检查点并释放会话生命周期写租约。"""
        with self._event_lock:
            if self._closed:
                return
            self.persist()
            if self._event_store is not None:
                self._event_store.close()
            self._closed = True

    def to_dict(self) -> dict[str, Any]:
        """返回当前投影的 JSON 兼容快照。"""
        return {
            "id": self.id,
            "workspace": str(self.workspace),
            "config": self.config.to_dict(),
            "status": self.status.value,
            "history": self.context.history.snapshot(),
            "history_sources": list(self.history_sources),
            "request_header": deepcopy(self.request_header),
            "delegation_depth": self.delegation_depth,
            "parent_session_id": self.parent_session_id,
            "turns": deepcopy(self.turns),
            "user_answers": deepcopy(self.user_answers),
            "memory_control": self.memory_control.to_dict(),
            "used_external_context": self.used_external_context,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "projection_sequence": len(self.events),
            "event_file": self.event_file.name,
        }

    def _repair_incomplete_work(self) -> None:
        """恢复崩溃留下的未知工具结果，并终止悬空回合。

        只在 :meth:`load` 时调用一次（``inspect`` 刻意不调用）。修三样东西，
        而且**每一处都用真实事件记录，不是改内存**：

        1. 工具结果缺失 → 补 ``recovery.tool_results``（合成 TOOL_OUTCOME_UNKNOWN）；
        2. 步骤开了没关 → 补带 ``recovered: true`` 的 ``step.completed``；
        3. 回合悬空 → 补 ``turn.interrupted``。

        这样修完之后，事件流本身仍然是完整、可审计的事实序列。
        """
        recovered_outputs = missing_tool_outputs(self.context.history.snapshot())  # 查找有调用无结果的工具项。
        if recovered_outputs:
            self.extend_history(
                recovered_outputs,
                event_type="recovery.tool_results",
                source="process_exit_before_result",
            )
        running_turns = [turn for turn in self.turns if turn.get("status") == "running"]
        for turn in running_turns:
            turn_id = str(turn["id"])
            # 用"开了的步骤"减"结掉的步骤"求差集，找出被进程退出打断的步骤。
            started_steps = {
                int(event.data.get("step", 0))
                for event in self.events
                if event.type == "step.started" and event.turn_id == turn_id
            }
            completed_steps = {
                int(event.data.get("step", 0))
                for event in self.events
                if event.type == "step.completed" and event.turn_id == turn_id
            }
            for step in sorted(started_steps - completed_steps):  # 只封口尚未完成的步骤。
                self.append_event(
                    "step.completed",
                    {
                        "step": step,
                        "response_id": None,
                        "tool_call_count": 0,
                        "recovered": True,
                        "outcome": "process_exit_before_step_completion",
                    },
                    turn_id=turn_id,
                )
            self.finish_turn(
                turn_id,
                "interrupted",
                output=str(turn.get("output", "")),
                error="进程在回合完成前退出，恢复时已标记为中断",
                recovered=True,
            )

    def append_history(
        self,
        item: dict[str, Any],
        *,
        event_type: str = "history.appended",
        turn_id: str | None = None,
        source: str = "runtime",
    ) -> None:
        """用事件追加一个模型历史项。"""
        self.extend_history(
            [item], event_type=event_type, turn_id=turn_id, source=source
        )

    def inject_items(self, items: list[dict[str, Any]]) -> None:
        """注入模型可见历史，但不启动新回合。"""
        self.extend_history(items, event_type="history.injected", source="external")

    def extend_history(
        self,
        items: list[dict[str, Any]],
        *,
        event_type: str = "history.appended",
        turn_id: str | None = None,
        source: str = "runtime",
    ) -> None:
        """用事件追加多个模型历史项。"""
        if items:  # 空追加不产生无意义事件，也避免 append_many 取末项报错。
            self.append_events(  # 每个历史项单独成事件，保留细粒度来源坐标。
                [
                    (
                        event_type,
                        {"items": [item], "source": source},
                        turn_id,
                    )
                    for item in items
                ]
            )

    def replace_history(
        self,
        items: list[dict[str, Any]],
        *,
        reason: str,
        summary: str = "",
        turn_id: str | None = None,
    ) -> None:
        """兼容旧调用：用一个可审计事件替换完整模型历史。"""
        self.append_event(  # 不直接改 history；投影器会执行并校验这个替换操作。
            "history.replaced",
            {
                "items": items,
                "reason": reason,
                "summary": summary,
                "surface_op": {"op": "replace", "start": 0, "end": len(self.surface_sequences)},
                "source_event_sequences": list(self.surface_sequences),
            },
            turn_id=turn_id,
        )

    def replace_history_range(
        self,
        start: int,
        end: int,
        items: list[dict[str, Any]],
        *,
        reason: str,
        summary: str = "",
        turn_id: str | None = None,
    ) -> None:
        """追加一个带来源证明的模型 Surface 范围替换事件。

        "Surface" 指模型实际看到的表层（context.history），它与
        ``surface_sequences`` 逐项平行。压缩（context_compaction）和工具结果
        剪枝（tool_result_prune）都走这个方法。

        ⚠️ **越界校验用的是 surface_sequences 的长度，不是 history 的长度。**
        两者被约定永远等长；用前者是在提醒：**你替换的是"模型表层"，而表层
        每一格都有来源。**

        ``source_event_sequences`` 是"被替换区间里每一格原来来自哪条事件"的
        清单，从 surface_sequences 现取。因此在压缩里**必须从后向前**逐条提交
        替换（见 AgentLoop.compact 的 reversed 循环）：每次替换都会把该区间的
        来源改写成自己这条事件的序号，顺序错了后面那些记录里的来源就对不上。

        Args:
            start: 当前 Surface 中被替换区间的起点。
            end: 当前 Surface 中被替换区间的终点，不包含该位置。
            items: 替换区间的新模型历史项。
            reason: 稳定的替换原因。
            summary: 可选的人类可读摘要。
            turn_id: 发起替换的回合标识。
        """
        if start < 0 or end < start or end > len(self.surface_sequences):
            raise ValueError(f"非法 Surface 替换范围：{start}:{end}")
        self.append_event(
            "history.replaced",
            {
                "items": items,
                "reason": reason,
                "summary": summary,
                "surface_op": {"op": "replace", "start": start, "end": end},
                "source_event_sequences": list(self.surface_sequences[start:end]),  # 被替换区间的来源证明。
            },
            turn_id=turn_id,
        )

    def record_request_header(
        self,
        *,
        turn_id: str,
        model: str,
        instructions: str,
        tools: list[dict[str, Any]],
        runtime_context: list[dict[str, Any]],
    ) -> None:
        """在模型采样前记录可重建的非历史请求信封。

        内容没有变化时不会重复落盘，避免每个 step 复制相同工具 schema。

        这个去重**依赖 instructions 与 tools 稳定**：如果哪天往系统提示词里
        加了时间戳之类每步都变的内容，去重立刻失效，事件日志体积会涨 40 倍
        （40 个 step 各写一份工具 schema）。
        """
        header = {
            "model": model,
            "instructions": instructions,
            "tools": deepcopy(tools),
            "runtime_context": deepcopy(runtime_context),
        }
        if header != self.request_header:  # 请求环境不变时不重复写庞大的工具 schema。
            self.append_event("request.header", header, turn_id=turn_id)

    def record_compaction(
        self,
        phase: str,
        data: dict[str, Any],
        *,
        turn_id: str | None = None,
    ) -> None:
        """持久化压缩尝试的开始、完成或失败事实。"""
        if phase not in {"started", "completed", "failed"}:
            raise ValueError(f"未知压缩阶段：{phase}")
        self.append_event(f"compaction.{phase}", data, turn_id=turn_id)

    def start_step(self, turn_id: str, step: int) -> None:
        """记录一次模型采样使用的请求头与 Surface 版本。"""
        header_sequence = next(  # 步骤引用最近请求头，而不是复制整份请求头。
            (
                event.sequence
                for event in reversed(self.events)
                if event.type == "request.header"
            ),
            0,
        )
        self.append_event(
            "step.started",
            {
                "step": step,
                "request_header_sequence": header_sequence,
                "surface_event_sequences": list(self.surface_sequences),
            },
            turn_id=turn_id,
        )

    def finish_step(
        self,
        turn_id: str,
        step: int,
        *,
        response_id: str | None,
        tool_call_count: int,
    ) -> None:
        """记录一次模型采样及其工具调度阶段已经完整结算。"""
        self.append_event(
            "step.completed",
            {
                "step": step,
                "response_id": response_id,
                "tool_call_count": tool_call_count,
            },
            turn_id=turn_id,
        )

    def start_turn(self, turn_id: str, user_input: str) -> None:
        """记录回合开始及恢复所需的 turn context。"""
        self.append_events([
            ("turn.started", {"input": user_input}, turn_id),
            (
                "turn.context",
                {
                    "cwd": str(self.workspace),
                    "model": self.config.model,
                    "approval_policy": self.config.approval_policy.value,
                    "approvals_reviewer": self.config.approvals_reviewer.value,
                    "danger_full_access": self.config.danger_full_access,
                    "max_steps": self.config.max_steps,
                },
                turn_id,
            ),
        ])

    def finish_turn(
        self,
        turn_id: str,
        status: str,
        *,
        output: str = "",
        error: str | None = None,
        usage: dict[str, Any] | None = None,
        recovered: bool = False,
    ) -> None:
        """记录回合终态。"""
        if status not in {"completed", "interrupted", "failed", "incomplete"}:
            raise ValueError(f"无效回合终态：{status}")
        data: dict[str, Any] = {
            "output": output,
            "error": error,
            "recovered": recovered,
        }
        if usage is not None:
            data["usage"] = usage
        records: list[tuple[str, dict[str, Any], str | None]] = []
        if usage is not None:
            records.append(("token.usage", {"usage": usage}, turn_id))
        records.append((f"turn.{status}", data, turn_id))
        self.append_events(records)

    def checkpoint(self, data: dict[str, Any] | None = None) -> None:
        """在不可逆副作用前确认此前 canonical items 已持久化。

        Session rollout 的批次追加在返回前已经完成 ``flush + fsync``，因此
        这里仅建立耐久性屏障，不写额外事件，也不重写派生 JSON 快照。这样
        并发工具可以各自确认同一个父会话，而不会争抢同一个 ``.json.tmp``。
        """
        del data  # 保留调用接口；检查点元数据属于观察日志，不属于会话事实。
        with self._event_lock:
            if self._closed:
                raise RuntimeError(f"会话已经关闭：{self.id}")
            if self._event_store is None:
                raise RuntimeError(f"会话缺少事件存储：{self.id}")
            self._event_store.durability_barrier(
                expected_sequence=len(self.events),
            )

    def set_memory_control(
        self,
        *,
        use_memories: bool | None = None,
        generate_memories: bool | None = None,
    ) -> None:
        """通过事件修改当前聊天的记忆行为。"""
        changes: dict[str, bool] = {}
        if use_memories is not None:
            changes["use_memories"] = use_memories
        if generate_memories is not None:
            changes["generate_memories"] = generate_memories
        if changes:
            self.append_event("memory.control.changed", changes)

    def change_model(self, model: str, instructions: str) -> None:
        """在空闲边界切换当前会话的模型和配套基础提示词。

        Args:
            model: 服务端模型列表中的目标模型标识。
            instructions: 根据目标模型重新加载的基础提示词。

        Raises:
            RuntimeError: 当前回合仍在运行时抛出。
            ValueError: 模型名称或提示词为空时抛出。
        """
        selected = model.strip()
        if not selected:
            raise ValueError("模型名称不能为空")
        if not instructions.strip():
            raise ValueError("模型基础提示词不能为空")
        if self.active_task is not None and not self.active_task.done():
            raise RuntimeError("当前回合正在运行，不能切换模型")
        if selected == self.config.model and instructions == self.config.instructions:
            return
        self.append_event(
            "session.model.changed",
            {"model": selected, "instructions": instructions},
        )

    def mark_external_context_used(self) -> None:
        """通过事件标记当前聊天使用过外部上下文。"""
        if not self.used_external_context:
            self.append_event("session.external_context.used", {})

    async def steer(self, user_input: str) -> None:
        """把补充输入放入当前回合的 steering 队列。

        **这不是"排队等下一回合"的邮箱**：没有活动回合时直接抛错。它只服务于
        正在跑的回合，把新要求插到相邻模型采样之间的自然边界上（由 AgentLoop
        的闸门控制何时取走），从而不打断"工具调用 → 工具结果"的配对。

        Args:
            user_input: 新的用户输入。

        Raises:
            RuntimeError: 当前没有运行中的回合时抛出。
        """
        if self.active_task is None or self.active_task.done():
            raise RuntimeError("当前会话没有运行中的回合")
        await self.steering.put(user_input)  # 真正写进模型历史要等 Loop 的安全步骤边界。

    def interrupt(self) -> bool:
        """请求中断当前回合。

        **两个信号一起发**，缺一不可：
        * ``cancel_event.set()`` 是协作式的——回合循环每步开头检查它，有机会
          **体面收尾**（写 turn.interrupted、落盘、发事件）；
        * ``active_task.cancel()`` 是强制式的——取消只在 await 点生效，用来
          把卡在模型请求或工具执行里的任务拽出来。

        Returns:
            是否确实存在可中断的活动回合。没有时返回 ``False`` 而不是静默成功。
        """
        if self.active_task is None or self.active_task.done():
            return False
        self.cancel_event.set()  # 给循环一个可观察、可体面收尾的取消标记。
        self.active_task.cancel()  # 同时打断可能卡在网络或工具 await 中的任务。
        return True


class SessionStore:
    """提供创建、只读投影、恢复与分叉的事件溯源会话仓库。"""

    def __init__(self, state_dir: Path) -> None:
        """初始化会话仓库。

        Args:
            state_dir: 保存会话事件日志与投影缓存的目录。
        """
        self.state_dir = state_dir.resolve()

    def create(
        self,
        workspace: Path,
        config: SessionConfig,
        memory_control: MemoryControl | None = None,
    ) -> Session:
        """创建新会话。

        Args:
            workspace: Agent 工作区。
            config: 会话配置。
            memory_control: 当前聊天独立的记忆控制项。

        Returns:
            已持久化的新会话。
        """
        return Session.create(workspace, config, self.state_dir, memory_control)

    def resume(self, session_id: str) -> Session:
        """优先从事件日志按 ID 恢复会话。"""
        event_path = self.state_dir / f"{session_id}.session.jsonl"
        snapshot_path = self.state_dir / f"{session_id}.json"
        if event_path.is_file():
            return Session.load(event_path)
        if snapshot_path.is_file():
            return Session.load(snapshot_path)
        raise KeyError(f"会话不存在：{session_id}")

    def read(self, session_id: str) -> dict[str, Any]:
        """读取由权威事件流重建的当前投影。"""
        event_path = self.state_dir / f"{session_id}.session.jsonl"
        snapshot_path = self.state_dir / f"{session_id}.json"
        if event_path.is_file():
            return Session.inspect(event_path)
        if snapshot_path.is_file():
            return Session.inspect(snapshot_path)
        raise KeyError(f"会话不存在：{session_id}")

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        """按更新时间倒序列出会话摘要。

        Args:
            limit: 最大返回数量。

        Returns:
            不包含完整历史的会话摘要。
        """
        if not self.state_dir.exists():
            return []
        ids = {
            path.name.removesuffix(".session.jsonl")
            for path in self.state_dir.glob("session_*.session.jsonl")
        }
        ids.update(path.stem for path in self.state_dir.glob("session_*.json"))
        sessions = [self.read(session_id) for session_id in ids]
        sessions.sort(key=lambda item: float(item.get("updated_at", 0)), reverse=True)
        return [
            {
                "id": session["id"],
                "workspace": session["workspace"],
                "status": session.get("status", SessionStatus.IDLE.value),
                "updated_at": session.get("updated_at"),
                "turn_count": len(session.get("turns", [])),
                "event_count": int(session.get("projection_sequence", 0)),
            }
            for session in sessions[: max(limit, 0)]
        ]

    def fork(self, session_id: str) -> Session:
        """从指定会话派生新会话。

        Args:
            session_id: 源会话标识。

        Returns:
            具有独立 ID 和状态文件的子会话。
        """
        return self.resume(session_id).fork()
