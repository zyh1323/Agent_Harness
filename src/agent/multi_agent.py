"""提供学习级多 Agent 树、邮箱投递、等待与中断机制。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Callable

from src.sandbox.approvals import (
    ApprovalPolicy,
    ApprovalsReviewer,
)

if TYPE_CHECKING:
    from src.agent.loop import AgentLoop, TurnResult
    from src.agent.session import Session


class AgentStatus(str, Enum):
    """定义子 Agent 可观察的生命周期状态。"""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    INCOMPLETE = "incomplete"


RESUMABLE_STATUSES = frozenset({AgentStatus.INCOMPLETE, AgentStatus.INTERRUPTED})
"""可以继续而不是重做的终态。

``incomplete`` 表示子 Agent 用完步数但工作没出错，``interrupted`` 表示它
被中断；两者都保留了已有进展，父 Agent 应优先续跑，而不是从头重做。
"""


@dataclass(slots=True)
class AgentRecord:
    """保存本地 Agent 树中一个子 Agent 的状态。"""

    id: str
    name: str
    parent_id: str
    session: Session
    loop: AgentLoop
    status: AgentStatus = AgentStatus.RUNNING
    task: asyncio.Task[None] | None = None
    result: TurnResult | None = None
    mailbox: list[str] = field(default_factory=list)
    started: asyncio.Event = field(default_factory=asyncio.Event)

    def snapshot(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "parent_id": self.parent_id,
            "session_id": self.session.id,
            "status": self.status.value,
            "output": self.result.output_text if self.result else "",
            "error": self.result.error if self.result else None,
            "unread_messages": len(self.mailbox),
            # 显式暴露"可继续"语义，父 Agent 才能据此决定续跑还是重做。
            "resumable": self.status in RESUMABLE_STATUSES,
        }


LoopFactory = Callable[["Session"], "AgentLoop"]


class AgentManager:
    """协调一棵规模受限的子 ``AgentLoop`` 实例树。

    该实现保留 Codex 中适合教学的关键不变量：子 Agent 会分叉父级历史、拥有
    独立会话、接收引导或消息、支持中断，并且等待时不会阻塞无关子 Agent。
    """

    def __init__(
        self,
        loop_factory: LoopFactory,
        max_concurrent: int = 4,
        max_depth: int = 3,
    ) -> None:
        self._loop_factory = loop_factory
        self.max_concurrent = max(max_concurrent, 1)
        self.max_depth = max(max_depth, 1)
        self._records: dict[str, AgentRecord] = {}
        self._names: dict[str, str] = {}
        self._counter = 0

    async def spawn(self, parent: Session, task: str, name: str | None = None) -> AgentRecord:
        """分叉父会话并启动一个子 Agent 回合。

        Args:
            parent: 要分叉的父会话。
            task: 子 Agent 的首个任务。
            name: 可选的稳定公开名称。

        Returns:
            已启动的子 Agent 记录。

        Raises:
            RuntimeError: 并发子 Agent 数量已达到上限。
            ValueError: Agent 名称为空或重复。
        """
        running = sum(  # 并发上限只统计当前正在执行的子 Agent。
            record.status is AgentStatus.RUNNING
            for record in self._records.values()
        )
        if running >= self.max_concurrent:
            raise RuntimeError(f"并发子 Agent 已达到上限：{self.max_concurrent}")
        if parent.delegation_depth >= self.max_depth:  # 深度限制防止子 Agent 无限递归委派。
            raise RuntimeError(f"子 Agent 委派深度已达到上限：{self.max_depth}")
        self._counter += 1
        agent_id = f"agent_{self._counter}"
        public_name = (name or agent_id).strip()
        if not public_name or public_name in self._names:
            raise ValueError(f"Agent 名称为空或重复：{public_name!r}")
        child_policy = (  # 无自动审查能力时，子 Agent 不能阻塞等待终端审批。
            parent.config.approval_policy
            if parent.config.approvals_reviewer is ApprovalsReviewer.AUTO_REVIEW
            else ApprovalPolicy.NEVER
        )
        # 子 Agent 不能争抢终端，因此必须关掉需要人工确认的写审批：
        # 否则 apply_patch 会请求一个当前策略注定拒绝的审批，模型只能看到
        # "用户拒绝执行"，从而误判为权限被收回而不是配置冲突。
        child_config = replace(
            parent.config,
            approval_policy=child_policy,
            approve_writes=(
                parent.config.approve_writes
                if child_policy is ApprovalPolicy.ON_REQUEST
                else False
            ),
        )
        child = parent.fork(child_config)  # 复制稳定历史，但创建独立事件流与会话 ID。
        loop = self._loop_factory(child)  # 子 Agent 复用运行时依赖，不复用父 Session。
        record = AgentRecord(agent_id, public_name, parent.id, child, loop)
        self._records[agent_id] = record
        self._names[public_name] = agent_id
        record.task = asyncio.create_task(self._run(record, task))  # 后台运行，spawn 本身不等任务完成。
        await record.started.wait()  # 确认子回合真正启动后再把句柄交给调用方。
        return record

    async def _run(self, record: AgentRecord, prompt: str) -> None:
        from src.agent.loop import TurnResult, TurnStatus

        try:
            pending = [prompt, *record.mailbox]  # 启动前积压的消息与首个任务一起交给模型。
            record.mailbox.clear()  # 消息一旦转交给回合就不再保留为未读。
            run_task = asyncio.create_task(
                record.loop.run("\n\n".join(item for item in pending if item))
            )
            await asyncio.sleep(0)  # 让新建回合先获得一次事件循环执行机会。
            record.started.set()  # 只表示已经启动，不表示已经完成。
            result = await run_task
        except asyncio.CancelledError:
            record.result = TurnResult(
                record.session.active_turn_id or "",
                TurnStatus.INTERRUPTED,
                error="子 Agent 任务已取消",
            )
            record.status = AgentStatus.INTERRUPTED
            return
        except Exception as exc:
            record.result = TurnResult(
                record.session.active_turn_id or "",
                TurnStatus.FAILED,
                error=f"{type(exc).__name__}: {exc}",
            )
            record.status = AgentStatus.FAILED
            return
        record.result = result  # TurnResult 是子 Agent 最终输出的权威进程内表示。
        record.status = {  # 将 Loop 的回合状态映射为多 Agent 层状态。
            TurnStatus.COMPLETED: AgentStatus.COMPLETED,
            TurnStatus.FAILED: AgentStatus.FAILED,
            TurnStatus.INTERRUPTED: AgentStatus.INTERRUPTED,
            TurnStatus.INCOMPLETE: AgentStatus.INCOMPLETE,
        }[result.status]

    def resolve(self, target: str, caller_id: str | None = None) -> AgentRecord:
        """根据 Agent ID 或稳定名称解析记录。

        Args:
            target: Agent ID 或稳定名称。

        Returns:
            对应的 Agent 记录。

        Raises:
            KeyError: 指定的 Agent 不存在。
        """
        agent_id = self._names.get(target, target)  # 公开名称优先映射，ID 也可直接使用。
        try:
            record = self._records[agent_id]
        except KeyError as exc:
            raise KeyError(f"Agent 不存在：{target}") from exc
        if caller_id is not None and record.parent_id != caller_id:  # 只能控制自己的直接子节点。
            raise PermissionError(f"当前 Agent 无权控制目标：{target}")
        return record

    async def send(
        self, target: str, message: str, *, wake: bool = True,
        caller_id: str | None = None,
    ) -> AgentRecord:
        """投递消息、引导运行中的子 Agent，或让已结束的子 Agent 继续工作。

        已结束的子 Agent 只有在完成、失败或中断后才会走到这里；由于它的
        会话历史被保留，这里新开的是一个"追问回合"，因此状态为
        ``incomplete`` 或 ``interrupted`` 时是在已有进展上继续，而不是重做。

        Args:
            target: 目标 Agent ID 或名称。
            message: 要投递的消息。
            wake: 是否唤醒或引导目标 Agent。

        Returns:
            更新后的 Agent 记录。
        """
        record = self.resolve(target, caller_id)
        if not wake:
            record.mailbox.append(message)  # 仅投递，不改变目标 Agent 的运行状态。
            return record
        pending = [*record.mailbox, message]
        record.mailbox.clear()
        combined = "\n\n".join(pending)
        if record.status is AgentStatus.RUNNING:
            await record.loop.steer(combined)  # 运行中消息在下一个安全步骤边界进入历史。
        else:
            # 运行中走 steering，其余终态都在保留历史的前提下新开一个追问回合：
            # 完成/失败/中断/未做完四者共用同一条续跑路径，``resumable``
            # 只用来告诉父 Agent 这次续跑是"接着做"还是"重新交代"。
            record.status = AgentStatus.RUNNING
            record.result = None
            record.started = asyncio.Event()
            record.task = asyncio.create_task(self._run(record, combined))  # 沿用原 Session 开新回合。
            await record.started.wait()  # 返回前确保状态不是尚未调度的假 RUNNING。
        return record

    def take_mailbox(self, target: str) -> list[str]:
        """按投递顺序取出未触发唤醒的排队消息。

        Args:
            target: 目标 Agent ID 或名称。

        Returns:
            已取出的消息列表。
        """
        record = self.resolve(target)
        messages = list(record.mailbox)  # 复制后返回，避免调用方持有内部列表引用。
        record.mailbox.clear()  # take 采用消费语义，同一消息只会被取一次。
        return messages

    async def wait(
        self, targets: list[str], timeout_seconds: float | None = None,
        *, caller_id: str | None = None,
    ) -> list[dict[str, object]]:
        """等待至少一个选定子 Agent 到达终态。

        Args:
            targets: 要等待的 Agent ID 或名称列表。
            timeout_seconds: 可选的最长等待秒数。

        Returns:
            所有选定 Agent 的当前状态快照，并附带仍可继续的 Agent 名称。
        """
        records = [self.resolve(target, caller_id) for target in targets]  # 等待前统一做权限校验。
        pending = [record.task for record in records if record.task and not record.task.done()]
        if pending:
            await asyncio.wait(  # 任意一个完成就返回，不拖住已可处理的结果。
                pending,
                timeout=timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        snapshots = [record.snapshot() for record in records]
        resumable = [
            str(snapshot["name"])
            for snapshot in snapshots
            if snapshot.get("resumable")
        ]
        for snapshot in snapshots:
            if snapshot.get("resumable"):
                # 把可继续的语义直接写进每个快照的说明位，避免父 Agent
                # 只看到状态字符串就把 incomplete 当成失败而整段重做。
                snapshot["note"] = (
                    "该 Agent 未失败但未做完，请用 send_agent 发送后续指令继续，"
                    "不要从头重做。"
                )
        if resumable:
            return [
                *snapshots,
                {
                    "resumable_agents": resumable,
                    "note": "以上 Agent 可以继续；重复 spawn 会浪费已有进展。",
                },
            ]
        return snapshots

    def interrupt(
        self, target: str, *, caller_id: str | None = None
    ) -> dict[str, object]:
        """请求中断并返回中断前的状态快照。

        Args:
            target: 目标 Agent ID 或名称。

        Returns:
            中断请求发出前的状态快照。
        """
        record = self.resolve(target, caller_id)
        snapshot = record.snapshot()
        snapshot["interrupted"] = record.loop.interrupt()  # 返回值说明取消信号是否实际发出。
        return snapshot

    def list(self, parent_id: str | None = None) -> list[dict[str, object]]:
        """列出已知子 Agent，并可限定到一个父会话。

        Args:
            parent_id: 可选的父会话 ID。

        Returns:
            匹配的子 Agent 状态快照列表。
        """
        return [
            record.snapshot()
            for record in self._records.values()
            if parent_id is None or record.parent_id == parent_id
        ]
