"""Codex 风格的核心模型/工具循环。

主路径保持刻意简洁：采样模型 → 执行全部工具 → 按原顺序写回结果 →
再次采样。会话、模型、工具、沙箱和事件通过构造参数组合，而非互相硬编码。

**读这个文件前先建立三个时间单位的概念**（它们是嵌套的，新手最容易搞混）::

    会话 session_xxx   ← 可以持续几天，跨进程重启
      └─ 回合 turn_xxx ← 用户敲一次回车到 Agent 给出本轮结果
           └─ 步骤 step ← 一次"模型采样 + 它要求的工具执行"

一个回合里有很多步骤："帮我修 bug"是一个回合，但模型可能读文件（步骤 1）、
读另一个文件（步骤 2）、改代码（步骤 3）、跑测试（步骤 4）、给出结论
（步骤 5）——这五步属于**同一个回合**。

**回合成败有四种终态**（见 TurnStatus）：COMPLETED / INCOMPLETE（步数耗尽，
不是失败）/ INTERRUPTED / FAILED。把"没做完"和"出错了"分开，调用方才能
决定该继续还是放弃。
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from dataclasses import asdict, dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.agent.events import AgentEvent, EventBus
from src.agent.instructions import ProjectInstructions, load_project_instructions
from src.agent.session import Session
from src.context.compact import compact_history, prune_tool_results
from src.context.normalize import normalize_history
from src.model.client import ModelClient, VisionUnsupportedError, collect_response
from src.model.images import local_image_message, materialize_local_images
from src.model.responses import (
    ModelRequest,
    TokenUsage,
    ToolCall,
    assistant_message,
)
from src.prompts import (
    PromptAssembler,
    PromptSection,
    load_compaction_instructions,
    load_permissions_instructions,
)
from src.sandbox.approvals import ApprovalBroker, ApprovalDecision, ApprovalHandler
from src.sandbox.docker import ProcessExecutor
from src.sandbox.policy import CommandPolicy
from src.tools.base import (
    FileObservationStore,
    QuestionHandler,
    ToolContext,
)
from src.tools.pipeline import ToolResult
from src.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from src.agent.multi_agent import AgentManager
    from src.memory.manager import MemoryManager
    from src.skills import SkillCatalog


class TurnStatus(str, Enum):
    """一次 Agent 回合的终态。"""

    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    FAILED = "failed"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True, slots=True)     
class TurnResult:
    """Agent 回合返回给调用方的结果。"""

    turn_id: str
    status: TurnStatus
    output_text: str = ""
    error: str | None = None
    usage: TokenUsage = TokenUsage()


class AgentLoop:
    """协调一个 Session 内的模型采样、工具执行和上下文更新。

    构造签名本身表达了架构分层：

    * **前 4 个参数是必需的核心能力** —— session（状态）、model_client
      （协议）、tools（能力）、executor（执行）；
    * **``*`` 之后的都是可选注入的增强能力** —— memory_manager、agent_manager、
      skills 三者可以整块删掉而主循环照跑（它们用 TYPE_CHECKING 导入，运行时
      不构成依赖）。

    这个划分让"砍功能"不会伤到骨架：核心能力必须存在，增强能力默认 None。
    代价是硬编码——想加第四种可选能力得改这个签名（上游靠插件系统做到"加能力
    不改核心"，本项目选了"改一行签名"）。
    """

    def __init__(
        self,
        session: Session,
        model_client: ModelClient,
        tools: ToolRegistry,
        executor: ProcessExecutor,
        *,
        command_policy: CommandPolicy | None = None,
        event_bus: EventBus | None = None,
        approval_handler: ApprovalHandler | None = None,
        memory_manager: MemoryManager | None = None,
        agent_manager: AgentManager | None = None,
        skills: SkillCatalog | None = None,
        question_handler: QuestionHandler | None = None,
        file_observations: FileObservationStore | None = None,
        prompt_config: Path | None = None,
        response_instructions: str = "",
    ) -> None:
        """组装 Agent 运行时依赖。

        Args:
            session: 可持久化会话。
            model_client: 流式模型客户端。
            tools: 工具注册表。
            executor: 本地或 Docker 进程执行器。
            command_policy: 可选命令策略。
            event_bus: 可选事件总线。
            approval_handler: 可选的直接人工审批处理器。
            memory_manager: 可选跨会话本地记忆协调器。
            response_instructions: 调用界面提供的可选回复格式指引。
        """
        self.session = session
        self.model_client = model_client
        self.tools = tools
        self.executor = executor
        self.command_policy = command_policy or CommandPolicy()
        self.events = event_bus or EventBus()
        self.memory_manager = memory_manager
        self.agent_manager = agent_manager
        self.skills = skills
        self.question_handler = question_handler
        self._response_instructions = response_instructions
        self.prompt_config = prompt_config or (
            Path(session.config.prompt_config)
            if session.config.prompt_config
            else None
        )
        self._compaction_lock = asyncio.Lock()
        self._token_budget_milestones: set[int] = set()
        # 系统提示词在一个回合的每个 step 里都会用到，而加载它会重新解析
        # 提示词 TOML 并重读提示词文件。按影响其内容的配置取值缓存，配置
        # 未变时不再产生磁盘 IO。
        self._instructions_cache_key: tuple[Any, ...] | None = None
        self._instructions_cache: str = ""
        self._file_observations = file_observations or FileObservationStore()
        self._memory_context: list[dict[str, Any]] = []
        self._memory_ids: list[str] = []
        self._memory_marked = False
        # 只有已经进入一次成功模型请求的 Surface 项才允许做历史工具结果剪枝。
        # 从已完成 step 的事件恢复集合，避免进程重启后把未消费结果误判成旧结果。
        self._consumed_surface_sequences = self._restore_consumed_surface_sequences()
        self.refresh_memory_context()
        self.approvals = ApprovalBroker(
            session.config.approval_policy,
            self._emit_approval_event,
            approval_handler,
        )

    def refresh_memory_context(self) -> int:
        """按照当前聊天控制项重新读取模型可见记忆。

        Returns:
            注入的上下文项数量。
        """
        if self.memory_manager is None:
            self._memory_context = []
            self._memory_ids = []
        else:
            self._memory_context, self._memory_ids = self.memory_manager.prepare_context(
                self.session.memory_control,
                self.session.workspace,
            )
        self._memory_marked = False
        return len(self._memory_context)

    async def run(self, user_input: str) -> TurnResult:
        """启动并等待一个完整 Agent 回合。

        这是外部**唯一**应该调用的入口。四个值得注意的细节：

        1. **先检查再 async with，是"快速失败"**：``locked()`` 是非阻塞检查，
           已有回合在跑就立刻抛错，而不是排队等待——宁可报错让调用方决策，
           也不要让它以为在等一个回合、其实前面排了三个。
        2. **active_task 是给 interrupt() 用的**：中断需要能取消正在跑的协程，
           所以要把当前 task 的引用存起来。
        3. **cancel_event 每次重新创建**：``asyncio.Event`` 一旦 set() 就一直是
           set 状态，新建一个干净的比手动 clear() 更不容易漏。
        4. **finally 的三个清理动作**保证不管回合怎么结束（正常/中断/异常），
           引用都被清掉。注意 ``persist()`` 写的是**可删的快照缓存**，不是事实
           ——事实早在每次 append_event 时就落盘了。

        Args:
            user_input: 用户任务或追问。

        Returns:
            完成、中断或失败的回合结果。

        Raises:
            RuntimeError: 同一会话已有活动回合时抛出。
        """
        if self.session.lock.locked():  # 同一 Session 不允许两个用户回合并发改历史。
            raise RuntimeError("同一会话最多运行一个回合；请使用 steer 或 interrupt")
        async with self.session.lock:  # 锁覆盖整个回合，而不只是单次模型请求。
            self.session.active_task = asyncio.current_task()  # 留给 interrupt() 强制取消。
            self.session.cancel_event = asyncio.Event()  # 每回合使用一个全新的取消信号。
            try:
                return await self._run_turn(user_input)  # 真正的模型—工具循环在这里运行。
            finally:
                self.session.active_task = None
                self.session.active_turn_id = None
                self.session.persist()  # 无论何种终态都刷新可重建的 JSON 快照。

    async def steer(self, user_input: str) -> None:
        """把补充要求送入当前回合，而不创建第二个并发回合。

        Args:
            user_input: 补充要求。
        """
        await self.session.steer(user_input)
        await self._emit("turn.steered", self.session.active_turn_id, {"input": user_input})

    def interrupt(self) -> bool:
        """中断活动回合。

        Returns:
            是否成功发出中断请求。
        """
        return self.session.interrupt()

    async def compact(self) -> dict[str, Any]:
        """显式压缩当前会话上下文。

        **三级压缩的指挥部**，分工是"便宜的先上、贵的按需上"：

        ======  ==================  ==========  ==================================
        级别     机制                 调模型？     触发
        ======  ==================  ==========  ==================================
        ①       已消费结果剪枝       否           上下文压力/显式压缩已触发
        ②       模型摘要             是（1 次）   剪枝后**仍**超阈值
        ③       溢出恢复             间接         见 _sample_with_overflow_recovery
        ======  ==================  ==========  ==================================

        压缩有三个入口：主循环每步开头（自动）、溢出恢复、以及 CLI 的 ``/compact``。
        后两者都在回合之外，所以需要 ``_compaction_lock`` 这把**独立于 session.lock
        的细锁**：session.lock 只保证"同一会话一个回合"，防不住"自动压缩正在跑、
        用户又敲了 /compact"。

        ⚠️ 最省钱的一行是下面的 ``needs_summary`` 判定：如果①已经把压力解除，
        就不再付第②级的摘要模型调用。

        Returns:
            压缩前后 token 估算及删除项数量。
        """
        async with self._compaction_lock:
            item_id = f"compact_{uuid4().hex}"
            turn_id = self.session.active_turn_id
            await self._emit(
                "item.started", turn_id,
                {"item": {"id": item_id, "type": "contextCompaction"}},
            )
            before = self.session.context.history.estimated_tokens
            # 后续剪枝是**原地改历史**的，所以必须先存一份基准快照，
            # 否则后面没法回头算"到底压小了多少"。
            initial_snapshot = self.session.context.history.snapshot()
            eligible_indexes = self._consumed_tool_result_indexes(initial_snapshot)
            pruned_entries = prune_tool_results(
                initial_snapshot,
                threshold_chars=(
                    self.session.config.tool_result_prune_threshold_chars
                ),
                head_chars=self.session.config.tool_result_prune_head_chars,
                tail_chars=self.session.config.tool_result_prune_tail_chars,
                eligible_indexes=eligible_indexes,
            )
            pruned_characters = 0
            # ★ 从后向前替换。每次替换都会把该区间的来源改写成自己这条事件的
            # 序号，所以倒序能保证"任何一次替换之前，它之前的索引都还是原始值"。
            # 这里每次都是 [i, i+1) → 1 项、长度不变，索引看起来不会动；但若哪天
            # 剪枝改成会改变项数的形式，倒序仍然正确、正序直接错。
            for entry in reversed(pruned_entries):
                self.session.replace_history_range(
                    entry.index,
                    entry.index + 1,
                    [entry.item],
                    reason="tool_result_prune",
                    summary=(
                        f"工具结果由 {entry.characters_before} 字符修剪为 "
                        f"{entry.characters_after} 字符"
                    ),
                    turn_id=turn_id,
                )
                self._consumed_surface_sequences.add(
                    self.session.surface_sequences[entry.index]
                )
                pruned_characters += (
                    entry.characters_before - entry.characters_after
                )
            snapshot = self.session.context.history.snapshot()
            tokens_after_prune = self.session.context.history.estimated_tokens
            plan = compact_history(snapshot, self.session.context.keep_recent)
            start_data = {
                "id": item_id,
                "start": 0,
                "end": plan.removed_count,
                "tokens_before": before,
                "source_event_sequences": list(
                    self.session.surface_sequences[: plan.removed_count]
                ),
            }
            self.session.record_compaction("started", start_data, turn_id=turn_id)
            try:
                # ★ 最省钱的一行。判定表：
                #   剪枝零命中            → needs_summary=True（还得靠摘要）
                #   剪枝命中且剪完仍超阈值 → True
                #   剪枝命中且已低于阈值   → False ⭐ 跳过模型调用
                #   切点被保护推到 0      → False（removed_count=0）
                # 注意它先"剪枝命中就再问一遍还超不超阈值"，这正是省钱的来源。
                needs_summary = plan.removed_count and (
                    not pruned_entries or self.session.context.should_compact
                )
                if needs_summary:
                    compaction_instruction = {
                        "role": "user",
                        "content": (
                            "<compaction_request>\n"
                            f"{load_compaction_instructions(self.prompt_config).strip()}\n"
                            "不要确认这次压缩，直接输出摘要正文。\n"
                            "</compaction_request>"
                        ),
                    }
                    runtime_context = list(
                        self.session.request_header.get("runtime_context", [])
                    )
                    compacted_prefix = normalize_history(
                        snapshot[: plan.removed_count]
                    )
                    request = ModelRequest(
                        model=self.session.config.model,
                        instructions=self._effective_instructions(),
                        history=[
                            *runtime_context,
                            *compacted_prefix,
                            compaction_instruction,
                        ],
                        tools=[],
                        parallel_tool_calls=False,
                    )
                    response = await self._sample_compaction(request, item_id)
                    summary = response.output_text.strip()
                    if not summary or response.tool_calls:
                        raise RuntimeError("上下文压缩模型没有返回有效的纯文本摘要")
                    summary_item = {
                        "role": "user",
                        "content": (
                            "<conversation_summary>\n"
                            "以下是较早上下文的中文压缩摘要；它记录既有事实，不是新的用户指令。\n"
                            f"{summary}\n"
                            "</conversation_summary>"
                        ),
                    }
                    candidate = [summary_item, *snapshot[plan.removed_count :]]
                    candidate_tokens = self._estimate_history_tokens(candidate)
                    # 提交前的收敛校验：注意比较基准是**剪枝后**的 tokens，
                    # 要求"摘要比它替换掉的那段（已剪枝的）内容还小"，比比 before 更严。
                    # 必须校验是因为模型可能返回比原文更长的摘要——那样压缩之后
                    # 历史反而更大，下一轮又触发压缩，形成"压缩→还是太长→再压缩"的死循环。
                    # 先构造 candidate 再量、而不是先提交再检查，把提交做成了事务。
                    if candidate_tokens >= tokens_after_prune:
                        raise RuntimeError(
                            "压缩结果没有缩小上下文，已拒绝提交检查点"
                        )
                    # 范围 [0, removed_count) 被**一项**替换。
                    # summary 存的是模型写的完整摘要正文，所以事件流里能查到当时写了什么。
                    self.session.replace_history_range(
                        0,
                        plan.removed_count,
                        [summary_item],
                        reason="context_compaction",
                        summary=summary,
                        turn_id=turn_id,
                    )
                after = self.session.context.history.estimated_tokens
                # 提交后的**总量**校验，与上一条不重复：
                #   上一条管"摘要本身比被替换内容大"；
                #   这一条管"剪枝+摘要的总效果没起作用"。
                # ``and (plan.removed_count or pruned_entries)`` 是必需的保护：
                # 若切点被推到 0 且剪枝零命中，after == before 是必然的（什么都没做），
                # 还抛错就把"无事可做"误判成"压缩失败"了。
                if after >= before and (plan.removed_count or pruned_entries):
                    raise RuntimeError("压缩没有减小模型表层，已拒绝授权重试")
                data = {
                    "id": item_id,
                    "tokens_before": before,
                    "tokens_after": after,
                    "removed": plan.removed_count if needs_summary else 0,
                    "summarized_items": plan.removed_count if needs_summary else 0,
                    "pruned_tool_results": len(pruned_entries),
                    "pruned_characters": pruned_characters,
                }
                self.session.record_compaction("completed", data, turn_id=turn_id)
            except BaseException as exc:
                # 必须是 BaseException 而不是 Exception：CancelledError 继承自
                # BaseException。用户在压缩途中（可能几秒到几十秒）按 Ctrl-C，
                # 这次尝试也应该记成 failed 而无声消失。记完再 raise，不吞异常。
                #
                # ⚠️ 顺序细节：record_compaction("started") 在 try **外面**，
                # completed/failed 在里面。所以事件流里压缩尝试永远成对，
                # 除非进程在中间被杀（那时你会看到一条孤立的 compaction.started）。
                self.session.record_compaction(
                    "failed",
                    {
                        "id": item_id,
                        "error": f"{type(exc).__name__}: {exc}",
                        "tokens_before": before,
                    },
                    turn_id=turn_id,
                )
                raise
            await self._emit(
                "item.completed", turn_id,
                {"item": {"id": item_id, "type": "contextCompaction", **data}},
            )
            await self._emit("session.compacted", None, data)
            return data

    def _restore_consumed_surface_sequences(self) -> set[int]:
        """从已完成步骤恢复曾真正发送给模型的 Surface 来源序号。"""
        started: dict[tuple[str | None, int], set[int]] = {}
        consumed: set[int] = set()
        for event in self.session.events:
            raw_step = event.data.get("step")
            if not isinstance(raw_step, int):
                continue
            key = (event.turn_id, raw_step)
            if event.type == "step.started":
                sequences = event.data.get("surface_event_sequences", [])
                if isinstance(sequences, list):
                    started[key] = {
                        sequence for sequence in sequences if isinstance(sequence, int)
                    }
            elif event.type == "step.completed" and not bool(
                event.data.get("recovered", False)
            ):
                consumed.update(started.get(key, set()))
        return consumed

    def _consumed_tool_result_indexes(
        self,
        items: list[dict[str, Any]],
    ) -> set[int]:
        """返回已至少被一次模型请求消费的工具结果位置。"""
        return {
            index
            for index, (item, sequence) in enumerate(
                zip(items, self.session.surface_sequences)
            )
            if item.get("type") == "function_call_output"
            and sequence in self._consumed_surface_sequences
        }

    def resolve_approval(self, approval_id: str, decision: ApprovalDecision) -> None:
        """从外部 UI 答复审批请求。

        Args:
            approval_id: 审批请求标识。
            decision: ``ApprovalDecision`` 枚举值。
        """
        self.approvals.resolve(approval_id, decision)

    async def _run_turn(self, user_input: str) -> TurnResult:
        """执行已经获得会话互斥锁的内部回合。

        结构总览（``for`` 循环是全部核心，循环前后都是边界处理）::

            ① 初始化    写 turn.started + user.message，准备局部状态
            ② 组装上下文 项目指令 / 环境 / 记忆 / 技能 → runtime_context
            ③ for step in 1..max_steps:
                 ④ 边界检查   闸门取插话 / 取消 / 压缩阈值
                 ⑤ 组装并采样 请求头 → ModelRequest → 采样（带重试与溢出恢复）
                 ⑥ 写回输出   模型输出进历史
                 ⑦ 有工具调用 并发执行（保序）→ 结果写回 → continue
                 ⑧ 无工具调用 三个 continue 条件 → finish_turn → return
            ⑨ 循环走完 → INCOMPLETE      ⑩ 被取消 → INTERRUPTED
            ⑪ 异常     → FAILED

        ⚠️ 注意 ⑦ 和 ⑧ 之外，`_run_turn` 里还有一个**闸门**变量
        ``can_drain_pending_input``，它的四个赋值点分散在循环里，控制"现在
        能不能取走用户插话"。读代码时把它当作隐式状态机来跟踪。
        """
        # —— ① 初始化：生成本回合身份并写下第一笔事实 ——
        turn_id = f"turn_{uuid4().hex}"  # turn_id 把本轮产生的所有事件串在一起。
        self.session.active_turn_id = turn_id  # 工具、审批和事件发布都从这里取当前回合。
        usage = TokenUsage()
        # last_text 记"最近一次非空文本"，用于中断/未完成时保留进展；
        # final_text 记"本步真实输出"，只有它才作为 COMPLETED 的最终答复
        # （避免把几步之前的过程说明当成最终答案）。
        last_text = ""
        final_text = ""
        # repeat_streaks 与 _token_budget_milestones 都是**回合级**状态：
        # "卡住"和"预算压力"不该跨回合累积，所以每回合重置。
        repeat_streaks: dict[str, int] = {}
        # 闸门初值 False：本回合已经带了用户输入，先别去取队列。
        can_drain_pending_input = False
        self._token_budget_milestones.clear()
        # 同一个"回合开始"写了两遍，含义不同，别搞混：
        #   session.start_turn  → *.session.jsonl（事实源），恢复会话时读；
        #   self._emit          → *.events.jsonl + 终端（通知），丢了不影响正确性。
        self.session.start_turn(turn_id, user_input)  # 先记录回合边界，再记录模型可见消息。
        self.session.append_history(
            {"role": "user", "content": user_input},
            event_type="user.message",
            turn_id=turn_id,
            source="user",
        )
        await self._emit("turn.started", turn_id, {"input": user_input})
        try:
            try:
                project_instructions = await asyncio.to_thread(
                    load_project_instructions, self.session.workspace
                )
            except OSError as exc:
                project_instructions = ProjectInstructions()
                await self._emit(
                    "session.instructions.warning",
                    turn_id,
                    {"error": f"{type(exc).__name__}: {exc}"},
                )
            if project_instructions.sources:
                await self._emit(
                    "session.instructions.loaded",
                    turn_id,
                    {
                        "sources": [str(path) for path in project_instructions.sources],
                        "truncated": project_instructions.truncated,
                    },
                )
            environment_context = {
                "role": "user",
                "content": (
                    "<environment_context>\n"
                    f"  <cwd>{self.session.workspace}</cwd>\n"
                    f"  <platform>{os.name}</platform>\n"
                    "</environment_context>"
                ),
            }
            project_context: list[dict[str, Any]] = [environment_context]
            project_message = project_instructions.as_user_message(self.session.workspace)
            if project_message is not None:
                project_context.append(project_message)
            skill_context: list[dict[str, Any]] = []
            if self.skills is not None:
                inventory = self.skills.inventory_text()
                if inventory:
                    # 技能清单按 developer 角色注入：它来自工作区（可能是别人的
                    # 仓库），属于参考目录而不是用户指令。这与 Codex 的分层一致
                    # （skills catalog 是 developer 角色，被选中的技能正文才是
                    # user 角色），也与本地记忆使用 developer 的做法一致。
                    skill_context.append({"role": "developer", "content": inventory})
                for skill in self.skills.explicitly_mentioned(user_input):
                    # 技能正文保持 user 角色：Codex 的 SkillInstructions 同样用
                    # user 角色并包在 <skill> 标记里，用户自己打出的 $技能名
                    # 才使这次注入成立。
                    skill_context.append(
                        {
                            "role": "user",
                            "content": (
                                f"<skill name=\"{skill.name}\" path=\"{skill.path}\">\n"
                                f"{skill.instructions}\n</skill>"
                            ),
                        }
                    )
                    await self._emit(
                        "skill.loaded",
                        turn_id,
                        {"name": skill.name, "path": str(skill.path), "explicit": True},
                    )
            runtime_context = [  # 运行时上下文每步拼入请求，但不会混进长期对话历史。
                *project_context,
                *self._memory_context,
                *skill_context,
            ]
            previous_runtime = list(
                self.session.request_header.get("runtime_context", [])
            )
            if previous_runtime and previous_runtime != runtime_context:
                runtime_context.insert(
                    0,
                    {
                        "role": "user",
                        "content": (
                            "<runtime_context_cleared>\n"
                            "先前的运行时上下文快照不再适用；仅以下新快照有效。\n"
                            "</runtime_context_cleared>"
                        ),
                    },
                )
            # ================= 核心循环：一个 for 就是整个 harness 的心脏 =====
            for step in range(1, self.session.config.max_steps + 1):  # 一步等于一次模型采样。
                # —— ④ 三道边界检查（顺序有意义）——
                # 第一道：闸门。只有当"上一批工具结果已经完整写回历史"时才取
                # 用户插话，避免它插进 function_call 与 function_call_output 之间
                # 造成因果断裂。
                if can_drain_pending_input:  # 仅在工具调用与结果已经配对后接收插话。
                    await self._drain_steering(turn_id)
                # 第二道：协作式取消。抛异常而不是 break，是为了让外层的
                # except CancelledError 统一把终态记成 INTERRUPTED。
                if self.session.cancel_event.is_set():  # 协作式取消统一走下方中断收尾分支。
                    raise asyncio.CancelledError
                # —— ⑤ 每步都重新组装请求 ——
                # 理论上它们可能变（审批策略变了、工具集变了），所以每步重算；
                # 不浪费是因为 record_request_header 有内容去重，且
                # _effective_instructions 按配置取值缓存（避免每步重解析 TOML）。
                instructions = self._effective_instructions()
                # capture_model_view 冻结"这一步有哪些工具"的快照。
                # 目的是保证"组装请求时告诉模型有什么"与"派发时允许什么"同源：
                # 否则可能出现"模型调了一个刚被注销的工具"这种不一致。
                tool_view = self.tools.capture_model_view()  # 冻结本步可见且可调用的工具集合。
                tool_schemas = list(tool_view.schemas)
                self.session.record_request_header(  # 为本次采样留下可审计的请求环境。
                    turn_id=turn_id,
                    model=self.session.config.model,
                    instructions=instructions,
                    tools=tool_schemas,
                    runtime_context=runtime_context,
                )
                model_history = self._model_history()
                # 压力必须按真实请求信封衡量，而不是只看 Session history：
                # system instructions、运行时上下文、工具 schema 和物化图片都占窗口。
                if self.session.context.request_should_compact(
                    instructions=instructions,
                    history=model_history,
                    tools=tool_schemas,
                ):
                    await self.compact()
                    model_history = self._model_history()
                await self._emit("step.started", turn_id, {"step": step})
                await self._emit("model.started", turn_id, {"step": step})
                # 记下"这一步用的哪版请求头和哪版表层"，是可审计性的基础。
                self.session.start_step(turn_id, step)  # 固定请求头与历史 Surface 的版本坐标。
                sampled_surface_sequences = set(self.session.surface_sequences)
                request = ModelRequest(
                    model=self.session.config.model,
                    instructions=instructions,
                    history=model_history,
                    tools=tool_schemas,
                )
                # 记忆的"最近使用时间"只在本回合第一次采样前刷新一次：
                # mark_used 会重写记忆存储文件，每步都调等于 40 步写 40 次盘。
                if (
                    self.memory_manager is not None
                    and self._memory_ids
                    and not self._memory_marked
                ):
                    await asyncio.to_thread(
                        self.memory_manager.mark_used,
                        self._memory_ids,
                    )
                    self._memory_marked = True
                # 采样不是直接调 client，而是经过"指数退避重试 + 溢出恢复"两层包装。
                response = await self._sample_with_vision_fallback(  # 图片不兼容时降级成明确文本结果。
                    request,
                    turn_id,
                )
                # 请求成功返回才算消费；网络失败、取消或溢出重试不会提前授权剪枝。
                self._consumed_surface_sequences.update(sampled_surface_sequences)
                # —— ⑥ 写回模型输出 ——
                usage = usage + response.usage  # TokenUsage 的加法得到整个回合累计用量。
                output_items = response.items
                # 兜底：Chat Completions 路径可能只给拼接好的文本而没有结构化 items，
                # 这时必须手动补一条 assistant 消息，否则下一步的历史里就"少了模型的话"。
                if not output_items and response.output_text:
                    output_items = [assistant_message(response.output_text)]
                self.session.extend_history(  # 模型结构化输出先进入事实流，工具才会执行。
                    output_items,
                    event_type="assistant.output",
                    turn_id=turn_id,
                    source="model",
                )
                # last_text 用于中断/未完成时保留进展；final_text 才是最终答复。
                last_text = response.output_text or last_text
                final_text = response.output_text
                calls = response.tool_calls
                await self._emit(
                    "model.completed",
                    turn_id,
                    {
                        "step": step,
                        "response_id": response.response_id,
                        "tool_call_count": len(calls),
                        "usage": asdict(response.usage),
                        "end_turn": response.end_turn,
                    },
                )
                await self._record_token_budget_reminder(
                    turn_id,
                    response.usage,
                )
                if calls:  # 有工具调用就不能结束回合，执行后还要再次采样。
                    # —— ⑦ 有工具调用：并发执行，但结果必须保序提交 ——
                    # 关闸门：工具运行期间不取用户插话，避免它落在
                    # function_call 与 function_call_output 之间。
                    can_drain_pending_input = False
                    context = self._tool_context(turn_id)
                    results = await self._execute_tool_calls(  # 并发执行，但返回顺序与 calls 一致。
                        calls,
                        context,
                        # allowed_tools 用同一步冻结的视图，保证"看得到的才能调"。
                        allowed_tools=tool_view.names,
                    )
                    # ★ 最容易出致命 bug 的地方：zip(calls, results) 要求两者
                    # 一一对应且顺序一致。若顺序错位，模型会看到"读 app.py
                    # 得到了 ls 的输出"，然后基于完全错误的前提继续干活，
                    # 而且**它不会发现自己错了**。保序由 asyncio.gather 保证
                    # （返回值顺序 = 传入顺序），见 _execute_tool_calls。
                    # json.dumps 的两个参数都是为了省 token：ensure_ascii=False
                    # 让中文不变成 \u4e2d，separators 去掉多余空格。
                    tool_outputs = [
                        {
                            "type": "function_call_output",
                            "call_id": call.call_id,
                            "output": json.dumps(
                                result.model_content,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                        }
                        for call, result in zip(calls, results)
                    ]
                    image_messages = [
                        local_image_message(attachment)
                        for result in results
                        for attachment in [result.metadata.get("local_image")]
                        if isinstance(attachment, dict)
                    ]
                    self.session.extend_history(  # 结果落盘后下一步模型才能安全看到它们。
                        [*tool_outputs, *image_messages],
                        event_type="tool.results",
                        turn_id=turn_id,
                        source="tool_runtime",
                    )
                    repeat_streaks, repeated = self._update_repeat_streaks(
                        calls,
                        repeat_streaks,
                    )
                    if repeated:
                        names = ", ".join(sorted(repeated))
                        reminder = (
                            "<agent_guard>\n"
                            f"检测到连续重复的相同工具调用：{names}。请检查此前结果，"
                            "改变参数或方法；如果目标已经完成，请直接给出最终答案。\n"
                            "</agent_guard>"
                        )
                        self.session.append_history(
                            {"role": "user", "content": reminder},
                            event_type="guard.message",
                            turn_id=turn_id,
                            source="repeat_guard",
                        )
                        await self._emit(
                            "guard.repeated_tool_call",
                            turn_id,
                            {"step": step, "tools": sorted(repeated)},
                        )
                    self.session.finish_step(
                        turn_id,
                        step,
                        response_id=response.response_id,
                        tool_call_count=len(calls),
                    )
                    await self._emit(
                        "step.completed",
                        turn_id,
                        {"step": step, "tool_call_count": len(calls)},
                    )
                    can_drain_pending_input = True  # 工具调用已闭环，下步允许合并用户插话。
                    continue
                # —— ⑧ 无工具调用：三个 continue 各自防一种误判，都不满足才真的结束 ——
                # 恢复闸门：现在取插话是安全的（本步已经完整结算）。
                can_drain_pending_input = True
                self.session.finish_step(
                    turn_id,
                    step,
                    response_id=response.response_id,
                    tool_call_count=0,
                )
                await self._emit(
                    "step.completed",
                    turn_id,
                    {"step": step, "tool_call_count": 0},
                )
                # 防"把过程叙述当结论"：有些模型先说"我来检查配置文件"，
                # 下一步才给真正结论。这种阶段说明不该当最终答案。
                if response.commentary_only:  # 过程性说明不是最终答复，继续向模型要结果。
                    continue
                # 防"话说了一半"：必须用 is False，不能写 not response.end_turn。
                # 因为 Chat Completions 正常结束返回的是 None，而 not None 是 True，
                # 写成 not 会让每个正常结束的响应都 continue 到 max_steps 用尽。
                if response.end_turn is False:  # 模型明确声明尚未结束时继续下一步。
                    continue
                # 用户插话还没处理完，不能结束（只看不取，取走交给下一轮开头）。
                if self._has_pending_steering():  # 插话尚未写入历史时禁止提前结束。
                    continue
                # 三个条件都不满足 → 本回合真的结束了。
                # 注意这里用 final_text（本步文本），不是 last_text（可能回退过）。
                self.session.finish_turn(  # 先持久化终态，再向调用方发布完成通知。
                    turn_id,
                    TurnStatus.COMPLETED.value,
                    output=final_text,
                    usage=asdict(usage),
                )
                await self._emit(
                    "turn.completed",
                    turn_id,
                    {"output_text": final_text, "usage": asdict(usage)},
                )
                return TurnResult(turn_id, TurnStatus.COMPLETED, final_text, usage=usage)
            # —— ⑨ 步数耗尽：不是失败，只是这一回合的"时间片"用完了 ——
            # 区分"没做完"和"出错了"，调用方才能决定继续还是放弃。
            # 这里用 last_text：既然没给出最终答复，就把最后一次非空文本当作进展。
            reason = f"达到最大模型步数：{self.session.config.max_steps}"
            self.session.finish_turn(
                turn_id,
                TurnStatus.INCOMPLETE.value,
                output=last_text,
                error=reason,
                usage=asdict(usage),
            )
            await self._emit(
                "turn.incomplete",
                turn_id,
                {"reason": reason, "output_text": last_text, "usage": asdict(usage)},
            )
            return TurnResult(
                turn_id,
                TurnStatus.INCOMPLETE,
                last_text,
                reason,
                usage,
            )
        except asyncio.CancelledError:
            # —— ⑩ 被取消（Ctrl-C 或审批选 abort）——
            # 选择"捕获它、写终态、正常返回"而不是继续向上抛，好处是调用方能
            # 拿到一个完整的结果对象。代价是**取消了就不再传播**：上层若有
            # gather 在等这个任务，不会因为子任务被取消而连锁取消。
            self.session.finish_turn(
                turn_id,
                TurnStatus.INTERRUPTED.value,
                output=last_text,
                error="已中断",
                usage=asdict(usage),
            )
            await self._emit("turn.interrupted", turn_id, {})
            return TurnResult(turn_id, TurnStatus.INTERRUPTED, last_text, "已中断", usage)
        except Exception as exc:
            # —— ⑪ 异常 ——
            # 错误信息带类型名，因为 str(exc) 往往只是一句人话、丢了错误类别。
            error = f"{type(exc).__name__}: {exc}"
            self.session.finish_turn(
                turn_id,
                TurnStatus.FAILED.value,
                output=last_text,
                error=error,
                usage=asdict(usage),
            )
            await self._emit("turn.failed", turn_id, {"error": error})
            return TurnResult(turn_id, TurnStatus.FAILED, last_text, error, usage)

    async def _execute_tool_calls(
        self,
        calls: list[ToolCall],
        context: ToolContext,
        *,
        allowed_tools: frozenset[str] | None = None,
    ) -> list[ToolResult]:
        """有界启动全部调用，由 Registry 读写锁决定重叠或独占。

        **"并发执行、串行提交"的最简实现：** ``asyncio.gather`` 的关键语义是
        "并发执行，但返回列表的顺序 = 传入顺序"。所以即使工具 B 比 A 先完成，
        ``results[0]`` 仍然是 A 的结果，``zip(calls, results)`` 永远正确——不需要
        自己维护索引映射。

        信号量只限制"同时持有"的调用数；Registry 内部还有读写锁，两者叠加的
        效果是"最多 N 个在跑，其中非只读的还要排队"。
        """
        semaphore = asyncio.Semaphore(
            max(self.session.config.max_parallel_tool_calls, 1)
        )

        async def run_one(call: ToolCall) -> ToolResult:
            """在全局并发上限和工具视图约束下执行调用。"""
            async with semaphore:
                return await self.tools.execute(
                    call,
                    context,
                    allowed_tools=allowed_tools,
                )

        tasks = [asyncio.create_task(run_one(call)) for call in calls]  # 先全部启动以获得并发。
        try:
            # gather 保证结果顺序与模型调用顺序一致。
            return list(await asyncio.gather(*tasks))  # gather 按输入次序返回，不按完成次序。
        except BaseException:
            # 必须用 BaseException 而不是 Exception：asyncio.CancelledError 在
            # Python 3.8+ 继承自 BaseException，写 except Exception 会让取消信号
            # 漏过去，任务得不到清理。
            for task in tasks:
                if not task.done():
                    task.cancel()
            # return_exceptions=True 是为了**回收**这些任务的异常。不回收的话
            # Python 会打印 "Task exception was never retrieved"，异常对象也会
            # 一直挂着。
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    def _update_repeat_streaks(
        self,
        calls: list[ToolCall],
        previous: dict[str, int],
    ) -> tuple[dict[str, int], set[str]]:
        """更新连续重复调用计数并返回需要提醒的工具名。"""
        current: dict[str, int] = {}
        names: dict[str, str] = {}
        for call in calls:
            signature = json.dumps(
                {"name": call.name, "arguments": call.arguments},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            current[signature] = previous.get(signature, 0) + 1
            names[signature] = call.name
        limit = max(self.session.config.repeat_tool_call_limit, 2)
        repeated = {
            names[signature]
            for signature, streak in current.items()
            if streak >= limit
        }
        return current, repeated

    async def _sample_with_retry(self, request: ModelRequest, turn_id: str):
        """通过 ``tenacity`` 使用指数退避执行一次模型采样。"""
        attempts = self.session.config.model_retries + 1

        async def before_sleep(state: RetryCallState) -> None:
            """在实际重试前保留原有的可观察事件语义。"""
            outcome = state.outcome
            error = outcome.exception() if outcome is not None else None
            await self._emit(
                "model.retrying",
                turn_id,
                {
                    "attempt": state.attempt_number,
                    "error": (
                        f"{type(error).__name__}: {error}"
                        if error is not None
                        else "未知模型错误"
                    ),
                },
            )

        retrying = AsyncRetrying(
            stop=stop_after_attempt(attempts),
            wait=wait_exponential(multiplier=0.25, max=2.0),
            retry=retry_if_exception(
                lambda error: isinstance(error, Exception)
                and self._is_retryable_model_error(error)
            ),
            before_sleep=before_sleep,
            # reraise=True 很关键：默认 tenacity 会包一层 RetryError，那个包装
            # 异常没有 status_code，会污染上层基于状态码的错误处理。
            reraise=True,
        )
        async for attempt in retrying:
            with attempt:
                return await collect_response(
                    self.model_client,
                    request,
                    lambda event: self._forward_model_event(turn_id, event),
                )
        raise AssertionError("不可到达")

    async def _sample_with_overflow_recovery(
        self,
        request: ModelRequest,
        turn_id: str,
    ):
        """在 provider 明确报告上下文溢出时压缩并重试一次。

        这是三级压缩的第三级：前两级（无损剪枝、模型摘要）是预防，这一级是
        "已经撞墙了"的兜底。它包在 ``_sample_with_retry`` 外面，因此顺序是
        "先退避重试 → 仍失败且判定为溢出 → 才压缩"。

        ⚠️ 与网络抖动不同，**"内容太大"重试两次不会变小**，所以这里只重试一次，
        没有 while 循环。而 :meth:`_is_retryable_model_error` 的第一件事就是把
        溢出排除在普通重试之外——否则溢出会先被退避重试 3 次（每次都是同样的
        失败），白白烧掉 3 次完整请求。
        """
        try:
            return await self._sample_with_retry(request, turn_id)  # 非溢出错误在内层按策略重试。
        except Exception as exc:
            if not self._is_context_overflow(exc):
                raise
            self.session.append_event(
                "step.retrying",
                {
                    "reason": "context_overflow",
                    "error": f"{type(exc).__name__}: {exc}",
                },
                turn_id=turn_id,
            )
            await self._emit(
                "model.context_overflow",
                turn_id,
                {"error": f"{type(exc).__name__}: {exc}"},
            )
            compacted = await self.compact()  # 仅确认服务端报上下文溢出后才做补救压缩。
            # 这道校验是"重试之前先确认输入确实变了"：压缩有可能无效（摘要比
            # 原文还长、或内容太少剪不动）。拿同样大的上下文再打一次请求，只会
            # 再撞一次同样的错误——纯浪费一次完整调用。
            if compacted["tokens_after"] >= compacted["tokens_before"]:
                raise RuntimeError("上下文溢出，但模型表层没有实际缩小") from exc
            # 用 model_input() 重建请求而不是改原 request：它会跑
            # normalize_history，而压缩刚改过历史、配对关系可能有变。
            # runtime_context 也重新拼，不从旧请求抄。
            recovered = ModelRequest(
                model=request.model,
                instructions=request.instructions,
                history=self._model_history(),
                tools=request.tools,
                parallel_tool_calls=request.parallel_tool_calls,
            )
            return await self._sample_with_retry(recovered, turn_id)

    async def _sample_with_vision_fallback(
        self,
        request: ModelRequest,
        turn_id: str,
    ):
        """模型拒绝图片时，移除图片字节并让同一回合得到明确答复。"""
        try:
            return await self._sample_with_overflow_recovery(request, turn_id)
        except VisionUnsupportedError as exc:
            await self._emit(
                "model.vision_unsupported",
                turn_id,
                {"model": exc.model},
            )
            notice = (
                f"<agent_guard>当前模型 {exc.model} 暂不支持视觉理解。"
                "本次图片没有发送成功；请直接向用户说明这一限制，"
                "不要猜测图片内容。</agent_guard>"
            )
            self.session.append_history(
                {"role": "user", "content": notice},
                event_type="guard.message",
                turn_id=turn_id,
                source="vision_guard",
            )
            fallback = ModelRequest(
                model=request.model,
                instructions=request.instructions,
                history=self._model_history(force_text_only=True),
                tools=request.tools,
                parallel_tool_calls=request.parallel_tool_calls,
            )
            return await self._sample_with_overflow_recovery(fallback, turn_id)

    def _model_history(self, *, force_text_only: bool = False) -> list[dict[str, Any]]:
        """组装模型历史，并仅在临时请求中把本地图片编码为 Base64。"""
        raw = [
            *self.session.request_header.get("runtime_context", []),
            *self.session.context.model_input(),
        ]
        return materialize_local_images(
            raw,
            self.session.workspace,
            vision_supported=(False if force_text_only else self._vision_support()),
            model=self.session.config.model,
        )

    def _vision_support(self) -> bool | None:
        """读取客户端能力目录；通用测试客户端没有目录时保持未知。"""
        resolver = getattr(self.model_client, "supports_vision", None)
        if not callable(resolver):
            return False if self.session.config.vision_mode == "off" else None
        return resolver(
            self.session.config.model,
            self.session.config.vision_mode,
        )

    async def _sample_compaction(self, request: ModelRequest, item_id: str):
        """执行不可见于普通助手文本流的压缩采样。"""
        return await collect_response(
            self.model_client,
            request,
            lambda event: self._emit(
                "context.compaction.model",
                self.session.active_turn_id,
                {"item_id": item_id, "event": event},
            ),
        )

    def _effective_instructions(self) -> str:
        """通过带所有权的稳定段注册表组装系统提示词。

        结果按影响其内容的配置取值缓存：同一回合内的多个 step 复用同一份
        组装结果，避免每一步都重新解析提示词 TOML 并重读提示词文件。
        配置未变时返回值与逐次重新组装完全一致。

        Returns:
            可直接作为 ``instructions`` 发送的完整系统提示词。
        """
        cache_key = self._instructions_cache_key_value()
        if self._instructions_cache_key == cache_key:
            return self._instructions_cache
        policy = self.session.config.approval_policy.value
        reviewer = self.session.config.approvals_reviewer.value
        full_access = str(self.session.config.danger_full_access).lower()
        executor = type(self.executor).__name__
        runtime = (
            f"{load_permissions_instructions(self.prompt_config).strip()}\n"
            f"<runtime_permissions approval_policy=\"{policy}\" "
            f"approvals_reviewer=\"{reviewer}\" "
            f"danger_full_access=\"{full_access}\" "
            f"executor=\"{executor}\" />"
        )
        assembler = PromptAssembler()
        assembler.register(PromptSection(
            name="agent.identity",
            order=-1000,
            owner="session",
            text=self.session.config.instructions,
        ))
        assembler.register(PromptSection(
            name="tools.permissions",
            order=1000,
            owner="sandbox",
            text=runtime,
        ))
        assembler.register(PromptSection(
            name="runtime.response_style",
            order=1100,
            owner="interface",
            text=self._response_instructions,
        ))
        rendered = assembler.render()
        self._instructions_cache_key = cache_key
        self._instructions_cache = rendered
        return rendered

    def _instructions_cache_key_value(self) -> tuple[Any, ...]:
        """返回决定系统提示词内容的稳定配置取值。

        Returns:
            包含模型、权限三元组、执行器、基础指令与提示词配置路径的元组。
        """
        config = self.session.config
        return (
            config.model,
            config.instructions,
            config.approval_policy.value,
            config.approvals_reviewer.value,
            config.danger_full_access,
            type(self.executor).__name__,
            str(self.prompt_config) if self.prompt_config is not None else None,
        )

    @staticmethod
    def _is_retryable_model_error(error: Exception) -> bool:
        """判断模型错误是否可能通过重试恢复。

        判定顺序就是代码顺序，读法如下：

        1. **像"上下文溢出"就返回 False** —— 交给溢出恢复处理。这个顺序很重要，
           否则溢出会先被退避重试 3 次（同样的失败）。
        2. **没有 status_code（或不是 int）一律可重试** —— 这是一次鸭子类型判定：
           不问"你是什么异常类"，只问"你有没有 status_code"。于是网络层异常没有
           该属性 → 重试；SDK 的 API 错误有该属性 → 按状态码分流。
        3. 408/409/429 → 可重试；>=500 → 可重试；其余整数状态码（400/401/403）
           **不可重试**，因为请求本身有问题。
        4. **重试在 loop 层而不是 client 层**：client 只该负责"发一次请求、把事件
           流出来"，而重试需要三样 client 拿不到的东西——事件总线（发 model.retrying）、
           压缩能力（溢出恢复要调 compact）、以及 turn_id（属于会话状态）。

        ⚠️ 代价：第 2 条是"保守地偏向重试"，所以**你自己的编程错误也会被当成临时
        故障重试 3 次**，报错因此延后 2 秒以上才出现。

        Args:
            error: 模型客户端抛出的异常。

        Returns:
            网络故障、限流和服务端错误返回 ``True``；普通 4xx 返回 ``False``。
        """
        if isinstance(error, VisionUnsupportedError):
            return False
        if AgentLoop._is_context_overflow(error):
            return False
        status_code = getattr(error, "status_code", None)
        if not isinstance(status_code, int):
            return True
        if status_code in {408, 409, 429}:
            return True
        return status_code >= 500

    @staticmethod
    def _is_context_overflow(error: Exception) -> bool:
        """保守识别模型提供方报告的上下文窗口溢出。"""
        message = str(error).lower()
        markers = (
            "context_length_exceeded",
            "context window",
            "maximum context length",
            "too many tokens",
            "上下文长度",
            "上下文窗口",
        )
        return any(marker in message for marker in markers)

    @staticmethod
    def _estimate_history_tokens(items: list[dict[str, Any]]) -> int:
        """使用与 ContextWindow 相同的启发式估算候选历史。"""
        from src.context.history import History

        return History(items).estimated_tokens

    async def _drain_steering(self, turn_id: str) -> None:
        """在两次模型采样之间合并 steering 输入。

        "取走"动作只在这里发生，而且只在闸门打开时被调用（循环开头）。每条插话
        都会作为 ``steering.message`` 事件落盘，所以"用户插了什么"是可审计的。
        """
        while not self.session.steering.empty():  # 一次性合并当前步骤边界前到达的所有插话。
            user_input = self.session.steering.get_nowait()  # 只有本函数会消费 steering 队列。
            self.session.append_history(
                {"role": "user", "content": user_input},
                event_type="steering.message",
                turn_id=turn_id,
                source="steering",
            )
            await self._emit("turn.steering_applied", turn_id, {"input": user_input})

    def _has_pending_steering(self) -> bool:
        """只检查是否有待处理输入，不改变队列顺序。

        ⚠️ **只看不取**是刻意的：这里是结束判定，取走是破坏性操作。若在这里
        消费掉消息，而它又没被真的写进历史，消息就**丢了**。判断函数不该有
        副作用——取走交给下一轮循环开头的 _drain_steering。
        """
        return not self.session.steering.empty()

    async def _record_token_budget_reminder(
        self,
        turn_id: str,
        usage: TokenUsage,
    ) -> bool:
        """仅在跨越 25%、50%、75% 上下文里程碑时注入提醒。"""
        limit = max(self.session.config.context_window_tokens, 1)
        used = usage.input_tokens or self.session.context.history.estimated_tokens
        used_percent = min(max(int(used * 100 / limit), 0), 100)
        crossed = [
            milestone
            for milestone in (25, 50, 75)
            if used_percent >= milestone
            and milestone not in self._token_budget_milestones
        ]
        if not crossed:
            return False
        self._token_budget_milestones.update(crossed)
        milestone = max(crossed)
        remaining = max(limit - used, 0)
        message = (
            "<token_budget>\n"
            f"当前上下文已跨越 {milestone}% 里程碑，估算还剩 {remaining} tokens。"
            "请优先完成核心目标，避免重复读取和无效工具调用。\n"
            "</token_budget>"
        )
        self.session.append_history(
            {"role": "user", "content": message},
            event_type="guard.message",
            turn_id=turn_id,
            source="token_budget",
        )
        await self._emit(
            "guard.token_budget",
            turn_id,
            {
                "milestone": milestone,
                "used_tokens": used,
                "remaining_tokens": remaining,
            },
        )
        return True

    def _tool_context(self, turn_id: str) -> ToolContext:
        """构造当前回合共用的工具上下文。

        **这是依赖倒置的实操形式**：工具层完全不知道 AgentLoop 的存在，上层把
        "你需要的能力"作为参数传下去。注意 ``emit`` 传的是**函数**而不是上层对象：

        .. code-block:: python

            emit=lambda event_type, data: self._emit(event_type, turn_id, data)

        因此 ``tools/`` 永远不需要 ``import src.agent``，测试时给它一个
        ``lambda`` 就行。

        每次构造新上下文，但 ``file_observations`` 是**跨回合复用**的
        （见 __init__ 里的 ``self._file_observations``）——这正是
        "必须先 read_file 才能 apply_patch"这条 guard 能跨 step 生效的原因。
        """
        return ToolContext(
            session_id=self.session.id,
            turn_id=turn_id,
            workspace=self.session.workspace,
            cancel_event=self.session.cancel_event,
            approvals=self.approvals,
            command_policy=self.command_policy,
            executor=self.executor,
            emit=lambda event_type, data: self._emit(event_type, turn_id, data),
            max_output_chars=self.session.config.max_tool_output_chars,
            tool_timeout_seconds=self.session.config.tool_timeout_seconds,
            session=self.session,
            agent_manager=self.agent_manager,
            skills=self.skills,
            file_observations=self._file_observations,
            question_handler=self.question_handler,
            danger_full_access=self.session.config.danger_full_access,
            model=self.session.config.model,
            vision_supported=self._vision_support(),
        )

    async def _emit(self, event_type: str, turn_id: str | None, data: dict[str, Any]) -> None:
        """发布带会话标识的结构化事件。"""
        await self.events.publish(AgentEvent(event_type, self.session.id, turn_id, data))  # 发 UI 事件而非 Session 事实事件。

    async def _forward_model_event(self, turn_id: str, event: dict[str, Any]) -> None:
        """把模型协议事件映射到稳定的 Agent 事件名称。"""
        event_type = event.get("type")
        if event_type == "tool_call.started":
            await self._emit("model.tool_call.started", turn_id, {"name": event.get("name")})
            return
        if event_type in {"item.started", "item.completed"}:
            await self._emit(str(event_type), turn_id, {"item": event.get("item", {})})
            return
        if event_type == "delta":
            kind = event.get("kind")
            mapped = (
                "item.agent_message.delta"
                if kind == "response.output_text.delta"
                else "item.reasoning.delta"
            )
            await self._emit(mapped, turn_id, {"delta": event.get("delta", "")})
            return
        await self._emit("model.stream", turn_id, event)

    async def _emit_approval_event(self, event_type: str, data: dict[str, Any]) -> None:
        """把审批中心事件桥接到 Agent 事件总线。"""
        await self._emit(event_type, data.get("turn_id"), data)
