"""交互式命令行界面。"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
import json
import os
import sys
from pathlib import Path
from time import perf_counter

from src.agent.context import DEFAULT_CONTEXT_WINDOW_TOKENS
from src.agent.events import EventBus, EventLog, combine_sinks
from src.agent.loop import AgentLoop, TurnStatus
from src.agent.multi_agent import AgentManager
from src.agent.session import Session, SessionConfig
from src.agent.session_events import SessionAlreadyOwnedError
from src.cli.progress import ConsoleProgress
from src.configuration import PROJECT_ROOT, default_project_config_path, find_config_file
from src.mcp import McpConfig, McpRuntime
from src.memory.config import MemoryConfig
from src.memory.manager import MemoryManager
from src.model.client import ModelSettings, OpenAIModelClient, find_env_file
from src.prompts import load_model_instructions, resolve_prompt_config_path
from src.sandbox.approvals import (
    ApprovalDecision,
    ApprovalRequest,
    PermissionMode,
)
from src.sandbox.docker import DockerExecutor, LocalExecutor
from src.sandbox.reviewer import ModelApprovalReviewer
from src.skills import SkillCatalog, builtin_skills_root
from src.tools.registry import AsyncReadWriteLock, build_default_registry


DEFAULT_WORKSPACE = (PROJECT_ROOT / ".workspace").resolve()
"""未显式指定 ``--workspace`` 时使用的项目级工作目录。"""

CONSOLE_RESPONSE_INSTRUCTIONS = (
    "工具执行期间由界面显示操作和耗时。简单问答直接给最终回复。\n\n"
    "面向终端给出简明的最终答复。完成代码编写或修改后，重点说明改动结果、"
    "涉及的文件、验证情况和仍需用户处理的事项。用户要求把代码交付在对话中，"
    "或代码片段对理解答复必不可少时，再展示相应代码；已写入文件的完整实现"
    "和补丁通常只需给出文件路径。解释和问答按用户所需的详细程度作答。"
)


def positive_int(value: str) -> int:
    """把命令行参数校验为大于零的整数。"""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须是整数") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("必须大于 0")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。

    Returns:
        配置完成的解析器。
    """
    parser = argparse.ArgumentParser(description="运行源码导向的 Python Agent Harness")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=DEFAULT_WORKSPACE,
        help="Agent Harness 的工作目录；默认使用项目根目录下的 .workspace",
    )
    parser.add_argument("--env-file", type=Path, help="dotenv 文件；默认自动查找")
    parser.add_argument(
        "--prompt-config",
        type=Path,
        help="提示词 TOML 配置；默认读取 config/prompts.toml",
    )
    parser.add_argument(
        "--mcp-config",
        type=Path,
        help="MCP JSON 配置；默认读取 config/mcp.json",
    )
    parser.add_argument(
        "--memory-config",
        type=Path,
        help="长期记忆 TOML 配置；默认读取 config/memory.toml",
    )
    parser.add_argument(
        "--mcp-approval",
        choices=["on", "off"],
        default="off",
        help=(
            "是否让全部 MCP 工具进入统一审批管线：on=全部需要审批（默认），"
            "off=全部跳过 MCP 审批；审批者仍由 --permissions 决定"
        ),
    )
    parser.add_argument(
        "--mcp-retry-limit",
        type=positive_int,
        default=3,
        help="MCP 服务器连续连接或协议失败多少次后熔断；默认 3",
    )
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--max-agents", type=int, default=10)
    parser.add_argument(
        "--context-window",
        type=int,
        default=DEFAULT_CONTEXT_WINDOW_TOKENS,
        help=(
            "模型上下文窗口 token 数；压缩阈值为该值与比例、压力余量"
            "取较小者"
        ),
    )
    parser.add_argument(
        "--max-parallel-tools",
        type=int,
        default=8,
        help="单个工具组允许的最大并发数",
    )
    parser.add_argument(
        "--tool-timeout-seconds",
        type=float,
        default=120.0,
        help="未单独声明超时的工具默认秒数",
    )
    parser.add_argument(
        "--repeat-tool-call-limit",
        type=int,
        default=3,
        help="连续多少轮完全相同调用后提醒模型改变策略",
    )
    parser.add_argument("--sandbox", choices=["docker", "local"], default="local")
    parser.add_argument("--docker-image", default="python:3.12-slim")
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument(
        "--permissions",
        choices=[mode.value for mode in PermissionMode],
        default="full",
        help=(
            "权限模式：ask=用户审批，auto=模型自动审查，"
            "full=关闭审批与工作区边界（极其危险）"
        ),
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="恢复指定的会话事件 JSONL 或旧版 JSON 快照",
    )
    parser.add_argument(
        "--memories",
        choices=["on", "off"],
        default="off",
        help="长期记忆总开关：on=开启，off=关闭（默认）",
    )
    return parser


async def console_approval(request: ApprovalRequest) -> ApprovalDecision:
    """通过终端读取一次人工审批决定。

    Args:
        request: 待审批操作。

    Returns:
        用户选择的审批结果。
    """
    print(f"\n[需要审批] {request.action}: {request.reason}")
    print(request.details)
    answer = (
        await asyncio.to_thread(input, "允许？[y]一次 / [a]本会话 / [n]拒绝 / [q]中断：")
    ).strip().lower()
    return {
        "y": ApprovalDecision.ACCEPT,
        "yes": ApprovalDecision.ACCEPT,
        "a": ApprovalDecision.ACCEPT_FOR_SESSION,
        "q": ApprovalDecision.ABORT,
    }.get(answer, ApprovalDecision.DECLINE)


async def console_question(question: str, options: list[str]) -> str:
    """在根 Agent 回合中读取一个必要的用户答案。

    Args:
        question: 模型提出的问题。
        options: 可选的简短候选答案。

    Returns:
        用户输入的原始答案。
    """
    if not sys.stdin.isatty():
        raise RuntimeError("当前输入不是交互式终端，无法向用户提问")
    print(f"\n[需要用户回答] {question}")
    if options:
        print("可选：" + " / ".join(options))
    return (await asyncio.to_thread(input, "回答：")).strip()


async def select_model(
    models: list[str],
    current: str = "",
    *,
    allow_cancel: bool,
) -> str | None:
    """显示服务端模型列表并读取一次有效选择。

    Args:
        models: 从 OpenAI 兼容接口加载的模型标识。
        current: 当前或推荐使用的模型标识。
        allow_cancel: 是否允许通过空输入取消选择。

    Returns:
        选中的模型标识；允许取消时可能返回 ``None``。

    Raises:
        RuntimeError: 当前终端不可交互或模型列表为空时抛出。
    """
    if not models:
        raise RuntimeError("服务端没有返回可选择的模型")
    if not sys.stdin.isatty():
        raise RuntimeError("当前输入不是交互式终端，无法选择模型")
    print("\n可用模型：")
    for index, model in enumerate(models, 1):
        marker = "  ← 当前模型" if model == current else ""
        print(f"  {index:>3}. {model}{marker}")
    while True:
        if allow_cancel:
            prompt = "请选择模型编号或完整名称（直接回车取消）："
        elif current in models:
            prompt = f"请选择模型编号或完整名称（直接回车使用 {current}）："
        else:
            prompt = "请选择模型编号或完整名称："
        answer = (await asyncio.to_thread(input, prompt)).strip()
        if not answer:
            if allow_cancel:
                return None
            if current in models:
                return current
            print("必须从列表中选择一个模型。")
            continue
        if answer.isdecimal():
            index = int(answer)
            if 1 <= index <= len(models):
                return models[index - 1]
        if answer in models:
            return answer
        print("无效选择，请输入列表中的编号或完整模型名称。")


def require_available_model(model: str, models: list[str]) -> str:
    """验证自动化启动指定的模型确实由当前接口提供。"""
    selected = model.strip()
    if selected not in models:
        raise ValueError(f"当前接口的模型列表中不存在：{selected or '<空>'}")
    return selected


def _history_item_text(item: dict[str, object]) -> str:
    """提取一条 Responses 历史项中适合终端展示的文本。"""
    content = item.get("content", "")
    if isinstance(content, list):
        return "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict)
        ).strip()
    return str(content).strip()


def display_readonly_session(snapshot: dict[str, object]) -> None:
    """展示被其他写者占用的会话信息与既有对话，然后退出。"""
    config = snapshot.get("config", {})
    model = config.get("model", "") if isinstance(config, dict) else ""
    turns = snapshot.get("turns", [])
    history = snapshot.get("history", [])
    print("\n[会话只读模式]")
    print(f"session={snapshot.get('id', '')}")
    print(f"workspace={snapshot.get('workspace', '')}")
    print(f"model={model}")
    print(f"status={snapshot.get('status', '')}")
    print(
        f"events={snapshot.get('projection_sequence', 0)} | "
        f"turns={len(turns) if isinstance(turns, list) else 0}"
    )
    print("\n过往对话：")
    rendered = False
    if isinstance(turns, list):
        for index, turn in enumerate(turns, 1):
            if not isinstance(turn, dict):
                continue
            rendered = True
            print(f"\n--- 回合 {index} [{turn.get('status', 'unknown')}] ---")
            print(f"you> {turn.get('input', '')}")
            output = str(turn.get("output", "")).strip()
            if output:
                print(f"ai> {output}")
            error = str(turn.get("error") or "").strip()
            if error:
                print(f"[错误] {error}")
    if not rendered and isinstance(history, list):
        for item in history:
            if not isinstance(item, dict) or item.get("type", "message") != "message":
                continue
            role = str(item.get("role", "unknown"))
            text = _history_item_text(item)
            if text:
                rendered = True
                print(f"{role}> {text}")
    if not rendered:
        print("（没有可展示的对话消息）")
    print(
        "\n该 Session 当前由另一个进程持有写锁；本次仅完成读取展示，"
        "不会进入对话，也不会写入任何事件。"
    )


async def run_console_turn(
    loop: AgentLoop, user_input: str, progress: ConsoleProgress
) -> None:
    """执行一个交互回合，展示最终答复或终态提示，并报告实际耗时。"""
    started = perf_counter()
    with progress.track(loop.session.id, started):
        result = await loop.run(user_input)
        elapsed = perf_counter() - started
    if result.status is TurnStatus.COMPLETED:
        output = result.output_text.strip() or "本轮没有文本回复。"
        print(f"\n[回答]\n{output}")
    elif result.status is TurnStatus.FAILED:
        print(f"\n[失败] {result.error}", file=sys.stderr)
    elif result.status is TurnStatus.INCOMPLETE:
        print(f"\n[未完成] {result.error}。可输入“继续”开始下一回合。")
    elif result.status is TurnStatus.INTERRUPTED:
        print("\n[已中断]")
    print(f"[Work] 总耗时 {elapsed:.1f}s", flush=True)


def handle_memories_command(
    command: str,
    session: Session,
    loop: AgentLoop,
    config: MemoryConfig,
) -> None:
    """处理当前聊天的 ``/memories`` 控制命令。

    Args:
        command: 用户输入的完整命令。
        session: 当前会话。
        loop: 当前 Agent 循环。
        config: 全局记忆配置。
    """
    parts = command.split()
    if len(parts) == 1 or parts[1] == "status":
        control = session.memory_control
        print(
            "记忆状态："
            f"global={'on' if config.enabled else 'off'}, "
            f"use={'on' if control.use_memories else 'off'}, "
            f"generate={'on' if control.generate_memories else 'off'}, "
            f"store={config.memory_dir}"
        )
        print("用法：/memories use on|off；/memories generate on|off")
        return
    if len(parts) != 3 or parts[1] not in {"use", "generate"} or parts[2] not in {"on", "off"}:
        print("用法：/memories use on|off；/memories generate on|off")
        return
    enabled = parts[2] == "on"
    if parts[1] == "use":
        session.set_memory_control(use_memories=enabled)
        loaded = loop.refresh_memory_context()
        print(f"当前聊天读取记忆：{parts[2]}（已加载 {loaded} 个上下文块）")
    else:
        session.set_memory_control(generate_memories=enabled)
        print(f"当前聊天贡献后续记忆：{parts[2]}")
    if not config.enabled:
        print("提示：启动参数 --memories 当前为 off，聊天级开关不会越过总开关。")


async def process_memories_in_background(
    manager: MemoryManager,
    session_dir: Path,
    progress: ConsoleProgress,
) -> None:
    """在不阻塞 CLI 启动的任务中处理旧会话记忆。

    Args:
        manager: 记忆生命周期协调器。
        session_dir: 待扫描的会话目录。
        progress: 用于在输出诊断时清除进度行。
    """
    try:
        report = await manager.process_pending(session_dir)
        if report.failed:
            with progress.suspend():
                print(f"\n[记忆后台处理] {report.failed} 个会话处理失败。", file=sys.stderr)
    except Exception as exc:
        with progress.suspend():
            print(f"\n[记忆后台处理失败] {type(exc).__name__}: {exc}", file=sys.stderr)


def _load_mcp_config(args: argparse.Namespace, workspace: Path) -> McpConfig:
    """从统一配置目录中查找并加载 MCP 配置。

    Args:
        args: 已解析命令行参数。
        workspace: 当前工作区。

    Returns:
        已校验的 MCP 配置；所有候选都不存在时返回项目配置目录下的空配置。
    """
    path = find_config_file(
        "mcp.json",
        workspace=workspace,
        explicit=args.mcp_config,
    )
    return McpConfig.load(path or default_project_config_path("mcp.json"))


async def _run_connected_cli(
    args: argparse.Namespace,
    workspace: Path,
    settings: ModelSettings,
    model_client: OpenAIModelClient,
    mcp_runtime: McpRuntime,
) -> int:
    """在 MCP 生命周期内运行 Agent CLI 主体。

    本函数就是整个项目的**装配图**，按顺序做这些事（后面每章的主角都能在这里
    找到它是"什么时候被造出来的"）：

    1. 解析 ``--permissions``，映射到底层 policy / reviewer / full-access 三元组；
    2. 加载记忆配置（可能是恢复模式）；
    3. 拉服务端模型列表，交互决定本次用哪个模型；
    4. 解析提示词配置，构造自动审批审查者（仅 auto 模式）；
    5. 创建记忆管理器，并把"处理旧会话"挂成**后台任务**（不阻塞启动）；
    6. 恢复会话（如有）或新建 Session；
    7. 选择执行器（full 强制本地；否则由 --sandbox 决定）；
    8. 打开事件日志，供根 Agent 和子 Agent 共用事件总线；
    9. 发现技能；
    10. 定义 make_loop 工厂，再造 AgentManager 与根 AgentLoop；
    11. 进入交互模式。
    """
    permission_mode = PermissionMode(args.permissions)  # 把 CLI 字符串转换为统一权限策略对象。
    vision_mode = "auto"  # CLI 不暴露视觉开关，始终自动探测模型能力。
    memory_config_path = find_config_file(
        "memory.toml",
        workspace=workspace,
        explicit=args.memory_config,
    )
    memory_config = MemoryConfig.load(memory_config_path)
    memory_config = memory_config.with_enabled(
        args.memories == "on"
    )  # 长期记忆总开关只由启动参数决定，不从 TOML 读取。
    try:
        session = (
            Session.load(args.resume.resolve()) if args.resume else None
        )  # 恢复时先尝试取得写租约，成功后才允许继续对话。
    except SessionAlreadyOwnedError:
        snapshot = Session.inspect(args.resume.resolve())
        display_readonly_session(snapshot)
        return 0
    available_models = await model_client.list_models()  # 先以服务端实际列表校验模型选择。
    if session is None:
        if sys.stdin.isatty():
            selected_model = await select_model(
                available_models,
                settings.model,
                allow_cancel=False,
            )
            if selected_model is None:
                raise RuntimeError("首次启动必须选择模型")
        elif settings.model:
            selected_model = require_available_model(
                settings.model,
                available_models,
            )
        else:
            raise RuntimeError(
                "非交互启动无法选择模型，请设置 OPENAI_MODEL"
            )
    else:
        selected_model = session.config.model  # 恢复不能静默更换模型，保证上下文连续性。
        if selected_model not in available_models:
            print(
                f"警告：恢复会话使用的模型 {selected_model!r} 不在当前接口列表中；"
                "请输入 /model 手动切换。",
                file=sys.stderr,
            )
    prompt_config_hint = args.prompt_config
    if (
        prompt_config_hint is None
        and not os.getenv("PYHARNESS_PROMPT_CONFIG", "").strip()
        and session is not None
        and session.config.prompt_config
    ):
        prompt_config_hint = Path(session.config.prompt_config)
    prompt_config = resolve_prompt_config_path(
        prompt_config_hint,
        workspace=workspace,
    )
    automatic_reviewer = (  # 只有 auto 模式才额外调用模型评估危险操作。
        ModelApprovalReviewer(
            model_client,
            selected_model,
            prompt_config=prompt_config,
        )
        if permission_mode is PermissionMode.AUTO
        else None
    )
    progress = ConsoleProgress()

    async def approval_handler(request: ApprovalRequest) -> ApprovalDecision:
        """人工审批期间停刷状态行，自动审批继续计时。"""
        if automatic_reviewer is not None:
            return await automatic_reviewer.review(request)
        with progress.suspend():
            return await console_approval(request)

    async def question_handler(question: str, options: list[str]) -> str:
        """为用户输入留出完整的终端行。"""
        with progress.suspend():
            return await console_question(question, options)

    memory_manager = MemoryManager(
        memory_config,
        model_client,
        selected_model,
        prompt_config=prompt_config,
    )
    session_dir = (
        args.resume.resolve().parent
        if args.resume
        else workspace / ".pyharness" / "sessions"
    )
    memory_task = asyncio.create_task(  # 旧会话记忆整理与当前 CLI 启动并行进行。
        process_memories_in_background(memory_manager, session_dir, progress)
    )

    async def finish(exit_code: int) -> int:
        """等待后台记忆任务收尾并返回退出码。"""
        await memory_task
        return exit_code

    try:
        if session is None:
            session = Session.create(  # 新会话把本次所有关键运行参数固化进首事件。
                workspace,
                SessionConfig(
                    model=selected_model,
                    instructions=load_model_instructions(
                        selected_model,
                        prompt_config,
                    ),
                    prompt_config=str(prompt_config),
                    vision_mode="auto",
                    max_steps=args.max_steps,
                    context_window_tokens=max(args.context_window, 1),
                    approval_policy=permission_mode.approval_policy,
                    approvals_reviewer=permission_mode.approvals_reviewer,
                    danger_full_access=permission_mode.danger_full_access,
                    approve_writes=False,
                    max_parallel_tool_calls=max(args.max_parallel_tools, 1),
                    tool_timeout_seconds=max(args.tool_timeout_seconds, 1.0),
                    repeat_tool_call_limit=max(args.repeat_tool_call_limit, 2),
                ),
                memory_control=memory_manager.default_control(),
            )
        else:
            session.config = replace(  # 恢复时只覆盖本次启动相关权限，不改历史模型配置。
                session.config,
                approval_policy=permission_mode.approval_policy,
                approvals_reviewer=permission_mode.approvals_reviewer,
                danger_full_access=permission_mode.danger_full_access,
                vision_mode="auto",
                approve_writes=False,
            )
        executor = (  # full 权限强制本地执行，其余情况服从 --sandbox。
            LocalExecutor()
            if permission_mode is PermissionMode.FULL or args.sandbox == "local"
            else DockerExecutor(args.docker_image, args.allow_network)
        )
        if permission_mode is PermissionMode.FULL:
            print(
                "警告：full 权限已关闭人工审批、自动审批、命令策略和工作区路径边界；"
                "命令将直接使用当前操作系统用户运行，--sandbox 的取值会被忽略。",
                file=sys.stderr,
            )
        elif args.sandbox == "local":
            print(
                "警告：local 执行器不是 OS 沙箱，高风险命令仍会进入配置的审批通道。",
                file=sys.stderr,
            )
        event_log = EventLog(session.state_dir / f"{session.id}.events.jsonl")  # 这是 UI 事件日志，不是 Session 事实源。
        shared_events = EventBus(  # 同一事件记录到日志，并用于更新进度阶段。
            combine_sinks(event_log.append, progress.observe),
            start_sequence=event_log.last_sequence(),
        )
        skills = SkillCatalog.discover(  # 按项目目录、Codex 目录、内置目录发现技能。
            [
                workspace / ".agents" / "skills",
                workspace / ".codex" / "skills",
                builtin_skills_root(),
            ]
        )
        agent_manager: AgentManager
        # ★ 只造一把锁，根 Agent 与所有子 Agent 共用。
        #
        # 这个细节是"看单个类会得出错误结论"的典型标本：读 ToolRegistry 的实现
        # 会以为"每个 registry 一把锁"，只有看**装配代码**才知道实例之间共享了什么。
        # 因此"这个东西有几个实例"必须从装配处回答，不能从类定义回答。
        #
        # 由此得到的真实语义（容易被想错，逐条列清）：
        #   ✅ 根会话与子 Agent 之间有文件级写互斥（同一把锁）
        #   ❌ 不是每个会话各有独立的锁
        #   ❌ 两个 pyharness 进程之间没有互斥（锁只在进程内）
        #   ❌ 管不住编辑器 / MCP 服务器 / 其他工具对同一文件的真实副作用
        shared_tool_lock = AsyncReadWriteLock()  # 根与全部子 Agent 共用一把进程内工具锁。

        def make_loop(target_session: Session) -> AgentLoop:
            """使用同一运行时构造根 Agent 与子 Agent 循环。

            同一个工厂同时造根 Agent 和所有子 Agent（AgentManager 拿它当工厂），
            因此两者共享 model_client、shared_events、shared_tool_lock 与 executor。
            但不是"完全相同的一张工具表"：

            * ``include_ask_user`` 只有根 Agent 为真（``delegation_depth == 0``），
              因为子 Agent 不能争抢终端输入；
            * ``approve_writes`` 来自各自 Session 的配置——子 Agent 的审批策略会被
              AgentManager 降级，见 ``AgentManager.spawn``。

            ⚠️ ``agent_manager`` 在本函数**定义之后**才被赋值，但函数体引用了它。
            这在 Python 里能工作是因为闭包捕获的是**变量名**而不是当时的值，
            只要在真正调用 ``make_loop`` 之前完成赋值即可（第 657 行就调用了它）。
            这是很容易看错的一处。
            """
            registry = build_default_registry(  # 每个 Agent 独立注册表，但共享执行锁。
                approve_writes=target_session.config.approve_writes,
                include_skills=True,
                include_multi_agent=True,
                include_ask_user=target_session.delegation_depth == 0,  # 只有根 Agent 可占用终端提问。
                execution_lock=shared_tool_lock,
            )
            memory_manager.register_query_tools(registry)  # 精确历史查询仍走统一工具管线。
            mcp_runtime.register_tools(  # 把已连接 MCP 工具并入当前 Agent 的工具表。
                registry,
                requires_approval=args.mcp_approval == "on",  # 所有 MCP 工具共用一个启动级审批开关。
            )
            return AgentLoop(
                target_session,
                model_client,
                registry,
                executor,
                event_bus=shared_events,
                approval_handler=approval_handler,
                memory_manager=memory_manager,
                agent_manager=agent_manager,
                skills=skills,
                question_handler=question_handler,
                prompt_config=prompt_config,
                response_instructions=(
                    CONSOLE_RESPONSE_INSTRUCTIONS
                    if target_session.delegation_depth == 0
                    else ""
                ),
            )

        agent_manager = AgentManager(make_loop, max_concurrent=args.max_agents)  # 赋值后闭包才能安全调用。
        loop = make_loop(session)  # 最后创建根循环，此时 AgentManager 已经就绪。
        print(
            f"PyHarness | session={session.id} | model={session.config.model} | "
            f"permissions={permission_mode.value} | vision={vision_mode} | "
            f"workspace={session.workspace}"
        )
        print(
            "输入任务；/model 切换模型；/memories 管理记忆；"
            "/compact 压缩上下文；/exit 退出。"
        )
        while True:  # CLI 始终进入可连续开启多个回合的 REPL。
            try:
                user_input = (await asyncio.to_thread(input, "\nyou> ")).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return await finish(0)
            if user_input in {"/exit", "/quit"}:
                return await finish(0)
            if user_input == "/compact":  # 显式压缩不创建普通用户回合。
                print(await loop.compact())
                continue
            if user_input == "/model":
                try:
                    refreshed_models = await model_client.list_models()
                    target_model = await select_model(
                        refreshed_models,
                        session.config.model,
                        allow_cancel=True,
                    )
                    if target_model is None:
                        print("已取消模型切换。")
                        continue
                    if target_model == session.config.model:
                        print(f"当前已经是模型：{target_model}")
                        continue
                    instructions = load_model_instructions(
                        target_model,
                        prompt_config,
                    )
                    previous_model = session.config.model
                    session.change_model(target_model, instructions)  # 通过事件同时记录模型与提示词版本。
                    print(f"模型已从 {previous_model} 切换为 {target_model}。")
                except (OSError, ValueError, RuntimeError) as exc:
                    print(f"模型切换失败：{exc}", file=sys.stderr)
                continue
            if user_input.startswith("/memories"):
                handle_memories_command(user_input, session, loop, memory_config)
                continue
            if user_input:
                await run_console_turn(loop, user_input, progress)  # 每次普通输入对应一个新的 turn。
    finally:
        if not memory_task.done():  # CLI 提前退出时不把后台任务遗留给已关闭的事件循环。
            memory_task.cancel()
        await asyncio.gather(memory_task, return_exceptions=True)  # 回收取消异常，保证干净退出。
        if session is not None:
            session.close()  # 退出时刷新最终检查点并释放该会话的生命周期写租约。


async def run_cli(args: argparse.Namespace) -> int:
    """组装依赖并运行交互式会话。"""
    workspace = args.workspace.expanduser().resolve()
    if not args.resume and workspace == DEFAULT_WORKSPACE:
        try:
            workspace.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"创建默认 workspace 失败：{exc}", file=sys.stderr)
            return 2
    if args.resume:
        try:
            resumed = Session.inspect(args.resume.resolve())  # 这里只读工作区，不触发崩溃修复写入。
            workspace = Path(str(resumed["workspace"])).resolve()
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            print(f"恢复会话失败：{exc}", file=sys.stderr)
            return 2
    if not workspace.is_dir():
        print(f"workspace 不存在：{workspace}", file=sys.stderr)
        return 2
    try:
        settings = ModelSettings.from_env(find_env_file(workspace, args.env_file))
        mcp_config = _load_mcp_config(args, workspace)
    except (OSError, ValueError) as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2
    model_client = OpenAIModelClient(settings=settings)
    mcp_runtime = McpRuntime(
        mcp_config,
        max_consecutive_failures=args.mcp_retry_limit,
    )
    try:
        await mcp_runtime.start()  # Agent 装配前先连接 MCP，注册表才能拿到远端工具。
        for server_name, error in mcp_runtime.failures.items():
            print(f"警告：MCP 服务器 {server_name!r} 未连接：{error}", file=sys.stderr)
        return await _run_connected_cli(
            args,
            workspace,
            settings,
            model_client,
            mcp_runtime,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"启动错误：{exc}", file=sys.stderr)
        return 2
    finally:
        await mcp_runtime.close()  # 无论启动或运行是否失败都关闭外部进程/连接。
        for error in mcp_runtime.shutdown_failures:
            print(f"警告：MCP 连接关闭失败，已隔离：{error}", file=sys.stderr)
        await model_client.close()  # 释放 HTTP 客户端连接池。


def main() -> int:
    """同步 CLI 入口。

    Returns:
        进程退出码。
    """
    return asyncio.run(run_cli(build_parser().parse_args()))
