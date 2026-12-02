"""工具系统的基础接口和执行上下文。"""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from dataclasses import field
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from src.sandbox.approvals import ApprovalBroker
from src.sandbox.docker import ProcessExecutor
from src.sandbox.policy import CommandPolicy
from src.context.truncate import truncate_text

if TYPE_CHECKING:
    from src.agent.multi_agent import AgentManager
    from src.agent.session import Session
    from src.skills import SkillCatalog


EventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]
QuestionHandler = Callable[[str, list[str]], Awaitable[str]]


@dataclass(slots=True)
class FileObservationStore:
    """保存本进程已读取文件的内容版本，不跨会话持久化。"""

    versions: dict[Path, tuple[int, int, str] | None] = field(default_factory=dict)

    @staticmethod
    def _fingerprint(path: Path) -> tuple[int, int, str] | None:
        """流式计算稳定文件版本；不存在时返回 ``None``。"""
        if not path.is_file():
            return None
        before = path.stat()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = path.stat()
        before_stat = before.st_size, before.st_mtime_ns
        after_stat = after.st_size, after.st_mtime_ns
        if before_stat != after_stat:
            raise RuntimeError(f"文件在校验期间发生变化：{path}")
        return after.st_size, after.st_mtime_ns, digest

    def observe(
        self, path: Path, fingerprint: tuple[int, int, str] | None = None
    ) -> None:
        """记录一次由读取工具完成的存在性与内容观察。"""
        resolved = path.resolve()
        self.versions[resolved] = (
            fingerprint if fingerprint is not None else self._fingerprint(resolved)
        )

    def validate_existing(
        self,
        path: Path,
        *,
        verify_content: bool = False,
    ) -> str | None:
        """校验目标已读且自读取后没有变化，成功时返回 ``None``。"""
        resolved = path.resolve()
        if resolved not in self.versions:
            return f'修改前必须先使用 read_file 读取 "{path}"'
        observed = self.versions[resolved]
        if observed is None:
            return f'读取时文件不存在，不能按更新方式修改 "{path}"'
        if not resolved.is_file():
            return f'文件在读取后已被删除："{path}"'
        current_stat = resolved.stat()
        if observed[:2] != (current_stat.st_size, current_stat.st_mtime_ns):
            return f'文件在读取后已变化，请重新读取："{path}"'
        if verify_content:
            try:
                current = self._fingerprint(resolved)
            except (OSError, RuntimeError) as exc:
                return f'无法稳定校验文件版本，请重新读取："{path}"：{exc}'
            if observed != current:
                return f'文件在读取后已变化，请重新读取："{path}"'
        return None


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """一个模型可见工具的元数据。"""

    name: str
    description: str
    parameters: dict[str, Any]
    side_effect: Literal["read", "write", "execute", "control"] = "read"
    parallel_safe: bool = True
    requires_approval: bool = False
    strict: bool = False
    timeout_seconds: float | None = None
    model_visible: bool = True
    holds_execution_lock: bool | None = None
    """是否在执行期间占用全局工具锁。

    ``None`` 表示按 ``side_effect`` 推导：``control`` 工具默认不持锁，其余
    工具持锁。等待子 Agent 或用户输入的阻塞式控制工具必须显式不持锁，
    否则会阻塞共享同一把锁的所有子 Agent 工具调用。
    """

    def __post_init__(self) -> None:
        """拒绝无法形成稳定工具契约的定义。"""
        if not self.name.strip():
            raise ValueError("工具名称不能为空")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("工具超时必须大于 0 秒")

    @property
    def uses_execution_lock(self) -> bool:
        """返回执行期间是否占用全局工具锁。

        Returns:
            显式声明优先；未声明时控制类工具不持锁，其余工具持锁。
        """
        if self.holds_execution_lock is not None:
            return self.holds_execution_lock
        return self.side_effect != "control"

    def to_model_schema(self) -> dict[str, Any]:
        """转换为 Responses API 的函数工具定义。

        Returns:
            可直接发送给模型的工具 schema。
        """
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "strict": self.strict,
        }


@dataclass(slots=True)
class ToolContext:
    """工具执行所需的、与具体工具无关的依赖。"""

    session_id: str
    turn_id: str
    workspace: Path
    cancel_event: asyncio.Event
    approvals: ApprovalBroker
    command_policy: CommandPolicy
    executor: ProcessExecutor
    emit: EventCallback
    max_output_chars: int = 20_000
    tool_timeout_seconds: float = 120.0
    session: Session | None = None
    agent_manager: AgentManager | None = None
    skills: SkillCatalog | None = None
    file_observations: FileObservationStore = field(
        default_factory=FileObservationStore
    )
    question_handler: QuestionHandler | None = None
    danger_full_access: bool = False
    model: str = ""
    vision_supported: bool | None = None

    def resolve_path(self, relative_path: str) -> Path:
        """解析路径；普通模式限制在 workspace，完全模式允许越界。

        Args:
            relative_path: 相对 workspace 的路径；完全模式也接受绝对路径。

        Returns:
            规范化后的绝对路径。

        Raises:
            ValueError: 路径越过 workspace 边界时抛出。
        """
        workspace = self.workspace.resolve()
        raw_path = Path(relative_path).expanduser()
        candidate = (
            raw_path.resolve()
            if raw_path.is_absolute()
            else (workspace / raw_path).resolve()
        )
        if self.danger_full_access:
            return candidate
        try:
            candidate.relative_to(workspace)
        except ValueError as exc:
            raise ValueError(f"路径越过 workspace：{relative_path}") from exc
        return candidate

    def clip_output(self, text: str) -> tuple[str, bool]:
        """截断过长输出，避免快速耗尽上下文窗口。

        Args:
            text: 原始工具输出。

        Returns:
            截断后的文本和是否发生截断。
        """
        return truncate_text(
            text,
            self.max_output_chars,
            preserve_tail=self.max_output_chars // 2,
        )


class BaseTool(ABC):
    """所有工具必须实现的抽象基类。"""

    spec: ToolSpec

    @abstractmethod
    async def run(self, arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
        """执行工具。

        Args:
            arguments: 模型传入的结构化参数。
            context: 当前工具执行上下文。

        Returns:
            可 JSON 序列化的工具结果。
        """
        raise NotImplementedError


def object_schema(
    properties: dict[str, Any], required: list[str] | None = None
) -> dict[str, Any]:
    """构造统一风格的 JSON Schema 对象。

    Args:
        properties: 字段定义。
        required: 必填字段名称。

    Returns:
        对象类型 JSON Schema。
    """
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }
