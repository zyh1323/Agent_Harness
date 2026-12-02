"""本地记忆领域对象及序列化格式。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import hashlib
from typing import Any


@dataclass(slots=True)
class MemoryControl:
    """单个聊天独立持有的记忆控制项。"""

    use_memories: bool = True
    generate_memories: bool = True

    def to_dict(self) -> dict[str, bool]:
        """转换为会话文件可保存的字典。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "MemoryControl":
        """从旧版或新版会话数据恢复控制项。"""
        value = value or {}
        return cls(
            use_memories=bool(value.get("use_memories", True)),
            generate_memories=bool(value.get("generate_memories", True)),
        )


@dataclass(slots=True)
class Evidence:
    """一条记忆与来源会话之间的可审计证据。"""

    session_id: str
    excerpt: str

    def to_dict(self) -> dict[str, str]:
        """转换为 JSON 兼容字典。"""
        return asdict(self)


@dataclass(slots=True)
class DurableMemory:
    """经过全局整合、可注入后续会话的持久记忆。"""

    id: str
    content: str
    category: str = "context"
    confidence: float = 1.0
    workspaces: list[str] = field(default_factory=list)
    source_sessions: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0
    last_used_at: float | None = None

    @classmethod
    def create(
        cls,
        content: str,
        *,
        category: str,
        confidence: float,
        workspace: str,
        session_id: str,
        evidence: list[str],
        now: float,
    ) -> "DurableMemory":
        """从提取器输出创建带稳定标识的记忆。"""
        normalized = " ".join(content.split()).casefold()
        memory_id = "mem_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:20]
        return cls(
            id=memory_id,
            content=content.strip(),
            category=category.strip() or "context",
            confidence=max(0.0, min(float(confidence), 1.0)),
            workspaces=[workspace],
            source_sessions=[session_id],
            evidence=[Evidence(session_id, item.strip()) for item in evidence if item.strip()],
            created_at=now,
            updated_at=now,
        )

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 兼容字典。"""
        value = asdict(self)
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DurableMemory":
        """从磁盘字典恢复持久记忆。"""
        allowed = {item.name for item in fields(cls)}
        data = {key: item for key, item in dict(value).items() if key in allowed}
        evidence = data.get("evidence", [])
        data["evidence"] = [
            Evidence(str(item.get("session_id", "")), str(item.get("excerpt", "")))
            for item in evidence
            if isinstance(item, dict)
        ] if isinstance(evidence, list) else []
        return cls(**data)


@dataclass(slots=True)
class RawMemory:
    """从单个历史会话提取但尚未全局整合的记忆。"""

    session_id: str
    workspace: str
    summary: str
    memories: list[DurableMemory]
    recent_inputs: list[str]
    generated_at: float
    source_updated_at: float

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 兼容字典。"""
        return {
            "session_id": self.session_id,
            "workspace": self.workspace,
            "summary": self.summary,
            "memories": [item.to_dict() for item in self.memories],
            "recent_inputs": list(self.recent_inputs),
            "generated_at": self.generated_at,
            "source_updated_at": self.source_updated_at,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RawMemory":
        """从磁盘字典恢复原始记忆。"""
        memories = value.get("memories", [])
        recent_inputs = value.get("recent_inputs", [])
        return cls(
            session_id=str(value["session_id"]),
            workspace=str(value.get("workspace", "")),
            summary=str(value.get("summary", "")),
            memories=[
                DurableMemory.from_dict(item)
                for item in memories
                if isinstance(item, dict)
            ] if isinstance(memories, list) else [],
            recent_inputs=[str(item) for item in recent_inputs]
            if isinstance(recent_inputs, list) else [],
            generated_at=float(value.get("generated_at", 0)),
            source_updated_at=float(value.get("source_updated_at", 0)),
        )
