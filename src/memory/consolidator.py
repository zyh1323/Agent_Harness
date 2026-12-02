"""使用模型把近期原始记忆整合为全局持久记忆。"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Awaitable, Callable

from src.memory.extractor import _ignore_event, _parse_json_object
from src.memory.models import DurableMemory, Evidence, RawMemory
from src.memory.redactor import redact_secrets
from src.model.client import ModelClient, collect_response
from src.model.responses import ModelRequest
from src.prompts import load_memory_consolidate_instructions


class MemoryConsolidator:
    """消除重复与过时项，并保留来源和使用时间。"""

    def __init__(
        self,
        client: ModelClient,
        default_model: str,
        model: str | None = None,
        prompt_config: Path | None = None,
    ) -> None:
        """初始化全局整合器。"""
        self.client = client
        self.model = model or default_model
        self.instructions = load_memory_consolidate_instructions(prompt_config)

    async def consolidate(
        self,
        raw_memories: list[RawMemory],
        previous_summary: str,
        previous_memories: list[DurableMemory],
        *,
        on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        now: float | None = None,
    ) -> tuple[str, list[DurableMemory]]:
        """将原始记忆与既有结果合并为新的全局快照。"""
        timestamp = now if now is not None else time.time()
        request_data = _bounded_request_data(
            previous_summary, previous_memories, raw_memories
        )
        response = await collect_response(
            self.client,
            ModelRequest(
                model=self.model,
                instructions=self.instructions,
                history=[{
                    "role": "user",
                    "content": json.dumps(
                        request_data, ensure_ascii=False, separators=(",", ":")
                    ),
                }],
                tools=[],
                parallel_tool_calls=False,
            ),
            on_event or _ignore_event,
        )
        data = _parse_json_object(response.output_text)
        previous_by_id = {item.id: item for item in previous_memories}
        source_by_id = {
            item.id: item for item in previous_memories
        }
        source_by_id.update({
            memory.id: memory
            for raw in raw_memories
            for memory in raw.memories
        })
        returned = data.get("memories")
        if not isinstance(returned, list):
            raise ValueError("记忆整合结果缺少 memories 数组")
        if not returned and (previous_memories or any(raw.memories for raw in raw_memories)):
            raise ValueError("记忆整合结果为空，已拒绝覆盖既有记忆")
        result: list[DurableMemory] = []
        represented_ids: set[str] = set()
        for value in returned:
            if not isinstance(value, dict):
                continue
            content = redact_secrets(str(value.get("content", "")).strip())
            if not content or content == "[REDACTED]":
                continue
            source_ids = [str(item) for item in value.get("source_memory_ids", [])]
            sources = [source_by_id[item] for item in source_ids if item in source_by_id]
            requested_id = str(value.get("id", ""))
            previous = previous_by_id.get(requested_id)
            if previous is not None:
                sources.append(previous)
                represented_ids.add(previous.id)
            session_ids = _unique(
                str(item)
                for source in sources
                for item in source.source_sessions
            )
            workspaces = _unique(
                str(item) for source in sources for item in source.workspaces
            )
            evidence = _unique_evidence(sources)
            seed_session = session_ids[0] if session_ids else "consolidated"
            seed_workspace = workspaces[0] if workspaces else ""
            memory = DurableMemory.create(
                content,
                category=redact_secrets(str(value.get("category", "context"))),
                confidence=_safe_confidence(value.get("confidence", 1.0)),
                workspace=seed_workspace,
                session_id=seed_session,
                evidence=[item.excerpt for item in evidence],
                now=timestamp,
            )
            memory.workspaces = workspaces
            memory.source_sessions = session_ids
            memory.evidence = evidence
            preserved = previous_by_id.get(memory.id) or previous
            if preserved is not None:
                memory.id = preserved.id
                memory.created_at = preserved.created_at
                memory.last_used_at = preserved.last_used_at
                represented_ids.add(preserved.id)
            result.append(memory)
        deleted_ids = data.get("deleted_memory_ids", [])
        if not isinstance(deleted_ids, list):
            deleted_ids = []
        deleted = {str(item) for item in deleted_ids}
        for previous in previous_memories:
            if previous.id not in represented_ids and previous.id not in deleted:
                result.append(previous)
        result_ids = {item.id for item in result}
        for raw in raw_memories:
            for memory in raw.memories:
                if memory.id not in result_ids:
                    result.append(memory)
                    result_ids.add(memory.id)
        return redact_secrets(str(data.get("summary", "")).strip()), _deduplicate(result)


def _bounded_request_data(
    previous_summary: str,
    previous_memories: list[DurableMemory],
    raw_memories: list[RawMemory],
    budget: int = 120_000,
) -> dict[str, Any]:
    """按完整对象构造有界且合法的整合请求。"""
    result: dict[str, Any] = {
        "previous_summary": previous_summary[:20_000],
        "previous_memories": [],
        "raw_memories": [],
        "input_truncated": False,
    }
    used = len(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    groups = (
        ("previous_memories", [item.to_dict() for item in previous_memories]),
        ("raw_memories", [item.to_dict() for item in raw_memories]),
    )
    for key, items in groups:
        for item in items:
            compact = _compact_memory_payload(item)
            size = len(json.dumps(compact, ensure_ascii=False, separators=(",", ":"))) + 1
            if used + size > budget:
                result["input_truncated"] = True
                continue
            result[key].append(compact)
            used += size
    return result


def _compact_memory_payload(value: dict[str, Any]) -> dict[str, Any]:
    """限制单个记忆对象中的长文本和证据数量。"""
    data = dict(value)
    if "content" in data:
        data["content"] = str(data["content"])[:2_000]
    if "summary" in data:
        data["summary"] = str(data["summary"])[:2_000]
    evidence = data.get("evidence")
    if isinstance(evidence, list):
        data["evidence"] = evidence[:5]
    memories = data.get("memories")
    if isinstance(memories, list):
        data["memories"] = [_compact_memory_payload(item) for item in memories[:32] if isinstance(item, dict)]
    recent = data.get("recent_inputs")
    if isinstance(recent, list):
        data["recent_inputs"] = [str(item)[:500] for item in recent[-10:]]
    return data


def _safe_confidence(value: Any) -> float:
    """容错解析整合模型给出的置信度。"""
    try:
        return max(0.0, min(float(value), 1.0))
    except (TypeError, ValueError):
        return 1.0


def _unique(values) -> list[str]:
    """按首次出现顺序去重字符串。"""
    return list(dict.fromkeys(value for value in values if value))


def _unique_evidence(sources: list[DurableMemory]) -> list[Evidence]:
    """合并来源条目中的证据并限制体积。"""
    result: list[Evidence] = []
    seen: set[tuple[str, str]] = set()
    for source in sources:
        for item in source.evidence:
            key = (item.session_id, item.excerpt)
            if key not in seen:
                result.append(Evidence(item.session_id, item.excerpt))
                seen.add(key)
    return result[:20]


def _deduplicate(memories: list[DurableMemory]) -> list[DurableMemory]:
    """使用稳定内容标识消除模型返回的重复条目。"""
    result: dict[str, DurableMemory] = {}
    for memory in memories:
        result[memory.id] = memory
    return list(result.values())
