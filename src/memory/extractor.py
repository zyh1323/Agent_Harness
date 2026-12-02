"""使用模型从单个空闲会话提取候选记忆。"""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any, Awaitable, Callable

from src.memory.models import DurableMemory, RawMemory
from src.memory.redactor import redact_secrets
from src.model.client import ModelClient, collect_response
from src.model.responses import ModelRequest
from src.prompts import load_memory_extract_instructions


class MemoryExtractor:
    """把单会话记录转换为摘要、候选条目与支持证据。"""

    def __init__(
        self,
        client: ModelClient,
        default_model: str,
        model: str | None = None,
        prompt_config: Path | None = None,
    ) -> None:
        """初始化提取器。"""
        self.client = client
        self.model = model or default_model
        self.instructions = load_memory_extract_instructions(prompt_config)

    async def extract(
        self,
        session: dict[str, Any],
        *,
        on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        now: float | None = None,
    ) -> RawMemory:
        """提取一个会话中可跨聊天复用的信息。

        Args:
            session: 由事件日志或旧快照产生的会话投影。
            on_event: 可选模型事件接收器。
            now: 测试可覆盖的当前时间戳。

        Returns:
            已对全部生成字段脱敏的原始记忆。
        """
        response = await collect_response(
            self.client,
            ModelRequest(
                model=self.model,
                instructions=self.instructions,
                history=[{"role": "user", "content": _render_session(session)}],
                tools=[],
                parallel_tool_calls=False,
            ),
            on_event or _ignore_event,
        )
        data = _parse_json_object(response.output_text)
        timestamp = now if now is not None else time.time()
        session_id = str(session["id"])
        workspace = str(session.get("workspace", ""))
        memories: list[DurableMemory] = []
        raw_items = data.get("memories", [])
        if not isinstance(raw_items, list):
            raw_items = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            content = redact_secrets(str(item.get("content", "")).strip())
            if not content or content == "[REDACTED]":
                continue
            raw_evidence = item.get("evidence", [])
            evidence = [
                redact_secrets(str(value.get("excerpt", value) if isinstance(value, dict) else value))
                for value in raw_evidence
            ]
            memories.append(DurableMemory.create(
                content,
                category=redact_secrets(str(item.get("category", "context"))),
                confidence=_confidence(item.get("confidence", 1.0)),
                workspace=workspace,
                session_id=session_id,
                evidence=evidence,
                now=timestamp,
            ))
        raw_recent_inputs = data.get("recent_inputs", [])
        if not isinstance(raw_recent_inputs, list):
            raw_recent_inputs = []
        recent_inputs = [
            redact_secrets(str(value))[:1000]
            for value in raw_recent_inputs
            if str(value).strip()
        ][-10:]
        return RawMemory(
            session_id=session_id,
            workspace=workspace,
            summary=redact_secrets(str(data.get("summary", ""))).strip(),
            memories=memories,
            recent_inputs=recent_inputs,
            generated_at=timestamp,
            source_updated_at=float(session.get("updated_at", 0)),
        )


async def _ignore_event(_event: dict[str, Any]) -> None:
    """丢弃记忆后台模型的流式事件。"""


def _render_session(session: dict[str, Any]) -> str:
    """结构化裁剪对话事实，并排除运行时注入内容。"""
    allowed_history: list[dict[str, Any]] = []
    excluded_markers = (
        "# AGENTS.md instructions",
        "<environment_context>",
        "<runtime_context_cleared>",
        "<local_memories>",
        "<skill ",
        "<available_skills>",
        "<conversation_summary>",
        "<agent_guard>",
        "<token_budget>",
    )
    sources = session.get("history_sources", [])
    if not isinstance(sources, list):
        sources = []
    excluded_sources = {
        "repeat_guard", "token_budget", "context_compaction",
        "runtime_context", "skill", "project_instructions",
    }
    history = session.get("history", [])
    if not isinstance(history, list):
        history = []
    for index, raw_item in enumerate(history):
        if not isinstance(raw_item, dict):
            continue
        source = str(sources[index]) if index < len(sources) else ""
        if source in excluded_sources:
            continue
        item_type = str(raw_item.get("type", "message"))
        if item_type in {"function_call", "function_call_output"}:
            allowed_history.append(raw_item)
            continue
        if raw_item.get("role") not in {"user", "assistant"}:
            continue
        content = raw_item.get("content", "")
        serialized_content = (
            json.dumps(content, ensure_ascii=False)
            if isinstance(content, (list, dict))
            else str(content)
        )
        if any(marker in serialized_content for marker in excluded_markers):
            continue
        allowed_history.append(raw_item)
    turns = session.get("turns", [])
    if not isinstance(turns, list):
        turns = []
    payload = {
        "session_id": session.get("id"),
        "workspace": session.get("workspace"),
        "turns": _fit_items(turns, 20_000),
        "user_answers": _fit_items(
            session.get("user_answers", [])
            if isinstance(session.get("user_answers", []), list)
            else [],
            8_000,
        ),
        "history": _fit_items(allowed_history, 58_000, from_tail=True),
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _fit_items(
    items: list[Any], budget: int, *, from_tail: bool = False
) -> list[Any]:
    """按完整条目裁剪列表，保证输出仍是合法 JSON。"""
    selected: list[Any] = []
    used = 2
    iterable = reversed(items) if from_tail else iter(items)
    for item in iterable:
        size = len(json.dumps(item, ensure_ascii=False, separators=(",", ":"))) + 1
        if selected and used + size > budget:
            break
        if size > budget:
            continue
        selected.append(item)
        used += size
    if from_tail:
        selected.reverse()
    return selected


def _confidence(value: Any) -> float:
    """容错解析模型给出的置信度。"""
    try:
        return max(0.0, min(float(value), 1.0))
    except (TypeError, ValueError):
        return 1.0


def _parse_json_object(text: str) -> dict[str, Any]:
    """从纯 JSON 或 Markdown 代码块解析对象。"""
    value = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", value, re.S | re.I)
    if fenced:
        value = fenced.group(1)
    else:
        start = value.find("{")
        end = value.rfind("}")
        if start >= 0 and end > start:
            value = value[start:end + 1]
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("记忆模型必须返回 JSON 对象")
    return parsed
