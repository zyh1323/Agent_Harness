"""不依赖数据库的长期记忆语义改写与原始事件精确检索。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import unicodedata
from typing import TYPE_CHECKING, Any, Iterable

from src.agent.session_events import (
    HISTORY_APPEND_EVENT_TYPES,
    SessionEvent,
    SessionEventStore,
    project_session,
)
from src.model.client import ModelClient, collect_response
from src.model.responses import ModelRequest
from src.prompts import load_memory_query_rewrite_instructions

if TYPE_CHECKING:
    from src.agent.session import Session


_DEFAULT_SEARCH_EVENT_TYPES = HISTORY_APPEND_EVENT_TYPES | {
    "history.replaced",
    "turn.started",
    "turn.completed",
    "turn.failed",
    "turn.interrupted",
    "turn.incomplete",
    "compaction.completed",
    "session.model.changed",
}
_QUERY_EVENT_TYPES = {
    "memory.query.rewritten",
    "memory.query.executed",
    "memory.query.read",
}
_QUERY_TOOL_NAMES = {"session_search", "session_event_search", "session_event_read"}
_SESSION_ID_PATTERN = re.compile(r"session_[A-Za-z0-9_-]+\Z")
_WORD_PATTERN = re.compile(r"[A-Za-z0-9_./:\\-]{2,}|[\u3400-\u9fff]{2,}")


@dataclass(frozen=True, slots=True)
class QueryPlan:
    """一次可审计的语义查询改写结果。"""

    original: str
    queries: tuple[str, ...]
    keywords: tuple[str, ...]
    identifiers: tuple[str, ...]
    used_model: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """转换为可写入事件流的 JSON 结构。"""
        return {
            "original": self.original,
            "queries": list(self.queries),
            "keywords": list(self.keywords),
            "identifiers": list(self.identifiers),
            "used_model": self.used_model,
            "error": self.error,
        }


class MemoryQueryEngine:
    """先语义改写，再流式扫描同工作区的权威会话事件。"""

    def __init__(
        self,
        client: ModelClient,
        default_model: str,
        model: str | None = None,
        prompt_config: Path | None = None,
    ) -> None:
        """保存查询模型和独立提示词；不建立索引或数据库。"""
        self.client = client
        self.default_model = default_model
        self.model = model
        self.instructions = load_memory_query_rewrite_instructions(prompt_config)

    async def rewrite(self, query: str, *, runtime_model: str = "") -> QueryPlan:
        """用模型生成同义查询；模型失败时退回确定性的字面查询。"""
        original = query.strip()
        if not original:
            raise ValueError("历史查询不能为空")
        model = self.model or runtime_model or self.default_model
        try:
            response = await collect_response(
                self.client,
                ModelRequest(
                    model=model,
                    instructions=self.instructions,
                    history=[{"role": "user", "content": original}],
                    tools=[],
                    parallel_tool_calls=False,
                ),
                _ignore_model_event,
            )
            value = _parse_json_object(response.output_text)
            queries = _strings(value.get("queries"), 5)
            keywords = _strings(value.get("keywords"), 12)
            identifiers = _strings(value.get("identifiers"), 12)
            if not queries:
                queries = [original]
            elif _normalize(original) not in {_normalize(item) for item in queries}:
                queries.insert(0, original)
            return QueryPlan(
                original,
                tuple(queries[:5]),
                tuple(keywords),
                tuple(identifiers),
                True,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return QueryPlan(
                original,
                (original,),
                tuple(_lexical_terms(original)[:12]),
                (),
                False,
                f"{type(exc).__name__}: {exc}",
            )

    def search_events(
        self,
        session_dir: Path,
        workspace: Path,
        plan: QueryPlan,
        *,
        current_session: Session | None = None,
        session_id: str | None = None,
        event_types: set[str] | None = None,
        surfaces: set[str] | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """扫描 JSONL 事件并返回有序命中；压缩遮蔽的旧事件仍可命中。"""
        requested_types = event_types or _DEFAULT_SEARCH_EVENT_TYPES
        requested_surfaces = surfaces or {"current", "shadowed", "log-only"}
        hits: list[dict[str, Any]] = []
        scanned_sessions = 0
        scanned_events = 0
        skipped_sessions = 0
        paths = _event_paths(session_dir, session_id)
        for path in paths:
            candidate_id = path.name.removesuffix(".session.jsonl")
            try:
                events = (
                    current_session.event_snapshot()
                    if current_session is not None
                    and candidate_id == current_session.id
                    else SessionEventStore(path, candidate_id).read_all()
                )
                if not _same_workspace(events, workspace):
                    continue
                scanned_sessions += 1
                projection = project_session(events)
                current_sequences = set(projection.surface_sequences)
                excluded_sequences = _query_artifact_sequences(events)
                for event in events:
                    scanned_events += 1
                    if event.type not in requested_types:
                        continue
                    if event.type in _QUERY_EVENT_TYPES or event.sequence in excluded_sequences:
                        continue
                    surface = _surface(event, current_sequences)
                    if surface not in requested_surfaces:
                        continue
                    text = _event_text(event)
                    score, matched = _score(text, plan)
                    if score <= 0:
                        continue
                    hits.append({
                        "session_id": candidate_id,
                        "sequence": event.sequence,
                        "ordinal": event.sequence - 1,
                        "timestamp": _timestamp(event.created_at),
                        "event_type": event.type,
                        "surface": surface,
                        "score": round(score, 3),
                        "matched": matched,
                        "excerpt": _excerpt(text, matched),
                    })
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                skipped_sessions += 1
        hits.sort(
            key=lambda item: (
                float(item["score"]),
                str(item["timestamp"]),
                int(item["sequence"]),
            ),
            reverse=True,
        )
        bounded = hits[: max(1, min(int(limit), 50))]
        return {
            "query_plan": plan.to_dict(),
            "matches": bounded,
            "stats": {
                "scanned_sessions": scanned_sessions,
                "scanned_events": scanned_events,
                "matched_events": len(hits),
                "skipped_sessions": skipped_sessions,
            },
        }

    def search_sessions(
        self,
        session_dir: Path,
        workspace: Path,
        plan: QueryPlan,
        *,
        current_session: Session | None = None,
        session_id: str | None = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        """把事件命中按会话聚合，作为精确读取前的导航层。"""
        requested = max(1, min(int(limit), 20))
        raw = self.search_events(
            session_dir,
            workspace,
            plan,
            current_session=current_session,
            session_id=session_id,
            limit=50,
        )
        grouped: dict[str, dict[str, Any]] = {}
        for hit in raw["matches"]:
            group = grouped.setdefault(
                str(hit["session_id"]),
                {
                    "session_id": hit["session_id"],
                    "score": 0.0,
                    "latest_timestamp": hit["timestamp"],
                    "match_count": 0,
                    "top_events": [],
                },
            )
            group["score"] = round(float(group["score"]) + float(hit["score"]), 3)
            group["match_count"] = int(group["match_count"]) + 1
            if len(group["top_events"]) < 3:
                group["top_events"].append({
                    key: hit[key]
                    for key in (
                        "sequence", "ordinal", "event_type", "surface",
                        "score", "excerpt",
                    )
                })
        sessions = sorted(
            grouped.values(),
            key=lambda item: (float(item["score"]), str(item["latest_timestamp"])),
            reverse=True,
        )[:requested]
        return {
            "query_plan": plan.to_dict(),
            "sessions": sessions,
            "stats": raw["stats"],
        }

    def read_event(
        self,
        session_dir: Path,
        workspace: Path,
        session_id: str,
        sequence: int,
        *,
        current_session: Session | None = None,
        before: int = 2,
        after: int = 2,
    ) -> dict[str, Any]:
        """按稳定序号读取原始事件及有界邻居，不读取派生快照。"""
        if not _SESSION_ID_PATTERN.fullmatch(session_id):
            raise ValueError("session_id 格式非法")
        path = session_dir.resolve() / f"{session_id}.session.jsonl"
        if not path.is_file():
            raise KeyError(f"会话事件不存在：{session_id}")
        events = (
            current_session.event_snapshot()
            if current_session is not None and current_session.id == session_id
            else SessionEventStore(path, session_id).read_all()
        )
        if not _same_workspace(events, workspace):
            raise PermissionError("只能读取与当前会话完全相同工作区的历史事件")
        target = int(sequence)
        if target < 1 or target > len(events):
            raise IndexError(f"事件序号越界：{target}，有效范围 1..{len(events)}")
        projection = project_session(events)
        current_sequences = set(projection.surface_sequences)
        left = max(0, target - 1 - max(0, min(int(before), 20)))
        right = min(len(events), target + max(0, min(int(after), 20)))
        rows = [
            {
                "sequence": event.sequence,
                "ordinal": event.sequence - 1,
                "surface": _surface(event, current_sequences),
                "record": event.to_dict(),
            }
            for event in events[left:right]
        ]
        return {
            "session_id": session_id,
            "target_sequence": target,
            "events": rows,
        }


async def _ignore_model_event(_: dict[str, Any]) -> None:
    """查询改写不把独立模型流转发到主 Agent UI。"""


def _parse_json_object(text: str) -> dict[str, Any]:
    """接受纯 JSON 或带少量包裹文本的 JSON 对象。"""
    stripped = text.strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("查询改写模型没有返回 JSON 对象") from None
        value = json.loads(stripped[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("查询改写结果必须是 JSON 对象")
    return value


def _strings(value: Any, limit: int) -> list[str]:
    """规范化模型返回的字符串数组并稳定去重。"""
    if not isinstance(value, list):
        return []
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item).strip()
        key = _normalize(text)
        if text and key not in seen:
            seen.add(key)
            result.append(text)
        if len(result) >= limit:
            break
    return result


def _event_paths(session_dir: Path, session_id: str | None) -> list[Path]:
    """解析允许扫描的事件文件，并按最近修改时间优先。"""
    root = session_dir.resolve()
    if session_id is not None:
        if not _SESSION_ID_PATTERN.fullmatch(session_id):
            raise ValueError("session_id 格式非法")
        path = root / f"{session_id}.session.jsonl"
        return [path] if path.is_file() else []
    paths = list(root.glob("session_*.session.jsonl")) if root.is_dir() else []
    paths.sort(key=lambda path: path.stat().st_mtime_ns, reverse=True)
    return paths


def _same_workspace(events: list[SessionEvent], workspace: Path) -> bool:
    """实施 DSH 风格的工作区权限边界：规范化路径必须完全相等。"""
    created = next((event for event in events if event.type == "session.created"), None)
    if created is None:
        return False
    recorded = created.data.get("workspace")
    if not isinstance(recorded, str) or not recorded.strip():
        return False
    return _workspace_key(Path(recorded)) == _workspace_key(workspace)


def _workspace_key(path: Path) -> str:
    """生成兼容 Windows 大小写语义的规范工作区键。"""
    return str(path.expanduser().resolve()).replace("\\", "/").casefold()


def _surface(event: SessionEvent, current_sequences: set[int]) -> str:
    """标记事件当前可见、已被压缩遮蔽或仅属于审计日志。"""
    if event.sequence in current_sequences:
        return "current"
    if event.type in HISTORY_APPEND_EVENT_TYPES or event.type == "history.replaced":
        return "shadowed"
    return "log-only"


def _query_artifact_sequences(events: list[SessionEvent]) -> set[int]:
    """排除历史查询自己的调用和结果，避免检索结果递归污染。"""
    call_ids: set[str] = set()
    excluded: set[int] = set()
    for event in events:
        if event.type in _QUERY_EVENT_TYPES:
            excluded.add(event.sequence)
        for item in event.data.get("items", []):
            if not isinstance(item, dict):
                continue
            if item.get("type") == "function_call" and item.get("name") in _QUERY_TOOL_NAMES:
                call_ids.add(str(item.get("call_id") or item.get("id") or ""))
                excluded.add(event.sequence)
            if (
                item.get("type") == "function_call_output"
                and str(item.get("call_id", "")) in call_ids
            ):
                excluded.add(event.sequence)
    return excluded


def _event_text(event: SessionEvent) -> str:
    """把事件载荷中的字符串按字段顺序展平，保留可搜索标识符。"""
    parts = [event.type]
    parts.extend(_walk_strings(event.data))
    return "\n".join(part for part in parts if part).strip()


def _walk_strings(value: Any) -> Iterable[str]:
    """递归枚举 JSON 结构中的键与字符串值。"""
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _walk_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_strings(item)
    elif isinstance(value, str):
        yield value
    elif value is not None and not isinstance(value, (dict, list)):
        yield str(value)


def _score(text: str, plan: QueryPlan) -> tuple[float, str]:
    """对改写短语、关键词和标识符进行可解释的确定性打分。"""
    haystack = _normalize(text)
    score = 0.0
    best = ""
    best_weight = 0.0
    weighted_terms = [
        *((item, 12.0) for item in plan.queries),
        *((item, 6.0) for item in plan.keywords),
        *((item, 20.0) for item in plan.identifiers),
    ]
    seen: set[str] = set()
    for raw, weight in weighted_terms:
        term = _normalize(raw)
        if not term or term in seen:
            continue
        seen.add(term)
        if term in haystack:
            gained = weight + min(len(term), 40) / 10
            score += gained
            if gained > best_weight:
                best, best_weight = raw, gained
            continue
        tokens = _lexical_terms(raw)
        matched = [token for token in tokens if _normalize(token) in haystack]
        if matched:
            gained = weight * len(matched) / max(len(tokens), 1) * 0.45
            score += gained
            if gained > best_weight:
                best, best_weight = matched[0], gained
    return score, best


def _lexical_terms(text: str) -> list[str]:
    """提取字面词；中文长词额外拆成双字片段供失败回退使用。"""
    terms = _WORD_PATTERN.findall(text)
    expanded: list[str] = []
    for term in terms:
        expanded.append(term)
        if re.fullmatch(r"[\u3400-\u9fff]{4,}", term):
            expanded.extend(term[index : index + 2] for index in range(len(term) - 1))
    return list(dict.fromkeys(expanded))


def _normalize(text: str) -> str:
    """执行 Unicode 兼容归一化、大小写折叠和空白收敛。"""
    normalized = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join(normalized.split())


def _excerpt(text: str, matched: str, width: int = 360) -> str:
    """围绕最佳命中生成有界原文片段。"""
    compact = " ".join(text.split())
    if len(compact) <= width:
        return compact
    index = compact.casefold().find(str(matched).casefold()) if matched else -1
    if index < 0:
        return compact[:width] + "…"
    start = max(0, index - width // 2)
    end = min(len(compact), start + width)
    return ("…" if start else "") + compact[start:end] + ("…" if end < len(compact) else "")


def _timestamp(value: float) -> str:
    """把事件时间转换为稳定 UTC 文本。"""
    return datetime.fromtimestamp(value, timezone.utc).isoformat().replace("+00:00", "Z")
