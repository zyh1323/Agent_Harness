"""本地记忆生成物的原子持久化与可读视图。"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any

from src.memory.models import DurableMemory, RawMemory


class MemoryStore:
    """管理摘要、持久条目、近期输入、证据和处理状态。"""

    def __init__(self, root: Path) -> None:
        """初始化本地记忆仓库。

        Args:
            root: 记忆根目录，通常为 ``~/.pyharness/memories``。
        """
        self.root = root.expanduser().resolve()
        self.raw_dir = self.root / "raw"
        self.evidence_dir = self.root / "evidence"
        self._thread_lock = threading.RLock()
        self._lock_state = threading.local()

    @property
    def durable_json(self) -> Path:
        """返回持久记忆的机器可读文件。"""
        return self.root / "durable.json"

    @property
    def state_file(self) -> Path:
        """返回后台处理游标文件。"""
        return self.root / "state.json"

    def load_durable(self) -> tuple[str, list[DurableMemory]]:
        """读取全局摘要与持久记忆。

        Returns:
            ``(summary, memories)`` 元组；存储不存在时返回空值。
        """
        if not self.durable_json.is_file():
            return "", []
        data = self._read_json_recover(
            self.durable_json, {"summary": "", "memories": []}
        )
        memories = data.get("memories", [])
        if not isinstance(memories, list):
            memories = []
        return (
            str(data.get("summary", "")),
            [
                DurableMemory.from_dict(item)
                for item in memories
                if isinstance(item, dict)
            ],
        )

    def save_durable(self, summary: str, memories: list[DurableMemory]) -> None:
        """原子保存整合结果并刷新 Markdown 可读视图。"""
        with self._locked():
            self._write_json(
                self.durable_json,
                {
                    "summary": summary,
                    "memories": [item.to_dict() for item in memories],
                    "updated_at": time.time(),
                },
            )
            self._write_text(self.root / "summary.md", _summary_markdown(summary))
            self._write_text(self.root / "durable.md", _durable_markdown(memories))

    def save_raw(self, raw: RawMemory) -> None:
        """保存单会话提取物、证据和近期输入视图。"""
        session_id = _safe_session_id(raw.session_id)
        with self._locked():
            self._write_json(self.raw_dir / f"{session_id}.json", raw.to_dict())
            self._write_text(
                self.evidence_dir / f"{session_id}.md",
                _evidence_markdown(raw),
            )
            self._refresh_recent_inputs()

    def load_raw(self, limit: int) -> list[RawMemory]:
        """按生成时间倒序读取近期原始记忆。"""
        if not self.raw_dir.exists():
            return []
        records: list[RawMemory] = []
        for path in self.raw_dir.glob("*.json"):
            data = self._read_json_recover(path, None)
            if isinstance(data, dict):
                try:
                    records.append(RawMemory.from_dict(data))
                except (KeyError, TypeError, ValueError):
                    self._quarantine(path)
        records.sort(key=lambda item: item.generated_at, reverse=True)
        return records[: max(limit, 0)]

    def prune_raw(self, limit: int) -> None:
        """删除超过保留上限的最旧原始提取物。

        Args:
            limit: 最多保留的文件数量。
        """
        if not self.raw_dir.exists():
            return
        paths = sorted(
            self.raw_dir.glob("*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for path in paths[max(limit, 0):]:
            path.unlink(missing_ok=True)
            (self.evidence_dir / f"{path.stem}.md").unlink(missing_ok=True)
        self._refresh_recent_inputs()

    def load_state(self) -> dict[str, Any]:
        """读取后台处理状态。"""
        if not self.state_file.is_file():
            return {"processed_sessions": {}}
        data = self._read_json_recover(
            self.state_file, {"processed_sessions": {}}
        )
        return data if isinstance(data, dict) else {"processed_sessions": {}}

    def mark_processed(self, session_id: str, source_updated_at: float) -> None:
        """记录某个会话版本已经完成提取。"""
        with self._locked():
            state = self.load_state()
            processed = state.setdefault("processed_sessions", {})
            processed[session_id] = {
                "source_updated_at": source_updated_at,
                "processed_at": time.time(),
            }
            state["consolidation_pending"] = True
            self._write_json(self.state_file, state)

    def consolidation_pending(self) -> bool:
        """返回是否存在尚未成功整合的原始记忆。"""
        return bool(self.load_state().get("consolidation_pending", False))

    def mark_consolidated(self) -> None:
        """仅在持久记忆成功提交后清除整合待办。"""
        with self._locked():
            state = self.load_state()
            state["consolidation_pending"] = False
            state["consolidated_at"] = time.time()
            self._write_json(self.state_file, state)

    def mark_used(self, memory_ids: list[str], now: float) -> None:
        """更新实际注入过的记忆的最后使用时间。"""
        if not memory_ids:
            return
        with self._locked():
            summary, memories = self.load_durable()
            selected = set(memory_ids)
            changed = False
            for memory in memories:
                if memory.id in selected:
                    memory.last_used_at = now
                    changed = True
            if changed:
                self.save_durable(summary, memories)

    def _refresh_recent_inputs(self) -> None:
        """从近期原始记忆重建可读的用户输入文件。"""
        rows: list[str] = ["# Recent inputs", ""]
        for raw in self.load_raw(64):
            for value in raw.recent_inputs:
                rows.append(f"- `{raw.session_id}`: {value}")
        self._write_text(self.root / "recent_inputs.md", "\n".join(rows).rstrip() + "\n")

    def _write_json(self, path: Path, value: Any) -> None:
        """通过同目录临时文件原子写入 JSON。"""
        self._write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    @staticmethod
    def _write_text(path: Path, value: str) -> None:
        """通过同目录临时文件原子写入文本。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(value)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _read_json_recover(self, path: Path, default: Any) -> Any:
        """读取 JSON；损坏时保留隔离副本并返回默认值。"""
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
            self._quarantine(path)
            return default

    @staticmethod
    def _quarantine(path: Path) -> None:
        """把损坏文件移动为可恢复的隔离副本。"""
        if not path.exists():
            return
        target = path.with_name(f"{path.name}.corrupt.{time.time_ns()}")
        try:
            os.replace(path, target)
        except OSError:
            return

    @contextmanager
    def _locked(self):
        """提供线程内可重入、进程间互斥的记忆仓库锁。"""
        with self._thread_lock:
            depth = int(getattr(self._lock_state, "depth", 0))
            if depth:
                self._lock_state.depth = depth + 1
                try:
                    yield
                finally:
                    self._lock_state.depth -= 1
                return
            self.root.mkdir(parents=True, exist_ok=True)
            lock_path = self.root / ".memory.lock"
            stream = lock_path.open("a+b")
            try:
                self._acquire_file_lock(stream)
                self._lock_state.depth = 1
                try:
                    yield
                finally:
                    self._lock_state.depth = 0
                    self._release_file_lock(stream)
            finally:
                stream.close()

    @staticmethod
    def _acquire_file_lock(stream) -> None:
        """阻塞获取跨平台单字节文件锁。"""
        if os.name == "nt":
            import msvcrt

            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            return
        import fcntl

        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)

    @staticmethod
    def _release_file_lock(stream) -> None:
        """释放跨平台文件锁。"""
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            return
        import fcntl

        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _safe_session_id(value: str) -> str:
    """校验可安全用作文件名的会话标识。"""
    session_id = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session_id):
        raise ValueError(f"非法会话标识：{session_id!r}")
    return session_id


def _summary_markdown(summary: str) -> str:
    """构造全局摘要 Markdown。"""
    return "# Memory summary\n\n" + (summary.strip() or "暂无持久记忆。") + "\n"


def _durable_markdown(memories: list[DurableMemory]) -> str:
    """构造持久记忆 Markdown。"""
    rows = ["# Durable memories", "", "> 生成状态：请通过记忆控制与后台处理更新。", ""]
    for memory in memories:
        rows.extend([
            f"## {memory.id}",
            "",
            memory.content,
            "",
            f"- category: `{memory.category}`",
            f"- confidence: `{memory.confidence:.2f}`",
            f"- source_sessions: `{', '.join(memory.source_sessions)}`",
            "",
        ])
    return "\n".join(rows).rstrip() + "\n"


def _evidence_markdown(raw: RawMemory) -> str:
    """构造单会话证据 Markdown。"""
    rows = [f"# Evidence for {raw.session_id}", "", raw.summary, ""]
    for memory in raw.memories:
        rows.extend([f"## {memory.id}", "", memory.content, ""])
        for evidence in memory.evidence:
            rows.append(f"- {evidence.excerpt}")
        rows.append("")
    return "\n".join(rows).rstrip() + "\n"
