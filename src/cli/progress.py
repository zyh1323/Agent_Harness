"""在交互式终端中显示单行回合进度。"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
import re
from shutil import get_terminal_size
import sys
from time import perf_counter
from unicodedata import east_asian_width

from src.agent.events import AgentEvent


_TOOL_ACTIONS = {
    "apply_patch": "写入或修改文件",
    "ask_user": "向用户提问",
    "git": "检查 Git 状态或历史",
    "read_file": "读取文件",
    "search": "搜索工作区",
    "send_agent": "向子 Agent 发送消息",
    "session_event_read": "读取历史对话记录",
    "session_event_search": "搜索历史对话记录",
    "session_search": "搜索历史会话",
    "shell": "运行命令",
    "spawn_agent": "分派任务给子 Agent",
    "update_plan": "更新任务计划",
    "view_image": "查看图片",
    "wait_agent": "等待子 Agent 返回结果",
}
_OPENING_BUFFER_LIMIT = 320
_OPENING_PARAGRAPH_BREAK = re.compile(r"\r?\n[ \t]*\r?\n")
_OPENING_SENTENCE_END = re.compile(r"[。！？]|[.!?](?=\s|$)")
_OPENING_CODE_BLOCK = re.compile(
    r"^[ \t]*(?:```|~~~|\*\*\* (?:Begin Patch|Add File:|Update File:|Delete File:)|"
    r"diff --git\b|<!DOCTYPE\b|</?[a-z][\w:-]*(?:[ \t>/]))",
    re.IGNORECASE | re.MULTILINE,
)
_PLAIN_TOOL_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")


class ConsoleProgress:
    """显示一次开场说明、实时阶段和可回看的步骤耗时。"""

    def __init__(self) -> None:
        self._session_id: str | None = None
        self._started: float | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._phase = "准备任务"
        self._step: int | None = None
        self._model_started_at: float | None = None
        self._opening_closed = False
        self._opening_source: str | None = None
        self._opening_buffer = ""
        self._opening_candidate = ""
        self._model_has_tool_call = False
        self._active_tools: dict[str, str] = {}
        self._tool_actions: Counter[str] = Counter()
        self._tools_started_at: float | None = None
        self._tools_finished_at: float | None = None
        self._tool_failures = 0
        self._tool_interruptions = 0
        self._paused = 0
        self._drawn_width = 0

    @contextmanager
    def track(self, session_id: str, started: float) -> Iterator[None]:
        """在回合期间刷新，退出时取消定时器并清除状态行。"""
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            yield
            return
        self._session_id = session_id
        self._started = started
        self._phase = "准备任务"
        self._step = None
        self._model_started_at = None
        self._opening_closed = False
        self._reset_opening_buffer()
        try:
            self._tick()
            yield
        finally:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._session_id = None
            self._started = None
            self._clear()
            self._finish_tool_batch()

    @contextmanager
    def suspend(self) -> Iterator[None]:
        """给终端输入或独立提示让出状态行。"""
        self._paused += 1
        try:
            self._clear()
            yield
        finally:
            self._paused -= 1

    async def observe(self, event: AgentEvent) -> None:
        """只根据根会话的事件显示开场、工作阶段和累计动作。"""
        if event.session_id != self._session_id:
            return
        if event.type == "model.started":
            step = event.data.get("step")
            self._step = step if isinstance(step, int) else None
            self._model_started_at = perf_counter()
            self._reset_opening_buffer()
            self._set_phase("等待模型首段输出")
        elif event.type == "model.retrying":
            self._reset_opening_buffer()
            self._set_phase("重试模型请求")
        elif event.type == "item.reasoning.delta":
            if self._phase in {"等待模型首段输出", "重试模型请求"}:
                self._set_phase("模型正在分析任务")
            self._append_opening_delta("reasoning", event.data.get("delta"))
        elif event.type == "item.agent_message.delta":
            self._append_opening_delta("content", event.data.get("delta"))
            if self._phase != "模型正在准备工具调用":
                self._set_phase("模型正在生成内容")
        elif event.type == "model.tool_call.started":
            self._prepare_tool_call(event.data.get("name"))
        elif event.type in {"item.started", "item.completed"}:
            item = event.data.get("item")
            if isinstance(item, dict):
                if event.type == "item.started" and item.get("type") == "function_call":
                    self._prepare_tool_call(item.get("name"))
                elif event.type == "item.completed":
                    self._capture_opening(item)
        elif event.type == "model.completed":
            has_tools = bool(event.data.get("tool_call_count"))
            if self._opening_source == "reasoning" or has_tools or event.data.get("end_turn") is False:
                self._show_opening(self._opening_candidate or self._opening_buffer)
            if has_tools:
                if self._model_started_at is not None:
                    elapsed = perf_counter() - self._model_started_at
                    stage = f"第 {self._step} 步模型响应" if self._step is not None else "模型响应"
                    self._write_line(f"[Work] {stage} | 用时 {elapsed:.1f}s")
                self._set_phase("处理工具调用")
            else:
                self._set_phase("整理本轮结果")
        elif event.type == "tool.started":
            self._start_tool(event.data.get("call_id"), event.data.get("name"))
        elif event.type in {"tool.completed", "tool.aborted"}:
            self._finish_tool(event)
        elif event.type == "step.completed":
            self._finish_tool_batch()
            self._set_phase("整理本轮结果")

    def _set_phase(self, phase: str) -> None:
        if self._phase != phase:
            self._phase = phase
            self._draw()

    def _reset_opening_buffer(self) -> None:
        self._opening_source = None
        self._opening_buffer = ""
        self._opening_candidate = ""
        self._model_has_tool_call = False

    def _append_opening_delta(self, source: str, delta: object) -> None:
        """保留最先返回文字的通道，并尽早显示首句分析。"""
        if self._opening_closed or not isinstance(delta, str):
            return
        first_delta = self._opening_source is None
        if first_delta:
            if not delta.strip():
                return
            self._opening_source = source
        if source != self._opening_source:
            return
        remaining = _OPENING_BUFFER_LIMIT + 1 - len(self._opening_buffer)
        self._opening_buffer += delta[:remaining]
        if source == "reasoning":
            if first_delta:
                self._draw()
            sentence = _OPENING_SENTENCE_END.search(self._opening_buffer)
            if sentence is not None:
                self._show_opening(self._opening_buffer[:sentence.end()])
            elif (
                _OPENING_PARAGRAPH_BREAK.search(self._opening_buffer)
                or len(self._opening_buffer) > _OPENING_BUFFER_LIMIT
            ):
                self._show_opening(self._opening_buffer)
        elif self._model_has_tool_call and _OPENING_PARAGRAPH_BREAK.search(self._opening_buffer):
            self._show_opening(self._opening_buffer)

    def _prepare_tool_call(self, name: object) -> None:
        """显示已有首段，纯工具响应只展示模型给出的工具动作。"""
        self._model_has_tool_call = True
        if self._opening_source == "reasoning":
            self._show_opening(self._opening_buffer)
        elif self._opening_candidate or _OPENING_PARAGRAPH_BREAK.search(self._opening_buffer):
            self._show_opening(self._opening_candidate or self._opening_buffer)
        elif self._opening_source is None and isinstance(name, str) and name:
            self._show_first_tool(name)
        self._set_phase("模型正在准备工具调用")

    def _capture_opening(self, item: dict[str, object]) -> None:
        """原生 commentary 可直接显示，普通助手文本先等工具信号确认。"""
        if self._opening_closed or item.get("type") != "message" or item.get("role") != "assistant":
            return
        reasoning = item.get("reasoning_content")
        if self._opening_source is None and isinstance(reasoning, str) and reasoning.strip():
            self._opening_source = "reasoning"
            sentence = _OPENING_SENTENCE_END.search(reasoning)
            self._show_opening(reasoning[:sentence.end()] if sentence else reasoning)
            return
        if self._opening_source == "reasoning":
            self._show_opening(self._opening_buffer)
            return
        content = item.get("content")
        if isinstance(content, list):
            content = "".join(
                part["text"]
                for part in content
                if isinstance(part, dict) and part.get("type") == "output_text"
                and isinstance(part.get("text"), str)
            )
        if not isinstance(content, str) or not content.strip():
            return
        self._opening_source = "content"
        if item.get("phase") == "commentary":
            self._show_opening(content)
        elif item.get("phase") != "final_answer" and not self._opening_candidate:
            self._opening_candidate = content.strip()[:_OPENING_BUFFER_LIMIT + 1]
            if self._model_has_tool_call:
                self._show_opening(self._opening_candidate)

    def _show_opening(self, value: str) -> None:
        """提交模型的首句分析或第一段回复。"""
        if self._opening_closed:
            return
        text = self._opening_text(value)
        if not text:
            return
        label = "首段 · 分析" if self._opening_source == "reasoning" else "开场"
        self._commit_opening(f"[{label}] {text}")

    @staticmethod
    def _opening_text(value: str) -> str:
        first_paragraph = _OPENING_PARAGRAPH_BREAK.split(value.strip(), maxsplit=1)[0]
        text = first_paragraph.replace("\r\n", "\n").strip()
        if (
            not text
            or any(not char.isprintable() and char != "\n" for char in text)
            or _OPENING_CODE_BLOCK.search(text)
        ):
            return ""
        if len(text) > _OPENING_BUFFER_LIMIT:
            return text[:_OPENING_BUFFER_LIMIT].rstrip() + "…"
        return text

    def _show_first_tool(self, name: str) -> None:
        if not self._opening_closed and self._opening_source is None:
            self._commit_opening(f"[首段 · 工具] {self._tool_action(name)}")

    def _commit_opening(self, line: str) -> None:
        self._opening_closed = True
        self._reset_opening_buffer()
        self._write_line(line)

    @staticmethod
    def _tool_action(name: str) -> str:
        action = _TOOL_ACTIONS.get(name)
        if action is not None:
            return action
        return f"调用工具 {name}" if _PLAIN_TOOL_NAME.fullmatch(name) else "调用工具"

    def _start_tool(self, call_id: object, name: object) -> None:
        """记录当前工具动作及当前步骤的首个工具开始时间。"""
        if not isinstance(call_id, str) or not isinstance(name, str):
            return
        self._show_first_tool(name)
        action = self._tool_action(name)
        self._active_tools[call_id] = action
        self._tool_actions[action] += 1
        if self._tools_started_at is None:
            self._tools_started_at = perf_counter()
        self._update_tool_phase()

    def _finish_tool(self, event: AgentEvent) -> None:
        call_id = event.data.get("call_id")
        if not isinstance(call_id, str) or self._active_tools.pop(call_id, None) is None:
            return
        self._tools_finished_at = perf_counter()
        if event.type == "tool.aborted":
            self._tool_interruptions += 1
        else:
            result = event.data.get("result")
            if isinstance(result, dict) and result.get("ok") is False:
                self._tool_failures += 1
        self._update_tool_phase()

    def _update_tool_phase(self) -> None:
        """按仍在处理的工具更新状态行。"""
        count = len(self._active_tools)
        if count > 1:
            action = next(iter(self._active_tools.values()))
            self._set_phase(f"{action}等 {count} 个工具调用")
        else:
            self._set_phase(next(iter(self._active_tools.values()), "整理工具结果"))

    def _finish_tool_batch(self) -> None:
        """将同一步的工具动作合并成一行，耗时按整个批次的实际时间计算。"""
        if self._tools_started_at is None:
            return
        finished = self._tools_finished_at if not self._active_tools else None
        elapsed = (finished if finished is not None else perf_counter()) - self._tools_started_at
        actions = "、".join(
            f"{action} ×{count}" if count > 1 else action
            for action, count in self._tool_actions.items()
        )
        status = f" | {self._tool_failures} 项失败" if self._tool_failures else ""
        interruptions = self._tool_interruptions + len(self._active_tools)
        if interruptions:
            status += f" | {interruptions} 项中断"
        self._write_line(f"[Work] {actions} | 用时 {elapsed:.1f}s{status}")
        self._tools_started_at = None
        self._tools_finished_at = None
        self._tool_failures = 0
        self._tool_interruptions = 0
        self._active_tools.clear()
        self._tool_actions.clear()

    def _write_line(self, text: str) -> None:
        self._clear()
        print(text, flush=True)
        self._draw()

    def _tick(self) -> None:
        """更新耗时，并安排下一秒刷新。"""
        if self._started is None:
            return
        self._draw()
        self._timer = asyncio.get_running_loop().call_later(1, self._tick)

    def _draw(self) -> None:
        if self._started is None or self._paused:
            return
        clock = f"[Work] {int(perf_counter() - self._started)}s"
        step = f"第 {self._step} 步 | " if self._step is not None else ""
        detail = self._phase
        if self._opening_source == "reasoning":
            preview = " ".join(self._opening_text(self._opening_buffer).split())
            if preview:
                detail = f"分析：{preview}"
        message = f"{clock} | {step}{detail}"
        columns = max(0, get_terminal_size().columns - 1)
        width = 0
        for index, char in enumerate(message):
            char_width = 2 if east_asian_width(char) in {"W", "F"} else 1
            if width + char_width > columns:
                message = message[:index]
                break
            width += char_width
        # 用回车和空格覆盖短于上一帧的文本，也适用于 Windows 控制台。
        padding = max(0, min(self._drawn_width, columns) - width)
        print(f"\r{message}{' ' * padding}", end="", flush=True)
        self._drawn_width = width

    def _clear(self) -> None:
        """擦除状态行，让后续内容从行首开始。"""
        if self._drawn_width:
            columns = max(0, get_terminal_size().columns - 1)
            width = min(self._drawn_width, columns)
            print(f"\r{' ' * width}\r", end="", flush=True)
            self._drawn_width = 0
