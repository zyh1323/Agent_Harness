"""模型请求与响应的领域对象。

这一层不依赖 OpenAI SDK，Agent 循环因此可以使用假模型进行离线测试。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """一次或多次模型采样的 token 用量。"""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        """合并两次 token 用量。

        Args:
            other: 要累加的 token 用量。

        Returns:
            合并后的新对象。
        """
        return TokenUsage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.total_tokens + other.total_tokens,
        )


@dataclass(frozen=True, slots=True)
class ToolCall:
    """模型产生的一次函数工具调用。"""

    call_id: str
    name: str
    arguments: dict[str, Any]
    parse_error: str | None = None


@dataclass(frozen=True, slots=True)
class ModelRequest:
    """发送给模型后端的标准化请求。"""

    model: str
    instructions: str
    history: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    parallel_tool_calls: bool = True


@dataclass(frozen=True, slots=True)
class ModelResponse:
    """模型后端返回的标准化结果。"""

    items: list[dict[str, Any]]
    output_text: str = ""
    response_id: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    end_turn: bool | None = None

    @property
    def tool_calls(self) -> list[ToolCall]:
        """解析响应中的所有函数调用。

        Returns:
            按模型输出顺序排列的工具调用。

        非法 JSON 不会中断整个回合，而会保存在 ``parse_error`` 中交给
        工具层形成可恢复的错误结果。
        """
        calls: list[ToolCall] = []
        for index, item in enumerate(self.items):
            if item.get("type") != "function_call":
                continue
            raw_arguments = item.get("arguments", "{}")
            parse_error: str | None = None
            try:
                arguments = (
                    raw_arguments
                    if isinstance(raw_arguments, dict)
                    else json.loads(raw_arguments or "{}")
                )
                if not isinstance(arguments, dict):
                    raise ValueError("工具参数必须是 JSON 对象")
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                arguments = {}
                parse_error = f"{type(exc).__name__}: {exc}"
            name = str(item.get("name", ""))
            if not name:
                parse_error = parse_error or "工具名称为空"
            calls.append(
                ToolCall(
                    call_id=str(
                        item.get("call_id") or item.get("id") or f"call_{index}"
                    ),
                    name=name,
                    arguments=arguments,
                    parse_error=parse_error,
                )
            )
        return calls

    @property
    def commentary_only(self) -> bool:
        """判断响应是否只有应继续执行的 commentary 消息。"""
        messages = [
            item
            for item in self.items
            if item.get("type") == "message" and item.get("role") == "assistant"
        ]
        return bool(messages) and all(
            item.get("phase") == "commentary" for item in messages
        )


def assistant_message(
    text: str, phase: str | None = None
) -> dict[str, Any]:
    """构造 Responses API 兼容的助手消息。

    Args:
        text: 助手文本。

    Returns:
        可直接写入历史记录的消息字典。
    """
    item = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }
    if phase is not None:
        item["phase"] = phase
    return item


def function_call(name: str, arguments: dict[str, Any], call_id: str) -> dict[str, Any]:
    """构造测试用的函数调用响应项。

    Args:
        name: 工具名称。
        arguments: 工具参数。
        call_id: 调用唯一标识。

    Returns:
        Responses API 兼容的函数调用字典。
    """
    return {
        "type": "function_call",
        "name": name,
        "call_id": call_id,
        "arguments": json.dumps(arguments, ensure_ascii=False),
    }
