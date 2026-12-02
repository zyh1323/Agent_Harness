"""上下文压缩算法。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class CompactResult:
    """一次历史压缩的结果。"""

    items: list[dict[str, Any]]
    removed_count: int
    summary: str


@dataclass(frozen=True, slots=True)
class ToolResultPrune:
    """一个可用有界预览替换的超大工具结果。"""

    index: int
    item: dict[str, Any]
    characters_before: int
    characters_after: int


def prune_tool_results(
    items: list[dict[str, Any]],
    *,
    threshold_chars: int = 8192,
    head_chars: int = 4096,
    tail_chars: int = 1024,
    eligible_indexes: set[int] | None = None,
) -> list[ToolResultPrune]:
    """确定性剪去超大工具结果中部，同时保留显式缺口标记。

    Args:
        items: 当前模型表层历史。
        threshold_chars: 触发修剪的字符数。
        head_chars: 保留的头部字符数。
        tail_chars: 保留的尾部字符数。
        eligible_indexes: 允许修剪的历史位置；``None`` 表示不限制。调用方用它
            排除尚未被模型消费过的新工具结果。

    Returns:
        按历史位置排列的替换建议；本函数不修改输入。
    """
    if threshold_chars <= 0 or head_chars < 0 or tail_chars < 0:
        raise ValueError("工具结果修剪参数不能为负数")
    if head_chars + tail_chars >= threshold_chars:
        raise ValueError("工具结果保留区必须小于触发阈值")
    pruned: list[ToolResultPrune] = []
    for index, item in enumerate(items):
        if eligible_indexes is not None and index not in eligible_indexes:
            continue
        if item.get("type") != "function_call_output":
            continue
        output = item.get("output", "")
        if not isinstance(output, str) or len(output) <= threshold_chars:
            continue
        omitted = len(output) - head_chars - tail_chars
        marker = f"\n[... 工具结果中部已修剪 {omitted} 个字符 ...]\n"
        replacement_output = (
            output[:head_chars]
            + marker
            + (output[-tail_chars:] if tail_chars else "")
        )
        replacement = dict(item)
        replacement["output"] = replacement_output
        replacement["pyharness_pruned"] = {
            "characters_before": len(output),
            "characters_omitted": omitted,
        }
        pruned.append(
            ToolResultPrune(
                index=index,
                item=replacement,
                characters_before=len(output),
                characters_after=len(replacement_output),
            )
        )
    return pruned


def _item_summary(item: dict[str, Any]) -> str:
    """把单个历史项转换为紧凑、可读的摘要行。"""
    item_type = item.get("type", "message")
    if item_type == "function_call":
        return f"调用工具 {item.get('name')}：{str(item.get('arguments', ''))[:600]}"
    if item_type == "function_call_output":
        return f"工具结果：{str(item.get('output', ''))[:600]}"
    role = item.get("role", "unknown")
    content = item.get("content", "")
    if isinstance(content, list):
        content = " ".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    return f"{role}：{str(content).replace(chr(10), ' ')[:1000]}"


def compact_history(items: list[dict[str, Any]], keep_recent: int = 16) -> CompactResult:
    """压缩旧历史，同时避免留下孤立的工具输出。

    Args:
        items: 当前完整历史。
        keep_recent: 至少保留的最近历史项数量。

    Returns:
        包含摘要和最近上下文的新历史。
    """
    if len(items) <= keep_recent + 1:
        return CompactResult(list(items), 0, "无需压缩")
    cut = max(1, len(items) - keep_recent)
    call_positions: dict[str, int] = {}
    output_positions: dict[str, int] = {}
    for position, item in enumerate(items):
        call_id = str(item.get("call_id") or "")
        if not call_id:
            continue
        if item.get("type") == "function_call":
            call_positions.setdefault(call_id, position)
        elif item.get("type") == "function_call_output":
            output_positions[call_id] = position
    # 一个并行工具批次可能是 call, call, output, output。只要边界切开任何
    # 一对调用/输出，就持续向前移动，直到完整保留整个关联批次。
    changed = True
    while changed:
        changed = False
        for call_id in call_positions.keys() & output_positions.keys():
            first = min(call_positions[call_id], output_positions[call_id])
            last = max(call_positions[call_id], output_positions[call_id])
            if first < cut <= last:
                cut = first
                changed = True
    if cut == 0:
        return CompactResult(list(items), 0, "工具调用边界阻止本次压缩")
    removed = items[:cut]
    summary = "\n".join(f"- {_item_summary(item)}" for item in removed)
    summary = summary[-12_000:] or "较早上下文没有可提取的文本内容。"
    summary_item = {
        "role": "user",
        "content": (
            "<conversation_summary>\n"
            "以下内容是 harness 对较早上下文的压缩摘要，请作为既有事实继续工作：\n"
            f"{summary}\n"
            "</conversation_summary>"
        ),
    }
    return CompactResult([summary_item, *items[cut:]], len(removed), summary)
