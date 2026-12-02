"""Responses 历史规范化。

Codex 在把 rollout 重新送给模型前会修复被中断的工具调用，并移除
没有对应调用的孤立输出。这里保留同样的不变量，避免恢复、压缩或取消后
产生服务端无法接受的历史。
"""

from __future__ import annotations

from collections import defaultdict, deque
from copy import deepcopy
from typing import Any, Iterable


_UNKNOWN_TOOL_OUTPUT = (
    '{"ok":false,"error_code":"TOOL_OUTCOME_UNKNOWN",'
    '"error":"上次运行在工具结果持久化前中断；外部副作用可能已发生。'
    '重试写操作前必须先检查当前状态。"}'
)


def normalize_history(items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """返回工具调用关系完整的历史副本。

    规则与 Codex ``context_manager::normalize`` 的核心语义一致：

    * 缺失结果的函数调用后插入稳定的 ``TOOL_OUTCOME_UNKNOWN`` 结果；
    * 没有对应调用的函数结果从模型输入中移除；
    * 已存在但位置滞后的结果移动到对应调用批次之后；
    * 位置排在调用之前的结果同样保留并配对，不因为顺序异常而丢弃；
    * 不修改持久化的原始历史，规范化结果仅用于模型请求。

    Codex 的 Responses 历史只要求调用与结果成对。项目还支持更严格的
    Chat Completions 协议，因此这里把并行调用批次整理成
    ``call...call, output...output``，防止用户消息或恢复事件夹在二者之间。
    """
    source = deepcopy(list(items))
    outputs_by_call: dict[str, deque[tuple[int, dict[str, Any]]]] = defaultdict(deque)
    for index, item in enumerate(source):
        if item.get("type") != "function_call_output":
            continue
        call_id = str(item.get("call_id") or "")
        if call_id:
            outputs_by_call[call_id].append((index, item))

    consumed_outputs: set[int] = set()
    normalized: list[dict[str, Any]] = []
    index = 0
    while index < len(source):
        item = source[index]
        item_type = item.get("type")
        if item_type == "function_call_output":
            # 匹配结果已在对应调用后写入；其余结果属于孤立或重复输出。
            index += 1
            continue
        if item_type != "function_call":
            normalized.append(item)
            index += 1
            continue

        calls: list[tuple[int, dict[str, Any], str]] = []
        while index < len(source) and source[index].get("type") == "function_call":
            call = source[index]
            call_id = str(call.get("call_id") or call.get("id") or "")
            if not call_id:
                # Responses 类型正常情况下总有 call_id；为损坏的旧记录生成
                # 稳定的提示层标识，避免向 Chat Completions 发送空 ID。
                call_id = f"pyharness_recovered_call_{index}"
            call["call_id"] = call_id
            calls.append((index, call, call_id))
            normalized.append(call)
            index += 1

        for call_index, _call, call_id in calls:
            candidates = outputs_by_call.get(call_id)
            output: dict[str, Any] | None = None
            if candidates is not None:
                # 每个结果只能被消费一次，同一 call_id 的候选按出现顺序配对。
                # 这里不再按"结果位置是否晚于调用位置"筛选：位置靠前的结果
                # 同样属于该调用（例如恢复事件把结果重排到了调用之前），
                # 丢掉它会让模型看到伪造的 TOOL_OUTCOME_UNKNOWN，从而重试
                # 一个其实已经成功的写操作。
                pending = len(candidates)
                while pending > 0:
                    pending -= 1
                    output_index, candidate = candidates.popleft()
                    if output_index in consumed_outputs:
                        continue
                    consumed_outputs.add(output_index)
                    output = candidate
                    break
            if output is None:
                output = {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": _UNKNOWN_TOOL_OUTPUT,
                }
            normalized.append(output)
    return normalized
