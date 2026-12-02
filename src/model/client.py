"""模型客户端抽象及 OpenAI 兼容协议适配器。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
import os
from pathlib import Path
from typing import Any, Protocol

from dotenv import dotenv_values

from src.configuration import PROJECT_ROOT
from src.model.images import contains_image_input
from src.model.responses import ModelRequest, ModelResponse, TokenUsage


class VisionUnsupportedError(RuntimeError):
    """模型端点拒绝了格式正确的图片输入。"""

    def __init__(self, model: str) -> None:
        super().__init__(f"当前模型 {model} 暂不支持视觉理解")
        self.model = model


@dataclass(frozen=True, slots=True)
class ModelSettings:
    """从环境变量加载的 OpenAI 兼容接口配置。"""

    api_key: str
    model: str
    base_url: str | None = None
    api_mode: str = "chat_completions"
    vision_mode: str = "auto"
    vision_models: tuple[str, ...] = ()
    text_only_models: tuple[str, ...] = ()

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "ModelSettings":
        """读取 OpenAI 兼容接口的环境变量。

        环境变量优先于 ``.env`` 文件。标准变量名为
        ``OPENAI_API_KEY``、``OPENAI_BASE_URL`` 和 ``OPENAI_MODEL``；同时兼容
        项目早期使用的 ``OPENAI_APIKEY`` 与 ``OPENAI_URL``。

        Args:
            env_file: 可选的 ``.env`` 文件路径。

        Returns:
            规范化后的模型配置。

        Raises:
            ValueError: 找不到 API Key 时抛出。
        """
        file_values = read_env_file(env_file) if env_file else {}

        def value(name: str) -> str | None:
            """按进程环境优先级读取单个配置值。"""
            return os.getenv(name) or file_values.get(name)

        api_key = value("OPENAI_API_KEY") or value("OPENAI_APIKEY")
        if not api_key:
            raise ValueError("未找到 OPENAI_API_KEY（兼容名称：OPENAI_APIKEY）")
        api_mode = value("PYHARNESS_API_MODE") or "chat_completions"
        if api_mode not in {"responses", "chat_completions"}:
            raise ValueError(
                "PYHARNESS_API_MODE 只能是 responses 或 chat_completions"
            )
        vision_mode = value("PYHARNESS_VISION") or "auto"
        if vision_mode not in {"auto", "on", "off"}:
            raise ValueError("PYHARNESS_VISION 只能是 auto、on 或 off")
        return cls(
            api_key=api_key,
            model=value("OPENAI_MODEL") or "",
            base_url=_normalize_base_url(
                value("OPENAI_BASE_URL") or value("OPENAI_URL")
            ),
            api_mode=api_mode,
            vision_mode=vision_mode,
            vision_models=_split_patterns(value("PYHARNESS_VISION_MODELS")),
            text_only_models=_split_patterns(value("PYHARNESS_TEXT_ONLY_MODELS")),
        )


def read_env_file(path: Path) -> dict[str, str]:
    """通过 ``python-dotenv`` 读取配置且不修改进程环境变量。

    Args:
        path: dotenv 文件路径。

    Returns:
        环境变量名称和值；无值条目会被忽略。
    """
    return {
        name: value
        for name, value in dotenv_values(
            path,
            encoding="utf-8-sig",
            interpolate=False,
        ).items()
        if value is not None
    }


def find_env_file(workspace: Path, explicit: Path | None = None) -> Path | None:
    """按稳定优先级查找模型配置文件。

    Args:
        workspace: 当前 Agent 工作区。
        explicit: 用户显式指定的路径。

    Returns:
        第一个存在的 dotenv 文件；优先使用项目根目录中的 harness 配置，
        因而切换 Agent 工作区不会丢失模型连接信息。
    """
    candidates = [
        explicit,
        PROJECT_ROOT / ".env",
        workspace / ".env",
    ]
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate is None:
            continue
        path = candidate.expanduser().resolve()
        if path in seen:
            continue
        seen.add(path)
        if path.is_file():
            return path
    return None


def _normalize_base_url(url: str | None) -> str | None:
    """把完整接口地址规整为 SDK 所需的 API 根地址。"""
    if not url:
        return None
    normalized = url.rstrip("/")
    for suffix in ("/chat/completions", "/responses"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
    return normalized


def _split_patterns(value: str | None) -> tuple[str, ...]:
    """解析逗号分隔的模型能力匹配模式。"""
    return tuple(
        item.strip().casefold()
        for item in (value or "").split(",")
        if item.strip()
    )


class ModelClient(Protocol):
    """Agent 循环依赖的最小模型客户端协议。"""

    async def stream(self, request: ModelRequest) -> AsyncIterator[dict[str, Any]]:
        """以统一事件格式流式返回模型结果。

        Args:
            request: 标准化模型请求。

        Yields:
            包含 ``type`` 字段的模型事件。
        """
        ...


class OpenAIModelClient:
    """使用官方异步 SDK 调用 Responses 或兼容 Chat Completions API。"""

    def __init__(
        self,
        client: Any | None = None,
        settings: ModelSettings | None = None,
    ) -> None:
        """初始化客户端。

        Args:
            client: 可选的 ``AsyncOpenAI`` 实例，主要用于依赖注入。
            settings: API Key、模型、根地址和 API 模式。

        Raises:
            RuntimeError: 未安装 ``openai`` 包时抛出。
        """
        self.settings = settings
        self._vision_support: dict[str, bool] = {}
        if client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:
                raise RuntimeError("请先安装 OpenAI SDK：pip install openai") from exc
            settings = settings or ModelSettings.from_env()
            client = AsyncOpenAI(api_key=settings.api_key, base_url=settings.base_url)
            self.settings = settings
        self._client = client

    async def list_models(self) -> list[str]:
        """从当前 OpenAI 兼容接口加载可用模型标识。

        Returns:
            去重并按名称排序的非空模型标识列表。

        Raises:
            RuntimeError: 接口没有返回任何有效模型时抛出。
        """
        model_ids: set[str] = set()
        try:
            page = await self._client.models.list()
            page_count = 0
            while page is not None:
                page_count += 1
                if page_count > 100:
                    raise RuntimeError("模型列表分页超过 100 页，已停止加载")
                for item in getattr(page, "data", ()) or ():
                    model_id = str(getattr(item, "id", "")).strip()
                    if model_id:
                        model_ids.add(model_id)
                        declared = self._declared_vision_support(item)
                        if declared is not None:
                            self._vision_support[model_id.casefold()] = declared
                has_next_page = getattr(page, "has_next_page", None)
                if not callable(has_next_page) or not has_next_page():
                    break
                get_next_page = getattr(page, "get_next_page", None)
                if not callable(get_next_page):
                    break
                page = await get_next_page()
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"加载模型列表失败：{type(exc).__name__}: {exc}") from exc
        if not model_ids:
            raise RuntimeError("当前接口没有返回任何可用模型")
        return sorted(model_ids, key=str.casefold)

    def supports_vision(self, model: str, mode: str | None = None) -> bool | None:
        """返回当前已知的视觉能力；未知时返回 ``None`` 并允许一次探测。"""
        effective_mode = mode or (
            self.settings.vision_mode if self.settings is not None else "auto"
        )
        if effective_mode == "on":
            return True
        if effective_mode == "off":
            return False
        normalized = model.strip().casefold()
        configured = self.settings if self.settings is not None else None
        if configured is not None:
            if any(fnmatchcase(normalized, pattern) for pattern in configured.vision_models):
                return True
            if any(
                fnmatchcase(normalized, pattern)
                for pattern in configured.text_only_models
            ):
                return False
        if normalized in self._vision_support:
            return self._vision_support[normalized]
        if (
            "vision" in normalized
            or "multimodal" in normalized
            or any(part == "vl" for part in normalized.replace("_", "-").split("-"))
            or normalized.startswith(
                ("gpt-4o", "gpt-4.1", "gpt-5", "gpt-6", "o1", "o3", "o4")
            )
        ):
            return True
        return None

    def mark_vision_unsupported(self, model: str) -> None:
        """缓存一次服务端明确拒绝，避免同一进程反复发送图片。"""
        self._vision_support[model.strip().casefold()] = False

    @staticmethod
    def _declared_vision_support(item: Any) -> bool | None:
        """从兼容模型目录的常见扩展字段提取视觉能力。"""
        raw = (
            item.model_dump(exclude_none=True)
            if hasattr(item, "model_dump")
            else getattr(item, "__dict__", {})
        )
        if not isinstance(raw, dict):
            return None
        direct = raw.get("supports_vision")
        if isinstance(direct, bool):
            return direct
        capabilities = raw.get("capabilities")
        if isinstance(capabilities, dict):
            for key in ("vision", "image_input", "supports_vision"):
                value = capabilities.get(key)
                if isinstance(value, bool):
                    return value
        modalities = raw.get("input_modalities", raw.get("modalities"))
        if isinstance(modalities, (list, tuple, set)):
            normalized = {str(value).casefold() for value in modalities}
            return bool(normalized & {"image", "vision"})
        return None

    async def stream(self, request: ModelRequest) -> AsyncIterator[dict[str, Any]]:
        """将 SDK 流事件转换成 harness 内部事件。

        Args:
            request: 标准化模型请求。

        Yields:
            ``delta``、``item`` 或 ``completed`` 事件。
        """
        api_mode = self.settings.api_mode if self.settings else "responses"
        try:
            if api_mode == "responses":
                async for event in self._stream_responses(request):
                    yield event
                return
            if api_mode == "chat_completions":
                async for event in self._stream_chat_completions(request):
                    yield event
                return
            raise ValueError(f"不支持的 API 模式：{api_mode}")
        except VisionUnsupportedError:
            raise
        except Exception as exc:
            # Provider 也可能在流已经建立后才用 response.failed 或中途异常
            # 拒绝图片；统一归一化后，上层才能安全降级为纯文本重试。
            self._raise_if_vision_rejected(request, exc)
            raise

    async def _stream_responses(
        self, request: ModelRequest
    ) -> AsyncIterator[dict[str, Any]]:
        """调用 Responses API 并标准化事件。"""
        try:
            stream = await self._client.responses.create(
                model=request.model,
                instructions=request.instructions,
                input=request.history,
                tools=request.tools,
                parallel_tool_calls=request.parallel_tool_calls,
                stream=True,
            )
        except Exception as exc:
            self._raise_if_vision_rejected(request, exc)
            raise
        async for event in stream:
            event_type = getattr(event, "type", "")
            if event_type in {
                "response.output_text.delta",
                "response.reasoning_text.delta",
                "response.reasoning_summary_text.delta",
            }:
                yield {
                    "type": "delta",
                    "kind": event_type,
                    "delta": getattr(event, "delta", ""),
                }
            elif event_type == "response.output_item.added":
                item = event.item
                if hasattr(item, "model_dump"):
                    item = item.model_dump(exclude_none=True)
                yield {"type": "item.started", "item": item}
            elif event_type == "response.output_item.done":
                item = event.item
                if hasattr(item, "model_dump"):
                    item = item.model_dump(exclude_none=True)
                yield {"type": "item.completed", "item": item}
            elif event_type == "response.completed":
                response = event.response
                usage = getattr(response, "usage", None)
                yield {
                    "type": "completed",
                    "response_id": getattr(response, "id", None),
                    "end_turn": getattr(response, "end_turn", None),
                    "usage": {
                        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
                        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
                        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                    },
                }
            elif event_type == "response.incomplete":
                response = event.response
                usage = getattr(response, "usage", None)
                yield {
                    "type": "completed",
                    "response_id": getattr(response, "id", None),
                    "end_turn": False,
                    "usage": {
                        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
                        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
                        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                    },
                }
            elif event_type in {"response.failed", "error"}:
                raise RuntimeError(str(getattr(event, "error", event)))

    async def _stream_chat_completions(
        self, request: ModelRequest
    ) -> AsyncIterator[dict[str, Any]]:
        """调用 OpenAI 兼容 Chat Completions API 并标准化事件。"""
        messages = responses_history_to_chat(request.history, request.instructions)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": schema["name"],
                    "description": schema.get("description", ""),
                    "parameters": schema["parameters"],
                },
            }
            for schema in request.tools
        ]
        options: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            options["tools"] = tools
            options["parallel_tool_calls"] = request.parallel_tool_calls
        try:
            stream = await self._client.chat.completions.create(**options)
        except Exception as exc:
            self._raise_if_vision_rejected(request, exc)
            raise
        tool_calls: dict[int, dict[str, str]] = {}
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage = TokenUsage()
        response_id: str | None = None
        finish_reason: str | None = None
        async for chunk in stream:
            response_id = response_id or getattr(chunk, "id", None)
            raw_usage = getattr(chunk, "usage", None)
            if raw_usage is not None:
                usage = TokenUsage(
                    int(getattr(raw_usage, "prompt_tokens", 0) or 0),
                    int(getattr(raw_usage, "completion_tokens", 0) or 0),
                    int(getattr(raw_usage, "total_tokens", 0) or 0),
                )
            choices = getattr(chunk, "choices", []) or []
            if not choices:
                continue
            finish_reason = getattr(choices[0], "finish_reason", None) or finish_reason
            delta = choices[0].delta
            content = getattr(delta, "content", None)
            if content:
                content_parts.append(content)
                yield {"type": "delta", "kind": "response.output_text.delta", "delta": content}
            reasoning = (
                getattr(delta, "reasoning_content", None)
                or getattr(delta, "reasoning", None)
                or getattr(delta, "thinking_content", None)
            )
            if reasoning:
                reasoning_text = str(reasoning)
                reasoning_parts.append(reasoning_text)
                yield {
                    "type": "delta",
                    "kind": "response.reasoning_text.delta",
                    "delta": reasoning_text,
                }
            partial_calls = getattr(delta, "tool_calls", None) or []
            if partial_calls and not tool_calls:
                first_function = getattr(partial_calls[0], "function", None)
                yield {"type": "tool_call.started", "name": getattr(first_function, "name", None)}
            for partial in partial_calls:
                index = int(getattr(partial, "index", 0) or 0)
                current = tool_calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                partial_id = getattr(partial, "id", None) or ""
                if partial_id and not current["id"]:
                    current["id"] = partial_id
                function = getattr(partial, "function", None)
                if function is not None:
                    partial_name = getattr(function, "name", None) or ""
                    if partial_name and not current["name"]:
                        current["name"] = partial_name
                    current["arguments"] += getattr(function, "arguments", None) or ""
        if content_parts or reasoning_parts:
            message_item = {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "".join(content_parts)}],
                "reasoning_content": "".join(reasoning_parts),
            }
            yield {"type": "item.started", "item": message_item}
            yield {"type": "item.completed", "item": message_item}
        for call in tool_calls.values():
            call_item = {
                    "type": "function_call",
                    "call_id": call["id"],
                    "name": call["name"],
                    "arguments": call["arguments"] or "{}",
            }
            yield {"type": "item.started", "item": call_item}
            yield {"type": "item.completed", "item": call_item}
        yield {
            "type": "completed",
            "response_id": response_id,
            "end_turn": False if finish_reason == "length" else None,
            "usage": {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "total_tokens": usage.total_tokens,
            },
        }

    def _raise_if_vision_rejected(
        self,
        request: ModelRequest,
        error: Exception,
    ) -> None:
        """把图片请求的客户端错误规范化为稳定能力错误。"""
        if not contains_image_input(request.history):
            return
        status = getattr(error, "status_code", None)
        text = str(error).casefold()
        image_terms = (
            "image",
            "vision",
            "multimodal",
            "input_image",
            "image_url",
        )
        if status in {400, 404, 415, 422} or any(term in text for term in image_terms):
            self.mark_vision_unsupported(request.model)
            raise VisionUnsupportedError(request.model) from error

    async def close(self) -> None:
        """关闭 SDK 持有的连接池。"""
        close = getattr(self._client, "close", None)
        if close is not None:
            result = close()
            if hasattr(result, "__await__"):
                await result


def responses_history_to_chat(
    history: list[dict[str, Any]], instructions: str
) -> list[dict[str, Any]]:
    """把 Responses 风格历史转换成 Chat Completions 消息。

    Args:
        history: 模型可见的 Responses 输入项。
        instructions: 系统指令。

    Returns:
        OpenAI 兼容 Chat Completions 消息列表。
    """
    messages: list[dict[str, Any]] = []
    if instructions:
        messages.append({"role": "system", "content": instructions})
    pending_calls: list[dict[str, Any]] = []
    pending_assistant: dict[str, Any] | None = None

    def flush_calls() -> None:
        """把 assistant 内容、推理和连续函数调用合并成一条消息。"""
        nonlocal pending_assistant
        if pending_assistant is None and not pending_calls:
            return
        assistant = dict(pending_assistant or {"role": "assistant", "content": ""})
        if pending_calls:
            assistant["tool_calls"] = list(pending_calls)
        messages.append(assistant)
        pending_assistant = None
        pending_calls.clear()

    for item in history:
        item_type = item.get("type", "message")
        if item_type == "function_call":
            pending_calls.append({
                "id": item.get("call_id") or item.get("id"),
                "type": "function",
                "function": {
                    "name": item.get("name", ""),
                    "arguments": item.get("arguments", "{}"),
                },
            })
            continue
        if item_type == "function_call_output":
            flush_calls()
            messages.append({
                "role": "tool",
                "tool_call_id": item.get("call_id", ""),
                "content": str(item.get("output", "")),
            })
            continue
        role = item.get("role")
        if role not in {"user", "assistant", "developer", "system"}:
            continue
        content = _responses_content_to_chat(item.get("content", ""), role)
        if role == "assistant":
            flush_calls()
            pending_assistant = {"role": "assistant", "content": content}
            reasoning_content = item.get("reasoning_content")
            if reasoning_content is not None:
                pending_assistant["reasoning_content"] = str(reasoning_content)
            continue
        flush_calls()
        messages.append({
            "role": "system" if role == "developer" else role,
            "content": content,
        })
    flush_calls()
    return messages


def _responses_content_to_chat(content: Any, role: str) -> Any:
    """保留用户图片内容，并把 Responses 内容块转换为 Chat 格式。"""
    if not isinstance(content, list):
        return str(content)
    converted: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type in {"input_text", "output_text", "text"}:
            converted.append({"type": "text", "text": str(part.get("text", ""))})
        elif part_type == "input_image" and role == "user":
            image_url: dict[str, Any] = {"url": str(part.get("image_url", ""))}
            detail = part.get("detail")
            if detail is not None:
                image_url["detail"] = str(detail)
            converted.append({"type": "image_url", "image_url": image_url})
    if role != "user" or not any(
        part.get("type") == "image_url" for part in converted
    ):
        return "".join(str(part.get("text", "")) for part in converted)
    return converted


class FakeModelClient:
    """供单元测试使用的确定性模型客户端。"""

    def __init__(self, responses: Iterable[ModelResponse], delay: float = 0.0) -> None:
        """初始化假客户端。

        Args:
            responses: 每次采样依次返回的结果。
            delay: 每次采样的人为延迟秒数。
        """
        self._responses = list(responses)
        self.delay = delay
        self.requests: list[ModelRequest] = []

    async def stream(self, request: ModelRequest) -> AsyncIterator[dict[str, Any]]:
        """把预设响应转换为标准流事件。

        Args:
            request: 标准化模型请求。

        Yields:
            与真实客户端相同形状的事件。

        Raises:
            RuntimeError: 预设响应已耗尽时抛出。
        """
        self.requests.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        if not self._responses:
            raise RuntimeError("FakeModelClient 的预设响应已耗尽")
        response = self._responses.pop(0)
        if response.output_text:
            yield {"type": "delta", "kind": "response.output_text.delta", "delta": response.output_text}
        for item in response.items:
            yield {"type": "item.started", "item": item}
            yield {"type": "item.completed", "item": item}
        yield {
            "type": "completed",
            "response_id": response.response_id,
            "end_turn": response.end_turn,
            "usage": {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.total_tokens,
            },
        }


async def collect_response(
    client: ModelClient,
    request: ModelRequest,
    on_event: Callable[[dict[str, Any]], Awaitable[None]],
) -> ModelResponse:
    """消费模型事件流并组装完整响应。

    Args:
        client: 模型客户端。
        request: 模型请求。
        on_event: 接收每个原始模型事件的异步回调。

    Returns:
        聚合后的模型响应。
    """
    items: list[dict[str, Any]] = []
    text_parts: list[str] = []
    response_id: str | None = None
    usage = TokenUsage()
    end_turn: bool | None = None
    async for event in client.stream(request):
        await on_event(event)
        if event["type"] == "delta" and event.get("kind") == "response.output_text.delta":
            text_parts.append(str(event.get("delta", "")))
        elif event["type"] == "item.completed":
            items.append(event["item"])
        elif event["type"] == "completed":
            response_id = event.get("response_id")
            raw_end_turn = event.get("end_turn")
            end_turn = raw_end_turn if isinstance(raw_end_turn, bool) else None
            raw_usage = event.get("usage", {})
            usage = TokenUsage(**raw_usage)
    if not text_parts:
        for item in items:
            if item.get("type") != "message" or item.get("role") != "assistant":
                continue
            content = item.get("content", [])
            if isinstance(content, str):
                text_parts.append(content)
                continue
            if isinstance(content, list):
                text_parts.extend(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "output_text"
                )
    return ModelResponse(items, "".join(text_parts), response_id, usage, end_turn)
