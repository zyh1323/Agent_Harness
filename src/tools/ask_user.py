"""允许根 Agent 在规格不明确时向当前用户提问。"""

from __future__ import annotations

from typing import Any

from src.tools.base import BaseTool, ToolContext, ToolSpec, object_schema


class AskUserTool(BaseTool):
    """阻塞当前回合，直到用户回答一个必要问题。"""

    spec = ToolSpec(
        name="ask_user",
        description=(
            "仅在缺少会显著改变结果的必要信息时向用户提一个简短问题；"
            "不要用它确认普通实现细节。"
        ),
        parameters=object_schema(
            {
                "question": {"type": "string", "minLength": 1},
                "options": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                    "maxItems": 3,
                },
            },
            ["question"],
        ),
        side_effect="control",
        parallel_safe=False,
    )

    async def run(
        self,
        arguments: dict[str, Any],
        context: ToolContext,
    ) -> dict[str, Any]:
        """通过宿主提供的回答器获取答案。

        子 Agent 不得直接占用根用户交互通道；它应在最终结果中报告问题。
        """
        if context.session is not None and context.session.delegation_depth > 0:
            return {
                "ok": False,
                "code": "DELEGATED_CALLER",
                "error": "子 Agent 不能直接向根用户提问，请在最终结果中报告未决问题。",
            }
        if context.question_handler is None:
            return {
                "ok": False,
                "code": "ANSWERER_UNAVAILABLE",
                "error": "当前宿主没有可用的用户回答通道。",
            }
        options = [str(value) for value in arguments.get("options", [])]
        question = str(arguments["question"])
        try:
            answer = await context.question_handler(question, options)
        except (EOFError, RuntimeError) as exc:
            return {
                "ok": False,
                "code": "ANSWERER_UNAVAILABLE",
                "error": str(exc) or "当前宿主没有可用的用户回答通道。",
            }
        if not answer.strip():
            return {
                "ok": False,
                "code": "EMPTY_ANSWER",
                "error": "用户回答不能为空。",
            }
        if context.session is not None:
            context.session.append_event(
                "user.answer",
                {"question": question, "answer": answer, "options": options},
                turn_id=context.turn_id,
            )
        return {"ok": True, "answer": answer}
