"""PyHarness：参考 Codex 开源 harness 设计的 Python 实现。

**整体分层（依赖只朝一个方向流动：上层知道下层，下层不知道上层）**::

    装配层   cli/main.py          把所有东西造出来、接上，然后跑
      │                           ← 唯一知道"全局"的地方
    主干层   agent/               主循环 / 会话 / 事件 / 多 Agent
      │
      ├─能力层 tools/ context/ sandbox/ model/ prompts/
      │
      └─可选层 memory/ mcp/ skills/     ← 三者都可整体删除

**先读哪三个文件**：``agent/loop.py``（主循环）、``agent/session.py``
（状态与编排）、``agent/session_events.py``（格式与算法）。这三个文件构成了
骨架，读完它们就理解了大部分设计意图；其余目录都是"在骨架上挂能力"。

**三个最容易混淆的词**：

* ``session_events.py`` 管**格式与算法**：事件长什么样、怎么写成 JSONL、
  事件流怎么投影成状态；
* ``session.py`` 管**状态与编排**：现在有几个回合、转向消息放哪、何时写快照；
* ``events.py``（注意没有 session 前缀）管**对外通知**：给终端/UI 看的事件总线，
  不参与状态恢复。

依赖倒置的实操形式是"传函数"而不是"传对象"：``ToolContext.emit`` 是一个
``Callable``，所以 ``tools/`` 永远不需要 ``import src.agent``。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.agent.loop import AgentLoop
    from src.agent.session import Session, SessionConfig, SessionStore

__all__ = ["AgentLoop", "Session", "SessionConfig", "SessionStore"]


def __getattr__(name: str) -> Any:
    """按需加载顶层公共 API，保持子模块之间低耦合。

    模块级 ``__getattr__`` 是 Python 的钩子：只有真正访问 ``src.AgentLoop`` 时
    才会导入 ``agent/loop.py``（以及它拖进来的 tenacity 等重依赖）。这样
    ``import src.context.compact`` 这种纯逻辑模块的导入不会被无关依赖拖住，
    也就更容易被单独测试。同样的技巧也用在 ``tools/__init__.py``。
    """
    if name == "AgentLoop":
        from src.agent.loop import AgentLoop

        value = AgentLoop
    elif name in {"Session", "SessionConfig", "SessionStore"}:
        from src.agent import session

        value = getattr(session, name)
    else:
        raise AttributeError(f"模块 {__name__!r} 没有属性 {name!r}")
    globals()[name] = value
    return value
