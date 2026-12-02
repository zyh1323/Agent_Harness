"""本地记忆功能的配置加载与约束。"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import os
from pathlib import Path
import tomllib
from typing import Any


@dataclass(frozen=True, slots=True)
class MemoryConfig:
    """与 Codex 公开配置语义对齐的本地记忆配置。

    Attributes:
        enabled: 是否启用本地记忆功能；只由 CLI ``--memories`` 设置。
        generate_memories: 新会话是否默认允许贡献后续记忆。
        use_memories: 新会话是否默认允许读取已有记忆。
        disable_on_external_context: 使用外部上下文的会话是否禁止提取。
        min_rate_limit_remaining_percent: 启动后台生成所需的最低剩余额度。
        extract_model: 单会话记忆提取使用的模型覆盖值。
        consolidation_model: 全局记忆整合使用的模型覆盖值。
        query_model: 语义查询改写使用的模型覆盖值。
        max_raw_memories_for_consolidation: 参与整合的近期原始记忆上限。
        max_rollout_age_days: 可参与提取的会话最大年龄。
        max_rollouts_per_startup: 一次启动处理的候选会话上限。
        max_unused_days: 未使用记忆可继续参与整合的最大天数。
        min_rollout_idle_hours: 会话进入候选集前必须空闲的小时数。
        max_injected_memories: 单次会话最多注入的持久记忆条数。
        home: PyHarness 状态根目录。
    """

    enabled: bool = False
    generate_memories: bool = True
    use_memories: bool = True
    disable_on_external_context: bool = False
    min_rate_limit_remaining_percent: int = 25
    extract_model: str | None = None
    consolidation_model: str | None = None
    query_model: str | None = None
    max_raw_memories_for_consolidation: int = 256
    max_rollout_age_days: int = 30
    max_rollouts_per_startup: int = 16
    max_unused_days: int = 30
    min_rollout_idle_hours: int = 6
    max_injected_memories: int = 40
    home: Path = Path.home() / ".pyharness"

    @property
    def memory_dir(self) -> Path:
        """返回生成记忆文件所在目录。

        Returns:
            ``<home>/memories`` 的绝对路径。
        """
        return self.home.expanduser().resolve() / "memories"

    @classmethod
    def load(
        cls,
        path: Path | None,
        *,
        home: Path | None = None,
    ) -> "MemoryConfig":
        """从一个已经解析好优先级的 TOML 文件加载记忆配置。

        Args:
            path: ``memory.toml`` 路径；为 ``None`` 时使用全部默认值。
            home: 可选状态根目录；默认读取 ``PYHARNESS_HOME`` 或
                ``~/.pyharness``。

        Returns:
            已完成类型转换和边界约束的配置。
        """
        environment_home = os.getenv("PYHARNESS_HOME")
        resolved_home = home or Path(environment_home or Path.home() / ".pyharness")
        values: dict[str, Any] = {}
        if path is not None:
            resolved_path = path.expanduser().resolve()
            document = tomllib.loads(resolved_path.read_text(encoding="utf-8"))
            memories = document.get("memories", {})
            if not isinstance(memories, dict):
                raise ValueError(f"{resolved_path} 中的 memories 必须是 TOML 表")
            values.update(memories)
        legacy = values.pop("no_memories_if_mcp_or_web_search", None)
        if legacy is not None and "disable_on_external_context" not in values:
            values["disable_on_external_context"] = legacy
        allowed = {item.name for item in fields(cls)} - {"enabled", "home"}
        values = _validate_values({
            key: value for key, value in values.items() if key in allowed
        })
        config = cls(home=resolved_home.expanduser().resolve(), **{
            key: value for key, value in values.items() if key in allowed
        })
        return config._clamped()

    def with_enabled(self, enabled: bool) -> "MemoryConfig":
        """返回仅覆盖功能开关的新配置。

        Args:
            enabled: 新的功能开关值。

        Returns:
            不修改原对象的新配置。
        """
        return replace(self, enabled=enabled)

    def _clamped(self) -> "MemoryConfig":
        """按照 Codex 公布的取值范围约束数值配置。"""
        return replace(
            self,
            min_rate_limit_remaining_percent=_clamp(
                int(self.min_rate_limit_remaining_percent), 0, 100
            ),
            max_raw_memories_for_consolidation=_clamp(
                int(self.max_raw_memories_for_consolidation), 1, 4096
            ),
            max_rollout_age_days=_clamp(int(self.max_rollout_age_days), 0, 90),
            max_rollouts_per_startup=_clamp(int(self.max_rollouts_per_startup), 1, 128),
            max_unused_days=_clamp(int(self.max_unused_days), 0, 365),
            min_rollout_idle_hours=_clamp(int(self.min_rollout_idle_hours), 1, 48),
            max_injected_memories=_clamp(int(self.max_injected_memories), 1, 200),
        )


def _clamp(value: int, minimum: int, maximum: int) -> int:
    """把整数限制在闭区间内。"""
    return max(minimum, min(value, maximum))


def _validate_values(values: dict[str, Any]) -> dict[str, Any]:
    """严格校验 TOML 配置类型，避免错误值在运行中延迟崩溃。"""
    boolean_fields = {
        "enabled", "generate_memories", "use_memories",
        "disable_on_external_context",
    }
    integer_fields = {
        "min_rate_limit_remaining_percent",
        "max_raw_memories_for_consolidation",
        "max_rollout_age_days",
        "max_rollouts_per_startup",
        "max_unused_days",
        "min_rollout_idle_hours",
        "max_injected_memories",
    }
    optional_string_fields = {"extract_model", "consolidation_model", "query_model"}
    for name, value in values.items():
        if name in boolean_fields and not isinstance(value, bool):
            raise ValueError(f"记忆配置 {name} 必须是布尔值")
        if name in integer_fields and (
            not isinstance(value, int) or isinstance(value, bool)
        ):
            raise ValueError(f"记忆配置 {name} 必须是整数")
        if name in optional_string_fields and value is not None and not isinstance(value, str):
            raise ValueError(f"记忆配置 {name} 必须是字符串")
    return values
