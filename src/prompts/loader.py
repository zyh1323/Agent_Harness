"""通过外部 TOML 配置选择和加载提示词资产。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import Any

from src.configuration import find_config_file


_PROMPT_CONFIG_ENV = "PYHARNESS_PROMPT_CONFIG"
_PROMPT_CONFIG_FILENAME = "prompts.toml"


@dataclass(frozen=True, slots=True)
class PromptCatalog:
    """保存一次经过验证的提示词资产配置。"""

    config_path: Path
    common: Path
    permissions: Path
    default_model: Path
    compaction: Path
    approval_review: Path
    memory_extract: Path
    memory_consolidate: Path
    memory_query_rewrite: Path
    model_profiles: tuple[tuple[str, Path], ...]

    @classmethod
    def load(cls, config_path: Path | None = None) -> "PromptCatalog":
        """读取 TOML 配置并解析其中的全部提示词路径。"""
        path = resolve_prompt_config_path(config_path)
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"提示词配置不是合法 TOML：{path}：{exc}") from exc
        if data.get("version") != 1:
            raise ValueError(f"不支持的提示词配置版本：{data.get('version')!r}")
        agent = _required_table(data, "agent")
        workflows = _required_table(data, "workflows")
        memory = _required_table(data, "memory")
        raw_profiles = _required_table(data, "model_profiles")
        profiles: list[tuple[str, Path]] = []
        for raw_name, raw_file in raw_profiles.items():
            name = str(raw_name).strip().casefold()
            if not name:
                raise ValueError("模型提示词匹配名称不能为空")
            profiles.append(
                (
                    name,
                    _prompt_path(
                        path,
                        raw_file,
                        f"model_profiles.{raw_name}",
                        must_exist=False,
                    ),
                )
            )
        profiles.sort(key=lambda item: len(item[0]), reverse=True)
        return cls(
            config_path=path,
            common=_prompt_path(path, agent.get("common"), "agent.common"),
            permissions=_prompt_path(
                path, agent.get("permissions"), "agent.permissions"
            ),
            default_model=_prompt_path(
                path, agent.get("default_model"), "agent.default_model"
            ),
            compaction=_prompt_path(
                path, workflows.get("compaction"), "workflows.compaction"
            ),
            approval_review=_prompt_path(
                path,
                workflows.get("approval_review"),
                "workflows.approval_review",
            ),
            memory_extract=_prompt_path(
                path, memory.get("extract"), "memory.extract"
            ),
            memory_consolidate=_prompt_path(
                path, memory.get("consolidate"), "memory.consolidate"
            ),
            memory_query_rewrite=_prompt_path(
                path, memory.get("query_rewrite"), "memory.query_rewrite"
            ),
            model_profiles=tuple(profiles),
        )

    def model_prompt(self, model: str) -> Path:
        """按最长模型名称匹配选择专属提示词。"""
        normalized = model.strip().casefold()
        for prefix, path in self.model_profiles:
            if normalized == prefix or normalized.startswith(f"{prefix}-"):
                return path
        return self.default_model


def resolve_prompt_config_path(
    config_path: Path | None = None,
    *,
    workspace: Path | None = None,
) -> Path:
    """按显式路径、环境变量、项目根目录、workspace 的顺序解析配置。"""
    path = find_config_file(
        _PROMPT_CONFIG_FILENAME,
        workspace=workspace,
        explicit=config_path,
        environment_variable=_PROMPT_CONFIG_ENV,
    )
    if path is None:
        raise FileNotFoundError(
            "提示词配置文件不存在：请创建 config/prompts.toml，"
            "或使用 --prompt-config / PYHARNESS_PROMPT_CONFIG 指定"
        )
    return path


def prompt_file_for_model(
    model: str,
    config_path: Path | None = None,
) -> str:
    """返回配置为指定模型选择的提示词文件路径。"""
    return str(PromptCatalog.load(config_path).model_prompt(model))


def load_model_instructions(
    model: str,
    config_path: Path | None = None,
) -> str:
    """加载模型专属提示词和通用 Agent 提示词。"""
    catalog = PromptCatalog.load(config_path)
    profile = _read_prompt(catalog.model_prompt(model))
    common = _read_prompt(catalog.common)
    return f"{profile}\n\n{common}\n"


def load_compaction_instructions(config_path: Path | None = None) -> str:
    """加载上下文压缩提示词。"""
    return _read_prompt(PromptCatalog.load(config_path).compaction)


def load_approval_review_instructions(config_path: Path | None = None) -> str:
    """加载自动权限审查模型的中文提示词。"""
    return _read_prompt(PromptCatalog.load(config_path).approval_review)


def load_permissions_instructions(config_path: Path | None = None) -> str:
    """加载沙箱与审批提示词。"""
    return _read_prompt(PromptCatalog.load(config_path).permissions)


def load_memory_extract_instructions(config_path: Path | None = None) -> str:
    """加载单会话记忆提取提示词。"""
    return _read_prompt(PromptCatalog.load(config_path).memory_extract)


def load_memory_consolidate_instructions(
    config_path: Path | None = None,
) -> str:
    """加载跨会话记忆整合提示词。"""
    return _read_prompt(PromptCatalog.load(config_path).memory_consolidate)


def load_memory_query_rewrite_instructions(
    config_path: Path | None = None,
) -> str:
    """加载长期记忆精确检索的语义查询改写提示词。"""
    return _read_prompt(PromptCatalog.load(config_path).memory_query_rewrite)


def _required_table(data: dict[str, Any], name: str) -> dict[str, Any]:
    """读取必需 TOML 表，并拒绝错误类型。"""
    value = data.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"提示词配置缺少 [{name}] 表")
    return value


def _prompt_path(
    config_path: Path,
    value: Any,
    field: str,
    *,
    must_exist: bool = True,
) -> Path:
    """解析并验证一个提示词文件路径。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"提示词配置字段 {field} 必须是非空字符串")
    raw = Path(value).expanduser()
    path = (
        (config_path.parent / raw).resolve()
        if not raw.is_absolute()
        else raw.resolve()
    )
    if must_exist and not path.is_file():
        raise FileNotFoundError(f"提示词文件不存在：{field} → {path}")
    return path


def _read_prompt(path: Path) -> str:
    """读取非空 UTF-8 提示词正文。"""
    if not path.is_file():
        raise FileNotFoundError(f"选中的提示词文件不存在：{path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"提示词文件为空：{path}")
    return text
