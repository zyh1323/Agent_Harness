"""公开中文提示词选择与加载接口。"""

from src.prompts.loader import (
    PromptCatalog,
    load_approval_review_instructions,
    load_compaction_instructions,
    load_memory_consolidate_instructions,
    load_memory_extract_instructions,
    load_memory_query_rewrite_instructions,
    load_model_instructions,
    load_permissions_instructions,
    prompt_file_for_model,
    resolve_prompt_config_path,
)
from src.prompts.assembly import PromptAssembler, PromptSection

__all__ = [
    "load_approval_review_instructions",
    "load_compaction_instructions",
    "load_memory_consolidate_instructions",
    "load_memory_extract_instructions",
    "load_memory_query_rewrite_instructions",
    "load_model_instructions",
    "load_permissions_instructions",
    "prompt_file_for_model",
    "resolve_prompt_config_path",
    "PromptCatalog",
    "PromptAssembler",
    "PromptSection",
]
