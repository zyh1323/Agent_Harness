"""工具输出截断策略。"""

from __future__ import annotations


def truncate_text(text: str, limit: int, *, preserve_tail: int = 1000) -> tuple[str, bool]:
    """保留文本头部和少量尾部，并插入截断标记。

    Args:
        text: 原始文本。
        limit: 最终文本的大致字符上限。
        preserve_tail: 希望保留的尾部字符数。

    Returns:
        截断后的文本和是否发生截断。
    """
    if len(text) <= limit:
        return text, False
    tail_size = min(max(preserve_tail, 0), max(limit // 2, 0))
    # 标记只声明"保留了头部与尾部"，不声明被丢弃的精确字符数：limit 是
    # 大致上限，标记本身也占字符，报精确值会与实际丢弃量不一致。
    marker = "\n... 中间部分已截断 ...\n"
    head_size = max(limit - tail_size - len(marker), 0)
    tail = text[-tail_size:] if tail_size else ""
    return text[:head_size] + marker + tail, True
