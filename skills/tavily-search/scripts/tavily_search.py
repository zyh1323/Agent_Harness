#!/usr/bin/env python3
"""通过 Tavily API 搜索网页并输出紧凑结果。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import urllib.request
from typing import Any

from dotenv import dotenv_values

TAVILY_URL = "https://api.tavily.com/search"


def load_key() -> str:
    """读取 Tavily API 密钥。

    Returns:
        环境变量中的密钥；未配置时返回空字符串。
    """
    file_values = dotenv_values(Path.cwd() / ".env", interpolate=False)
    value = os.getenv("TAVILY_API_KEY") or file_values.get("TAVILY_API_KEY") or ""
    return str(value).strip()


def tavily_search(
    query: str,
    max_results: int,
    include_answer: bool,
    search_depth: str,
) -> dict[str, Any]:
    """执行一次 Tavily 搜索。

    Args:
        query: 搜索关键词。
        max_results: 最大结果数量。
        include_answer: 是否请求答案摘要。
        search_depth: 搜索深度。

    Returns:
        经过裁剪的搜索结果。
    """
    key = load_key()
    if not key:
        raise RuntimeError("缺少环境变量 TAVILY_API_KEY")
    payload = {
        "api_key": key,
        "query": query,
        "max_results": max_results,
        "search_depth": search_depth,
        "include_answer": bool(include_answer),
        "include_images": False,
        "include_raw_content": False,
    }
    request = urllib.request.Request(
        TAVILY_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        body = response.read().decode("utf-8", errors="replace")
    result = json.loads(body)
    output: dict[str, Any] = {
        "query": query,
        "answer": result.get("answer"),
        "results": [
            {
                "title": item.get("title"),
                "url": item.get("url"),
                "content": item.get("content"),
            }
            for item in (result.get("results") or [])[:max_results]
        ],
    }
    if not include_answer:
        output.pop("answer", None)
    return output


def to_brave_like(value: dict[str, Any]) -> dict[str, Any]:
    """转换为接近 web_search 的稳定结构。"""
    output: dict[str, Any] = {
        "query": value.get("query"),
        "results": [
            {
                "title": item.get("title"),
                "url": item.get("url"),
                "snippet": item.get("content"),
            }
            for item in value.get("results", []) or []
        ],
    }
    if "answer" in value:
        output["answer"] = value.get("answer")
    return output


def to_markdown(value: dict[str, Any]) -> str:
    """把结果渲染为适合终端阅读的 Markdown。"""
    lines: list[str] = []
    if value.get("answer"):
        lines.extend([str(value["answer"]).strip(), ""])
    for index, item in enumerate(value.get("results", []) or [], 1):
        title = (item.get("title") or "").strip() or item.get("url") or "（无标题）"
        url = item.get("url") or ""
        snippet = (item.get("content") or "").strip()
        lines.append(f"{index}. {title}")
        if url:
            lines.append(f"   {url}")
        if snippet:
            lines.append(f"   - {snippet}")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    """解析命令行参数并输出搜索结果。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--max-results", type=int, default=5)
    parser.add_argument("--include-answer", action="store_true")
    parser.add_argument("--search-depth", default="basic", choices=["basic", "advanced"])
    parser.add_argument("--format", default="raw", choices=["raw", "brave", "md"])
    arguments = parser.parse_args()
    try:
        result = tavily_search(
            query=arguments.query,
            max_results=max(1, min(arguments.max_results, 10)),
            include_answer=arguments.include_answer,
            search_depth=arguments.search_depth,
        )
    except Exception as exc:
        print(f"Tavily 搜索失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if arguments.format == "md":
        sys.stdout.write(to_markdown(result))
    else:
        if arguments.format == "brave":
            result = to_brave_like(result)
        json.dump(result, sys.stdout, ensure_ascii=False)
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
