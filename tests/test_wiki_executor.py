"""Tests for WikiExecutor — the ingest tool (LLM digests article → wiki page)."""
from types import SimpleNamespace

import pytest

from agents.executor.wiki import WikiExecutor, _strip_ingest_prefix, _extract_title
from agents.wiki.manager import WikiManager


class FakeLLM:
    def __init__(self, content):
        self.content = content
    async def ainvoke(self, messages):
        return SimpleNamespace(content=self.content)


PAGE_MD = """---
title: Rust 所有权机制
source: 用户粘贴
date: 2026-06-24
tags: [rust, memory]
---

## 概述
所有权是 Rust 内存安全的核心机制。

## 关键点
- 每个值有唯一所有者
- 作用域结束自动释放
- 借用检查器在编译期校验
"""


def _wiki(tmp_path):
    w = WikiManager(vault_path=str(tmp_path), knowledge_folder="知识库",
                    wiki_subfolder="Wiki", oss_prefix="wiki/")
    w.ensure_layout()
    return w


@pytest.mark.asyncio
async def test_ingest_writes_page_index_and_log(tmp_path):
    llm = FakeLLM(PAGE_MD)
    ex = WikiExecutor(llm=llm, wiki=_wiki(tmp_path))
    msg = await ex.ingest(user_input="归档这篇文章: Rust 的所有权机制是语言核心，每个值有唯一所有者，作用域结束自动释放。")
    assert "已归档" in msg
    assert "Rust 所有权机制" in msg
    # page written
    sources = list((tmp_path / "知识库" / "Wiki" / "sources").glob("*.md"))
    assert len(sources) == 1
    # index + log updated
    idx = (tmp_path / "知识库" / "Wiki" / "index.md").read_text(encoding="utf-8")
    assert "Rust 所有权机制" in idx
    log = (tmp_path / "知识库" / "Wiki" / "log.md").read_text(encoding="utf-8")
    assert "ingest" in log


@pytest.mark.asyncio
async def test_ingest_uses_explicit_content(tmp_path):
    llm = FakeLLM(PAGE_MD)
    ex = WikiExecutor(llm=llm, wiki=_wiki(tmp_path))
    await ex.ingest(content="一段很长的文章内容..." + "x" * 50)
    assert llm.content  # invoked


@pytest.mark.asyncio
async def test_ingest_rejects_short_content(tmp_path):
    ex = WikiExecutor(llm=FakeLLM(PAGE_MD), wiki=_wiki(tmp_path))
    msg = await ex.ingest(user_input="归档: 短")
    assert "20" in msg or "内容" in msg


@pytest.mark.asyncio
async def test_ingest_disabled_without_wiki():
    ex = WikiExecutor(llm=FakeLLM(PAGE_MD), wiki=None)
    msg = await ex.ingest(user_input="归档: " + "x" * 50)
    assert "未启用" in msg or "不可用" in msg


def test_strip_ingest_prefix():
    assert _strip_ingest_prefix("归档这篇文章: 正文内容") == "正文内容"
    assert _strip_ingest_prefix("记入wiki: 正文") == "正文"
    assert _strip_ingest_prefix("存入知识库：正文") == "正文"


def test_extract_title_from_frontmatter():
    assert _extract_title(PAGE_MD) == "Rust 所有权机制"
    assert _extract_title("no frontmatter here") == ""
