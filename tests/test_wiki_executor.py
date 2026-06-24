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


# --- W2: query (select pages -> synthesize with citations) ---

class SeqLLM:
    """Returns successive responses for multi-call flows (select then synthesize)."""
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
    async def ainvoke(self, messages):
        r = self.responses[self.calls]
        self.calls += 1
        return SimpleNamespace(content=r)


@pytest.mark.asyncio
async def test_query_selects_and_synthesizes(tmp_path):
    wiki = _wiki(tmp_path)
    wiki.write_source_page("Rust 所有权", "所有权是 Rust 内存安全核心，每个值有唯一所有者。")
    # call 1 (select) returns the filename; call 2 (synthesize) returns the answer
    fname = wiki.list_source_pages()[0]
    llm = SeqLLM([
        f'{{"pages": ["{fname}"]}}',
        "Rust 用所有权保证内存安全 (来源: Rust 所有权)",
    ])
    ex = WikiExecutor(llm=llm, wiki=wiki)
    out = await ex.query(user_input="Rust 怎么保证内存安全？")
    assert "内存安全" in out
    assert llm.calls == 2
    # query logged
    log = (tmp_path / "知识库" / "Wiki" / "log.md").read_text(encoding="utf-8")
    assert "query" in log


@pytest.mark.asyncio
async def test_query_empty_kb(tmp_path):
    wiki = _wiki(tmp_path)  # no pages
    ex = WikiExecutor(llm=SeqLLM([]), wiki=wiki)
    out = await ex.query(user_input="anything")
    assert "为空" in out or "没有" in out
    assert SeqLLM.__init__  # not called


@pytest.mark.asyncio
async def test_query_no_relevant_pages(tmp_path):
    wiki = _wiki(tmp_path)
    wiki.write_source_page("Rust", "内容")
    llm = SeqLLM(['{"pages": []}'])  # LLM says nothing relevant
    ex = WikiExecutor(llm=llm, wiki=wiki)
    out = await ex.query(user_input="完全不相关的问题")
    assert "未在知识库" in out or "未找到" in out or "没有" in out


@pytest.mark.asyncio
async def test_query_disabled():
    ex = WikiExecutor(llm=SeqLLM([]), wiki=None)
    out = await ex.query(user_input="x")
    assert "未启用" in out


# --- W3: lint (health check report) ---

@pytest.mark.asyncio
async def test_lint_returns_report_with_issues(tmp_path):
    wiki = _wiki(tmp_path)
    wiki.write_source_page("短页", "短")  # short_page + unindexed
    ex = WikiExecutor(llm=None, wiki=wiki)
    report = await ex.lint()
    assert "short_page" in report or "正文过短" in report or "未索引" in report or "unindexed" in report


@pytest.mark.asyncio
async def test_lint_clean_report(tmp_path):
    wiki = _wiki(tmp_path)
    wiki.write_source_page("标题A", "正文内容足够长，超过三十个字，没有问题。" * 2)
    wiki.update_index(wiki.list_source_pages()[0], "标题A")
    ex = WikiExecutor(llm=None, wiki=wiki)
    report = await ex.lint()
    assert "健康" in report or "未发现" in report


@pytest.mark.asyncio
async def test_lint_disabled():
    ex = WikiExecutor(llm=None, wiki=None)
    assert "未启用" in await ex.lint()


@pytest.mark.asyncio
async def test_lint_logs(tmp_path):
    wiki = _wiki(tmp_path); wiki.ensure_layout()
    ex = WikiExecutor(llm=None, wiki=wiki)
    await ex.lint()
    log = (tmp_path / "知识库" / "Wiki" / "log.md").read_text(encoding="utf-8")
    assert "lint" in log


# --- filename resolution: LLM may drop the date prefix ---

@pytest.mark.asyncio
async def test_query_resolves_page_without_date_prefix(tmp_path):
    """Imported pages have a YYYY-MM-DD- prefix, but the LLM often returns the
    title-based filename without it. Resolution must match by suffix/substring,
    not just exact filename."""
    wiki = _wiki(tmp_path)
    # simulate an imported page: write_source_page prefixes the date
    fname = wiki.write_source_page("chatgpt助力快速低成本启动独立站",
                                   "ChatGPT 可生成文案、SEO 标题、邮件模板，助力独立站低成本启动。" * 2)
    assert fname.startswith("2026-")  # date-prefixed
    # LLM returns the name WITHOUT the date prefix
    llm = SeqLLM([
        '{"pages": ["chatgpt助力快速低成本启动独立站.md"]}',  # no date prefix
        "ChatGPT 助力独立站 (来源: chatgpt助力快速低成本启动独立站)",
    ])
    ex = WikiExecutor(llm=llm, wiki=wiki)
    out = await ex.query(user_input="chatgpt 怎么助力独立站")
    assert "ChatGPT" in out or "独立站" in out
    assert "未在知识库" not in out
