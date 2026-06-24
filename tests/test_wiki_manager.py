"""Tests for WikiManager — vault layout, source-page writes, index/log, OSS sync."""
from pathlib import Path

import pytest

from agents.wiki.manager import WikiManager


class FakeOSS:
    def __init__(self):
        self.available = True
        self.put = []
    def put_object(self, key, data):
        self.put.append((key, data))


def _wiki(tmp_path, oss=None):
    return WikiManager(vault_path=str(tmp_path), oss=oss,
                       knowledge_folder="知识库", wiki_subfolder="Wiki", oss_prefix="wiki/")


def test_ensure_layout_creates_dirs_and_seed_files(tmp_path):
    w = _wiki(tmp_path)
    w.ensure_layout()
    base = tmp_path / "知识库" / "Wiki"
    assert (base / "sources").is_dir()
    assert (base / "index.md").exists()
    assert (base / "log.md").exists()
    assert (base / ".schema.md").exists()


def test_write_source_page_creates_file_with_frontmatter(tmp_path):
    w = _wiki(tmp_path)
    w.ensure_layout()
    fname = w.write_source_page("Rust 所有权", "## 概述\n所有权是 Rust 的核心", source="用户粘贴")
    path = tmp_path / "知识库" / "Wiki" / "sources" / fname
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---")  # YAML frontmatter
    assert "title: Rust 所有权" in text
    assert "所有权是 Rust 的核心" in text


def test_write_source_page_syncs_oss(tmp_path):
    oss = FakeOSS()
    w = _wiki(tmp_path, oss=oss)
    w.ensure_layout()
    w.write_source_page("标题", "正文内容")
    assert any(k.startswith("wiki/sources/") for k, _ in oss.put)


def test_filename_sanitizes_unsafe_chars(tmp_path):
    w = _wiki(tmp_path)
    w.ensure_layout()
    fname = w.write_source_page("a/b\\c:d?e", "body")
    # no path separators / illegal chars in the filename
    assert "/" not in fname
    assert "\\" not in fname
    assert ":" not in fname


def test_update_index_appends_entry(tmp_path):
    w = _wiki(tmp_path)
    w.ensure_layout()
    w.update_index("2026-06-24-rust.md", "Rust 所有权")
    text = (tmp_path / "知识库" / "Wiki" / "index.md").read_text(encoding="utf-8")
    assert "Rust 所有权" in text
    assert "sources/2026-06-24-rust.md" in text


def test_append_log_appends_timestamped_line(tmp_path):
    w = _wiki(tmp_path)
    w.ensure_layout()
    w.append_log("ingest", "归档 Rust 所有权")
    text = (tmp_path / "知识库" / "Wiki" / "log.md").read_text(encoding="utf-8")
    assert "ingest" in text
    assert "归档 Rust 所有权" in text


def test_index_and_log_sync_oss(tmp_path):
    oss = FakeOSS()
    w = _wiki(tmp_path, oss=oss)
    w.ensure_layout()
    w.update_index("x.md", "标题")
    w.append_log("ingest", "desc")
    keys = [k for k, _ in oss.put]
    assert any("index.md" in k for k in keys)
    assert any("log.md" in k for k in keys)


# --- W2: read methods for query ---

def test_read_index_returns_content(tmp_path):
    w = _wiki(tmp_path)
    w.ensure_layout()
    w.update_index("2026-06-24-rust.md", "Rust 所有权")
    text = w.read_index()
    assert "Rust 所有权" in text


def test_read_page_returns_content(tmp_path):
    w = _wiki(tmp_path)
    w.ensure_layout()
    w.write_source_page("Rust", "正文内容这里")
    pages = w.list_source_pages()
    assert len(pages) == 1
    text = w.read_page(pages[0])
    assert "正文内容这里" in text


def test_read_page_missing_returns_empty(tmp_path):
    w = _wiki(tmp_path)
    w.ensure_layout()
    assert w.read_page("nonexistent.md") == ""


def test_list_source_pages(tmp_path):
    w = _wiki(tmp_path)
    w.ensure_layout()
    w.write_source_page("标题A", "内容A")
    w.write_source_page("标题B", "内容B")
    pages = w.list_source_pages()
    assert len(pages) == 2


# --- W3: lint (health check) ---

def _write_raw(tmp_path, fname, content):
    """Write a raw page bypassing write_source_page (to create malformed pages)."""
    p = tmp_path / "知识库" / "Wiki" / "sources" / fname
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def test_lint_clean_kb_has_no_issues(tmp_path):
    w = _wiki(tmp_path); w.ensure_layout()
    fname = w.write_source_page("标题A", "正文内容足够长，超过三十个字，没有问题。" * 2)
    w.update_index(fname, "标题A")  # properly indexed
    issues = w.lint()
    assert issues == []


def test_lint_detects_missing_frontmatter(tmp_path):
    w = _wiki(tmp_path); w.ensure_layout()
    _write_raw(tmp_path, "2026-06-24-bad.md", "no frontmatter here, just body text that is long enough.")
    issues = w.lint()
    cats = [i.category for i in issues]
    assert "missing_frontmatter" in cats


def test_lint_detects_missing_title(tmp_path):
    w = _wiki(tmp_path); w.ensure_layout()
    _write_raw(tmp_path, "2026-06-24-notitle.md",
               "---\nsource: x\ndate: 2026-06-24\n---\n\n正文内容足够长。" * 2)
    issues = w.lint()
    assert any(i.category == "missing_title" for i in issues)


def test_lint_detects_short_page(tmp_path):
    w = _wiki(tmp_path); w.ensure_layout()
    w.write_source_page("短页", "短")
    issues = w.lint()
    assert any(i.category == "short_page" for i in issues)


def test_lint_detects_unindexed_page(tmp_path):
    w = _wiki(tmp_path); w.ensure_layout()
    w.write_source_page("未索引", "正文内容足够长，超过三十个字，没有问题。" * 2)
    # don't call update_index → page not in index.md
    issues = w.lint()
    assert any(i.category == "unindexed" for i in issues)


def test_lint_detects_stale_index_entry(tmp_path):
    w = _wiki(tmp_path); w.ensure_layout()
    # need a real page so the KB isn't flagged empty (early return)
    fname = w.write_source_page("真页", "正文内容足够长，超过三十个字，没有问题。" * 2)
    w.update_index(fname, "真页")
    w.update_index("2026-06-24-ghost.md", "不存在的页")  # stale: no actual file
    issues = w.lint()
    assert any(i.category == "stale_index" for i in issues)


def test_lint_detects_duplicate_title(tmp_path):
    w = _wiki(tmp_path); w.ensure_layout()
    # same title in two DIFFERENT files (write_source_page would overwrite
    # same slug, so use raw writes with distinct filenames)
    _write_raw(tmp_path, "2026-06-23-dup.md",
               "---\ntitle: 重复标题\n---\n\n正文内容足够长，超过三十个字，没有问题。" * 2)
    _write_raw(tmp_path, "2026-06-24-dup.md",
               "---\ntitle: 重复标题\n---\n\n另一篇正文内容足够长，超过三十个字。" * 2)
    issues = w.lint()
    assert any(i.category == "duplicate_title" for i in issues)


def test_lint_empty_kb(tmp_path):
    w = _wiki(tmp_path); w.ensure_layout()
    issues = w.lint()
    assert len(issues) == 1 and issues[0].category == "empty"


# --- import existing pages (no LLM, bulk move into Wiki + OSS) ---

def test_import_page_writes_and_indexes(tmp_path):
    w = _wiki(tmp_path); w.ensure_layout()
    fname = w.import_page("这是一篇已有文档的正文内容，足够长。" * 2, title="AWS EC2 笔记")
    # page written with frontmatter
    text = (tmp_path / "知识库" / "Wiki" / "sources" / fname).read_text(encoding="utf-8")
    assert "AWS EC2 笔记" in text
    # index updated
    assert "AWS EC2 笔记" in w.read_index()


def test_import_page_derives_title_from_heading(tmp_path):
    w = _wiki(tmp_path); w.ensure_layout()
    fname = w.import_page("# S3 存储类\n\n正文内容足够长。" * 2)
    text = (tmp_path / "知识库" / "Wiki" / "sources" / fname).read_text(encoding="utf-8")
    assert "S3 存储类" in text


def test_import_page_preserves_existing_frontmatter(tmp_path):
    w = _wiki(tmp_path); w.ensure_layout()
    content = "---\ntitle: 已有标题\nsource: 我的博客\n---\n\n正文内容足够长。" * 2
    fname = w.import_page(content)
    text = (tmp_path / "知识库" / "Wiki" / "sources" / fname).read_text(encoding="utf-8")
    assert "已有标题" in text
    assert "我的博客" in text  # original frontmatter kept


def test_import_page_syncs_oss(tmp_path):
    oss = FakeOSS()
    w = _wiki(tmp_path, oss=oss); w.ensure_layout()
    w.import_page("正文内容足够长。" * 2, title="X")
    assert any(k.startswith("wiki/sources/") for k, _ in oss.put)
