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
