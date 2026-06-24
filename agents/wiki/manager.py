"""WikiManager — vault layout + page writes + index/log maintenance + OSS sync.

LLM Wiki mode (Phase W1): ingest writes a source summary page, updates the
index, and appends a log line. OSS is the source of truth; the local vault
is a working copy (same pattern as schedules). All writes sync to OSS when
available.
"""
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

_UNSAFE_FN = re.compile(r'[/\\:*?"<>|]')
_TITLE_RE = re.compile(r'^title:\s*(.+?)\s*$', re.MULTILINE)


@dataclass
class WikiIssue:
    """One finding from a Wiki lint pass."""
    severity: str  # "error" | "warning"
    category: str  # missing_frontmatter / missing_title / short_page / unindexed / stale_index / duplicate_title / empty
    page: str = ""
    detail: str = ""
    fix: str = ""


def _extract_title(page_md: str) -> str:
    m = _TITLE_RE.search(page_md or "")
    return m.group(1).strip() if m else ""


def _strip_frontmatter(page_md: str) -> str:
    """Return page body without the leading YAML frontmatter block."""
    text = (page_md or "").lstrip()
    if not text.startswith("---"):
        return text
    end = text.find("\n---", 3)
    if end < 0:
        return ""
    return text[end + 4:].lstrip("\n")


def _first_heading(page_md: str) -> str:
    """First `# heading` in the doc, for title derivation when no frontmatter."""
    m = re.search(r'^#\s+(.+?)\s*$', page_md or "", re.MULTILINE)
    return m.group(1).strip() if m else ""


def _slugify(title: str) -> str:
    """Make a filesystem-safe filename fragment from a title.

    Keeps CJK characters (they're valid in filenames); strips path separators
    and other illegal chars. Truncates so filenames stay manageable.
    """
    s = _UNSAFE_FN.sub("", (title or "").strip())
    s = re.sub(r"\s+", "_", s)
    return (s or "untitled")[:40]


class WikiManager:
    def __init__(self, vault_path: str, oss=None, knowledge_folder: str = "知识库",
                 wiki_subfolder: str = "Wiki", oss_prefix: str = "wiki/"):
        self.vault = Path(vault_path)
        self.base = self.vault / knowledge_folder / wiki_subfolder
        self.sources = self.base / "sources"
        self.index_path = self.base / "index.md"
        self.log_path = self.base / "log.md"
        self.schema_path = self.base / ".schema.md"
        self.oss = oss
        self.oss_prefix = oss_prefix

    def ensure_layout(self):
        """Create the Wiki directory tree + seed index.md / log.md / .schema.md."""
        self.sources.mkdir(parents=True, exist_ok=True)
        if not self.index_path.exists():
            self._write(self.index_path, "# Wiki 目录\n\n自动维护，勿手改。\n")
        if not self.log_path.exists():
            self._write(self.log_path, "# Wiki 操作日志\n\n")
        if not self.schema_path.exists():
            self._write(self.schema_path, _DEFAULT_SCHEMA)

    def _write(self, path: Path, text: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        self._sync(path)

    def _sync(self, path: Path):
        if self.oss and self.oss.available:
            try:
                rel = path.relative_to(self.base).as_posix()  # relative to Wiki/
                self.oss.put_object(self.oss_prefix + rel, path.read_bytes())
            except Exception as e:
                logger.warning("wiki OSS sync failed for %s: %s", path.name, e)

    def write_source_page(self, title: str, body_md: str, source: str = "") -> str:
        """Write sources/YYYY-MM-DD-slug.md with YAML frontmatter + body.

        Returns the filename (not full path). The body may already contain
        frontmatter; if so it's used as-is.
        """
        date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        fname = f"{date}-{_slugify(title)}.md"
        path = self.sources / fname
        if body_md.lstrip().startswith("---"):
            text = body_md
        else:
            front = (f"---\ntitle: {title}\nsource: {source or '未标注'}\n"
                     f"date: {date}\ntags: []\n---\n\n")
            text = front + body_md
        self._write(path, text)
        return fname

    def update_index(self, filename: str, title: str):
        """Append a link entry to index.md (idempotent-ish: no dedup for MVP)."""
        line = f"- [{title}](sources/{filename})\n"
        existing = self.index_path.read_text(encoding="utf-8") if self.index_path.exists() else ""
        self._write(self.index_path, existing + line)

    def append_log(self, action: str, description: str):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        line = f"- {ts} [{action}] {description}\n"
        existing = self.log_path.read_text(encoding="utf-8") if self.log_path.exists() else ""
        self._write(self.log_path, existing + line)

    # --- W2: read methods for query ---

    def read_index(self) -> str:
        return self.index_path.read_text(encoding="utf-8") if self.index_path.exists() else ""

    def list_source_pages(self) -> list:
        """Filenames in sources/ (not paths), sorted oldest-first."""
        if not self.sources.exists():
            return []
        return sorted(p.name for p in self.sources.glob("*.md"))

    def read_page(self, filename: str) -> str:
        """Content of a source page by filename; '' if missing."""
        path = self.sources / filename
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def import_page(self, content: str, title: str = None, source: str = "手动导入") -> str:
        """Import an existing .md as a source page — NO LLM, no summarization.

        For bulk-moving an existing knowledge base into the Wiki: writes the
        page as-is (adds frontmatter only if missing), updates index.md, and
        syncs to OSS. Title is derived from frontmatter → first `# heading` →
        the ``title`` arg. Returns the filename.
        """
        if title is None:
            title = _extract_title(content) or _first_heading(content) or "导入文档"
        fname = self.write_source_page(title, content, source=source)
        self.update_index(fname, title)
        return fname

    # --- W3: lint (deterministic health check, no LLM) ---

    def lint(self) -> list:
        """Scan the Wiki for structural issues + fix suggestions.

        Checks: empty KB, missing/empty frontmatter, missing title, short
        body, sources↔index sync (unindexed pages + stale index entries),
        duplicate titles. LLM-based contradiction detection is deferred
        (heavy, unreliable); these deterministic checks cover the spec's
        "孤立页面/缺失引用/数据空白" categories.
        """
        pages = self.list_source_pages()
        if not pages:
            return [WikiIssue("warning", "empty", "",
                              "Wiki 无任何页面", "先归档一些文章")]
        issues = []
        index_text = self.read_index()
        titles: dict[str, list[str]] = {}
        for fname in pages:
            text = self.read_page(fname)
            if not text.lstrip().startswith("---"):
                issues.append(WikiIssue("error", "missing_frontmatter", fname,
                                        "缺少 YAML frontmatter",
                                        "补全 frontmatter (title/source/date/tags)"))
            title = _extract_title(text)
            if not title:
                issues.append(WikiIssue("error", "missing_title", fname,
                                        "frontmatter 缺少 title",
                                        "在 frontmatter 加 title: <标题>"))
            else:
                titles.setdefault(title, []).append(fname)
            body = _strip_frontmatter(text)
            if len(body.strip()) < 30:
                issues.append(WikiIssue("warning", "short_page", fname,
                                        f"正文过短({len(body.strip())}字)",
                                        "补充内容或删除该页"))
            if fname not in index_text:
                issues.append(WikiIssue("warning", "unindexed", fname,
                                        "页面未出现在 index.md",
                                        "调用 update_index 或重新归档"))
        for title, fnames in titles.items():
            if len(fnames) > 1:
                issues.append(WikiIssue("warning", "duplicate_title",
                                        ", ".join(fnames),
                                        f"标题重复: {title}",
                                        "合并内容或重命名其中一篇"))
        for m in re.finditer(r'sources/([^\s)]+\.md)', index_text):
            ref = m.group(1)
            if ref not in pages:
                issues.append(WikiIssue("warning", "stale_index", ref,
                                        "index 指向不存在的文件",
                                        "从 index.md 删除该条目"))
        return issues


_DEFAULT_SCHEMA = """# Wiki Manager 操作规范（LLM 只读，勿改）

## 目录
- `sources/YYYY-MM-DD-slug.md` — 文章摘要页
- `index.md` — 内容目录（自动维护）
- `log.md` — 操作时间线（自动追加）
- `.schema.md` — 本规范

## ingest 工作流
1. LLM 把用户粘贴的文章消化成一篇摘要页：YAML frontmatter (title/source/date/tags) + 概述(2-3句) + 3-5 个关键点。
2. 可用 `[[实体名]]` 标注交叉引用（W1 暂不建实体页，仅留标记）。
3. 写入 sources/，更新 index.md，追加 log.md。

## 页面格式
- 必须以 YAML frontmatter 开头。
- title 字段必填，用作文件名与目录条目。

## 跨引用
- 用 `[[页面名]]` 语法；W1 仅作为标记，不做反向链接维护。
"""
