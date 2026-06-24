"""WikiManager — vault layout + page writes + index/log maintenance + OSS sync.

LLM Wiki mode (Phase W1): ingest writes a source summary page, updates the
index, and appends a log line. OSS is the source of truth; the local vault
is a working copy (same pattern as schedules). All writes sync to OSS when
available.
"""
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

_UNSAFE_FN = re.compile(r'[/\\:*?"<>|]')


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
