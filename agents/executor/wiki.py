"""WikiExecutor — the `ingest` tool: LLM digests a pasted article into a wiki page.

Phase W1 (depth A): one LLM call produces a summary page (frontmatter +
overview + 3-5 key points). The page is written to sources/, and index.md /
log.md are updated. Heavier features (entity graph, cross-ref maintenance,
lint) are deferred to W2/W3.
"""
import logging
import re

logger = logging.getLogger(__name__)

# Leading phrases asking the bot to archive a pasted article.
_INGEST_PREFIXES = [
    "归档这篇文章", "归档这篇", "归档以下", "归档：", "归档:",
    "记入wiki", "记入知识库", "存入wiki", "存入知识库", "存入知识库：", "存入知识库:",
    "归档到wiki", "归档到知识库", "archive:",
]


def _strip_ingest_prefix(text: str) -> str:
    if not text:
        return ""
    lower = text.lower()
    for p in sorted(_INGEST_PREFIXES, key=len, reverse=True):
        if lower.startswith(p.lower()):
            return text[len(p):].lstrip(" :：，,")
    return text.strip()


def _extract_title(page_md: str) -> str:
    """Pull the title from YAML frontmatter (title: ...)."""
    m = re.search(r'^title:\s*(.+?)\s*$', page_md or "", re.MULTILINE)
    return m.group(1).strip() if m else ""


SYSTEM_PROMPT = """你是知识库 Wiki 归档器。把用户给出的文章消化成一篇 Markdown 摘要页。

输出格式（严格遵守）:
```
---
title: <简明标题，≤20字>
source: <来源，未知则填"用户粘贴">
date: <YYYY-MM-DD>
tags: [<3-5个标签>]
---

## 概述
<2-3句话概括文章核心>

## 关键点
- <要点1>
- <要点2>
- <要点3-5>
```

规则:
- 只输出上述 Markdown，不要额外解释。
- 标题用陈述句，不要"文章摘要"这种无信息词。
- 关键点提炼事实，不要复述全文。
- 可在正文中用 [[实体名]] 标注交叉引用。
"""


class WikiExecutor:
    def __init__(self, llm=None, wiki=None):
        self._llm = llm
        self._wiki = wiki

    def _get_llm(self):
        if self._llm is not None:
            return self._llm
        from agents.llm import get_llm
        self._llm = get_llm()
        return self._llm

    async def ingest(self, content="", user_input="", **ctx):
        if self._wiki is None:
            return "Wiki 未启用"
        body = content or _strip_ingest_prefix(user_input)
        if not body or len(body) < 20:
            return "请提供要归档的文章内容（建议 20 字以上）"
        try:
            page_md = await self._get_llm().ainvoke([
                ("system", SYSTEM_PROMPT),
                ("human", body),
            ])
            page_md = getattr(page_md, "content", str(page_md))
            if isinstance(page_md, list):
                page_md = " ".join(str(x) for x in page_md)
        except Exception as e:
            logger.warning("wiki summarize failed: %s", e)
            return f"归档失败: {e}"
        title = _extract_title(page_md) or "未命名归档"
        filename = self._wiki.write_source_page(title, page_md, source="用户粘贴")
        self._wiki.update_index(filename, title)
        self._wiki.append_log("ingest", f"归档 {title}")
        return f"已归档: {title}"
