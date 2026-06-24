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
    "归档这篇文章", "归档这篇", "归档以下", "归档到wiki", "归档到知识库",
    "归档：", "归档:",
    "记入wiki", "记入知识库",
    "存入wiki", "存入知识库", "存进wiki", "存进知识库",
    "存入知识库：", "存入知识库:", "存进知识库：", "存进知识库:",
    "帮我把这段存入知识库", "帮我把这段存进知识库",
    "帮我把这段存入wiki", "帮我把这段存进wiki",
    "帮我把这篇存入知识库", "帮我把这篇存进知识库",
    "归档", "archive:",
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


def _resolve_pages(candidates: list, actual: list, limit: int = 3) -> list:
    """Map LLM-returned page names to real filenames, tolerantly.

    The LLM often drops the ``YYYY-MM-DD-`` date prefix (or returns the title
    as a filename), so exact matching fails. Try exact → suffix → substring,
    dedup, cap at ``limit``.
    """
    actual_set = set(actual)
    resolved, seen = [], set()
    for c in candidates:
        c = (c or "").strip()
        if not c:
            continue
        pick = None
        if c in actual_set:
            pick = c
        else:
            cl = c.lower()
            for p in actual:
                pl = p.lower()
                if pl.endswith(cl) or cl.endswith(pl) or cl in pl or pl in cl:
                    pick = p
                    break
        if pick and pick not in seen:
            seen.add(pick)
            resolved.append(pick)
        if len(resolved) >= limit:
            break
    return resolved


def _parse_json_pages(text: str) -> list:
    """Parse the LLM's page-selection reply into a list of filenames.

    Accepts {"pages": [...]} or a bare [...]. Returns [] on any failure.
    """
    import json
    if not text:
        return []
    for opener, closer in (("{", "}"), ("[", "]")):
        s, e = text.find(opener), text.rfind(closer)
        if s >= 0 < e:
            try:
                obj = json.loads(text[s:e + 1])
                if isinstance(obj, dict):
                    obj = obj.get("pages", [])
                if isinstance(obj, list):
                    return [str(x).strip() for x in obj if x and str(x).strip()]
            except Exception:
                pass
    return []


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


SELECT_PROMPT = """你是知识库检索器。根据用户问题，从下面的 Wiki 目录中选出最相关的页面文件名（最多3个，按相关度排序）。

Wiki 目录:
{index}

用户问题: {question}

以 JSON 输出，形如 {{"pages": ["filename1.md", "filename2.md"]}}。没有相关页面则返回空数组 {{"pages": []}}。只输出 JSON。"""


SYNTH_PROMPT = """根据以下 Wiki 页面内容回答用户问题。回答要基于页面事实，不要编造；在引用处用 (页面名) 标注来源。若页面内容不足以回答，说明缺什么。

{pages_block}

用户问题: {question}

回答:"""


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

    async def query(self, question="", user_input="", **ctx):
        """W2: read index → LLM picks relevant pages → synthesize answer with citations.

        Two LLM calls (select + synthesize). Best-effort: degrades to "未找到"
        if the LLM picks nothing or the KB is empty.
        """
        if self._wiki is None:
            return "Wiki 未启用"
        q = (question or user_input or "").strip()
        if not q:
            return "请提出你的问题"
        pages = self._wiki.list_source_pages()
        if not pages:
            return "知识库为空，先归档一些文章再用 query 查询"
        # Step 1: LLM selects relevant pages from the index.
        index = self._wiki.read_index()
        try:
            sel = await self._get_llm().ainvoke([
                ("system", SELECT_PROMPT.format(index=index, question=q)),
                ("human", q),
            ])
            sel_text = getattr(sel, "content", str(sel))
            if isinstance(sel_text, list):
                sel_text = " ".join(str(x) for x in sel_text)
        except Exception as e:
            logger.warning("wiki select failed: %s", e)
            return "查询失败，请稍后重试"
        # Resolve LLM-returned names to real filenames (LLM may drop the date
        # prefix or return titles — _resolve_pages matches tolerantly).
        wanted = _resolve_pages(_parse_json_pages(sel_text), pages)
        if not wanted:
            self._wiki.append_log("query", f"无相关页: {q[:40]}")
            return "未在知识库中找到相关内容"
        # Step 2: synthesize from the selected pages' content.
        block = "\n\n".join(
            f"=== {f} ===\n{self._wiki.read_page(f)}" for f in wanted
        )
        try:
            ans = await self._get_llm().ainvoke([
                ("system", SYNTH_PROMPT.format(pages_block=block, question=q)),
                ("human", q),
            ])
            text = getattr(ans, "content", str(ans))
            if isinstance(text, list):
                text = " ".join(str(x) for x in text)
        except Exception as e:
            logger.warning("wiki synthesize failed: %s", e)
            return "查询失败，请稍后重试"
        self._wiki.append_log("query", f"命中 {len(wanted)} 页: {q[:40]}")
        return text

    async def lint(self, **ctx):
        """W3: deterministic health check → formatted report + fix suggestions.

        No LLM (structural checks only). LLM contradiction detection deferred.
        """
        if self._wiki is None:
            return "Wiki 未启用"
        issues = self._wiki.lint()
        pages = self._wiki.list_source_pages()
        self._wiki.append_log("lint", f"{len(issues)} 个问题")
        if not issues:
            return f"Wiki 健康，未发现问题（共 {len(pages)} 个页面）。"
        errors = sum(1 for i in issues if i.severity == "error")
        warnings = len(issues) - errors
        lines = [f"Wiki 健康检查（共 {len(pages)} 个页面，发现 {len(issues)} 个问题：{errors} 错误 / {warnings} 警告）："]
        for i in issues:
            tag = "错误" if i.severity == "error" else "警告"
            where = f" [{i.page}]" if i.page else ""
            lines.append(f"[{tag}] {i.category}{where} — {i.detail}")
            lines.append(f"  修复: {i.fix}")
        return "\n".join(lines)
