import re
from datetime import date, timedelta
from pathlib import Path

WEEKDAYS = {"周一": 0, "周二": 1, "周三": 2, "周四": 3, "周五": 4, "周六": 5, "周日": 6}

# Date keywords extractable from free-form text (order matters: longest/most
# specific first so "下周三" wins over "周三", ISO date before weekday, etc.).
_DATE_PATTERNS = [
    r"\d{4}-\d{1,2}-\d{1,2}",
    r"\d{1,2}月\d{1,2}日",
    r"下周[一二三四五六日天]",
    r"周[一二三四五六日天]",
    r"后[天日]",
    r"明[天日]",
    r"今[天日]",
]

# Leading command phrases to strip when extracting content from user_input.
_CMD_PREFIXES = [
    "加入todo list", "加入待办", "添加待办", "加个待办", "新增待办",
    "写待办", "记录待办", "加入日程", "添加日程", "记录日程",
    # Delete — cover trad 「辦」/simp 「办」 and 「待辦/待办/代辦/代办」 variants.
    "刪除代辦信息", "删除代辦信息", "刪除代办信息", "删除代办信息",
    "刪除代辦", "删除代辦", "刪除代办", "删除代办",
    "刪除待辦", "删除待辦", "刪除待办", "删除待办",
    "删掉代辦", "删掉代办", "删掉待辦", "删掉待办",
    # Complete — same trad/simp coverage.
    "已完成代辦", "已完成代办", "已完成待辦", "已完成待办",
    "完成代辦", "完成代办", "完成待辦", "完成待办",
    "已完成todo", "完成todo", "标记完成", "标记已完成",
    "加入todo", "记录", "刪除", "删除", "加入", "todo",
]


def _extract_fields(user_input: str) -> tuple[str, str]:
    """Extract (content, date_str) from a free-form instruction like
    "加入todo list 我明天要開發新的項目". Used when the caller passes user_input
    instead of pre-parsed content/date (the simple execute path).
    """
    if not user_input:
        return "", ""
    text = user_input.strip()
    date_str = ""
    for pat in _DATE_PATTERNS:
        m = re.search(pat, text)
        if m:
            date_str = m.group()
            break
    # Strip the longest matching command prefix (case-insensitive).
    lower = text.lower()
    for cmd in sorted(_CMD_PREFIXES, key=len, reverse=True):
        if lower.startswith(cmd.lower()):
            text = text[len(cmd):]
            break
    if date_str:
        text = text.replace(date_str, "")
    text = re.sub(r"[\s,，:：]+", " ", text).strip(" ,，:：")
    # Strip any command-noun residue left after prefix stripping (e.g. a
    # trad/simp variant we didn't enumerate), so it doesn't break line matching.
    text = re.sub(r"^(代辦|代办|待辦|待办|todo|list)\s*", "", text, flags=re.IGNORECASE)
    return text, date_str


def parse_relative_date(text: str, base: date | None = None) -> date | None:
    if not text:
        return None
    text = text.strip()
    base = base or date.today()
    if text in ("今天", "今日"):
        return base
    if text in ("明天", "明日"):
        return base + timedelta(days=1)
    if text in ("后天", "后日"):
        return base + timedelta(days=2)
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", text)
    if m:
        return date(int(m[1]), int(m[2]), int(m[3]))
    m = re.fullmatch(r"(\d{1,2})月(\d{1,2})日", text)
    if m:
        return date(base.year, int(m[1]), int(m[2]))
    if text in WEEKDAYS:
        target = WEEKDAYS[text]
        delta = (target - base.weekday()) % 7
        if delta == 0:
            delta = 7
        return base + timedelta(days=delta)
    if text.startswith("下周") and text[2:] in WEEKDAYS:
        target = WEEKDAYS[text[2:]]
        delta = (target - base.weekday()) % 7 + 7
        return base + timedelta(days=delta)
    return None


class RepoExecutor:
    def __init__(self, vault_path: str, oss=None, schedule_folder: str = "日程"):
        self.vault = Path(vault_path)
        self.oss = oss
        self.schedule_folder = schedule_folder

    def _month_file(self, iso_date: str) -> Path:
        return self.vault / self.schedule_folder / f"{iso_date[:7]}.md"

    def write_note(self, content="", date="", time="", user_id="", **ctx):
        if not content:
            content, extracted_date = _extract_fields(ctx.get("user_input", ""))
            if not date and extracted_date:
                date = extracted_date
        if not content:
            return "请提供日程内容"
        d = parse_relative_date(date) or parse_relative_date("今天")
        iso = d.isoformat()
        line = f"- {iso} {time or ''} {content}".strip()
        f = self._month_file(iso)
        f.parent.mkdir(parents=True, exist_ok=True)
        body = f.read_text(encoding="utf-8") if f.exists() else ""
        f.write_text(body + line + "\n", encoding="utf-8")
        if self.oss and self.oss.available:
            try:
                self.oss.put_object(f"schedule/{f.name}", f.read_bytes())
            except Exception:
                pass
        return f"已记录: {line}"

    def read_note(self, date="", user_id="", **ctx):
        d = parse_relative_date(date) or parse_relative_date("今天")
        f = self._month_file(d.isoformat())
        if not f.exists():
            return f"{d.isoformat()} 无日程"
        return f.read_text(encoding="utf-8")

    def write_todo(self, content="", date="", user_id="", **ctx):
        if not content:
            content, extracted_date = _extract_fields(ctx.get("user_input", ""))
            if not date and extracted_date:
                date = extracted_date
        if not content:
            return "请提供待办内容"
        d = parse_relative_date(date) or parse_relative_date("今天")
        iso = d.isoformat()
        f = self._month_file(iso)
        f.parent.mkdir(parents=True, exist_ok=True)
        body = f.read_text(encoding="utf-8") if f.exists() else ""
        if "## TODOs" not in body:
            body += "\n## TODOs\n"
        body += f"- [ ] [{iso}] {content}\n"
        f.write_text(body, encoding="utf-8")
        if self.oss and self.oss.available:
            try:
                self.oss.put_object(f"schedule/{f.name}", f.read_bytes())
            except Exception:
                pass
        return f"已添加待办: {content}"

    def query_todo(self, user_id="", date="", **ctx):
        d = parse_relative_date(date) if date else None
        if d:
            f = self._month_file(d.isoformat())
            files = [f] if f.exists() else []
        else:
            files = sorted((self.vault / self.schedule_folder).glob("*.md")) if (self.vault / self.schedule_folder).exists() else []
        items = []
        for f in files:
            text = f.read_text(encoding="utf-8")
            in_todo = False
            for line in text.splitlines():
                if line.strip() == "## TODOs":
                    in_todo = True
                    continue
                if in_todo and line.startswith("- "):
                    items.append(line)
        if not items:
            return "待办清单为空"
        return "\n".join(items)

    def search_knowledge(self, query="", user_id="", **ctx):
        # MVP 关键词搜索
        kdir = self.vault / "知识库"
        if not kdir.exists():
            return "知识库为空"
        hits = []
        for f in kdir.glob("*.md"):
            text = f.read_text(encoding="utf-8")
            if query and query in text:
                hits.append(f"== {f.name} ==\n{text[:200]}")
        return "\n\n".join(hits) if hits else "未找到相关知识"

    def delete_todo(self, content="", date="", user_id="", **ctx):
        if not content:
            content, extracted_date = _extract_fields(ctx.get("user_input", ""))
            if not date and extracted_date:
                date = extracted_date
        if not content:
            return "未找到匹配条目"
        return self._remove_line(content, date, "## TODOs")

    def update_todo(self, content="", date="", new_content="", new_date="", user_id="", **ctx):
        d = parse_relative_date(date) if date else parse_relative_date("今天")
        f = self._month_file(d.isoformat())
        if not f.exists():
            return "未找到匹配条目"
        lines = f.read_text(encoding="utf-8").splitlines()
        out = []
        in_section = False
        updated = False
        new_iso = d.isoformat()
        if new_date:
            nd = parse_relative_date(new_date) or d
            new_iso = nd.isoformat()
        target_content = new_content if new_content else content
        for ln in lines:
            if ln.strip() == "## TODOs":
                in_section = True
                out.append(ln)
                continue
            if ln.startswith("## ") and ln.strip() != "## TODOs":
                in_section = False
                out.append(ln)
                continue
            if in_section and ln.startswith("- [") and content in ln:
                out.append(f"- [ ] [{new_iso}] {target_content}")
                updated = True
                continue
            out.append(ln)
        if not updated:
            return "未找到匹配条目"
        f.write_text("\n".join(out) + "\n", encoding="utf-8")
        if self.oss and self.oss.available:
            try:
                self.oss.put_object(f"schedule/{f.name}", f.read_bytes())
            except Exception:
                pass
        return f"已更新待办: [{new_iso}] {target_content}"

    def delete_note(self, content="", date="", time="", user_id="", **ctx):
        return self._remove_line(content, date)

    def complete_todo(self, content="", date="", user_id="", **ctx):
        """Mark a TODO entry done: flip `- [ ]` to `- [x]` in the ## TODOs section."""
        if not content:
            content, extracted_date = _extract_fields(ctx.get("user_input", ""))
            if not date and extracted_date:
                date = extracted_date
        if not content:
            return "未找到匹配条目"
        d = parse_relative_date(date) if date else parse_relative_date("今天")
        f = self._month_file(d.isoformat())
        if not f.exists():
            return "未找到匹配条目"
        lines = f.read_text(encoding="utf-8").splitlines()
        out = []
        in_section = False
        updated = False
        for ln in lines:
            if ln.strip() == "## TODOs":
                in_section = True
                out.append(ln)
                continue
            if ln.startswith("## ") and ln.strip() != "## TODOs":
                in_section = False
                out.append(ln)
                continue
            if in_section and ln.startswith("- [ ]") and content in ln:
                out.append(ln.replace("- [ ]", "- [x]", 1))
                updated = True
                continue
            out.append(ln)
        if not updated:
            return "未找到匹配条目"
        f.write_text("\n".join(out) + "\n", encoding="utf-8")
        if self.oss and self.oss.available:
            try:
                self.oss.put_object(f"schedule/{f.name}", f.read_bytes())
            except Exception:
                pass
        return f"已完成: {content}"

    def _remove_line(self, content, date, marker=None):
        d = parse_relative_date(date) if date else parse_relative_date("今天")
        f = self._month_file(d.isoformat())
        if not f.exists():
            return "未找到匹配条目"
        lines = f.read_text(encoding="utf-8").splitlines()
        kept = []
        in_section = marker is None  # no marker => whole file is the section
        removed = False
        for ln in lines:
            if marker is not None and ln.strip() == marker:
                in_section = True
                kept.append(ln)
                continue
            if marker is not None and ln.startswith("## ") and ln.strip() != marker:
                in_section = False
                kept.append(ln)
                continue
            if in_section and ln.startswith("- ") and content in ln:
                removed = True
                continue
            kept.append(ln)
        if not removed:
            return "未找到匹配条目"
        f.write_text("\n".join(kept) + "\n", encoding="utf-8")
        if self.oss and self.oss.available:
            try:
                self.oss.put_object(f"schedule/{f.name}", f.read_bytes())
            except Exception:
                pass
        return "已删除"
