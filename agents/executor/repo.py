import re
from datetime import date, timedelta
from pathlib import Path

WEEKDAYS = {"周一": 0, "周二": 1, "周三": 2, "周四": 3, "周五": 4, "周六": 5, "周日": 6}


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
        d = parse_relative_date(date) or parse_relative_date("今天")
        iso = d.isoformat()
        f = self._month_file(iso)
        f.parent.mkdir(parents=True, exist_ok=True)
        body = f.read_text(encoding="utf-8") if f.exists() else ""
        if "## TODOs" not in body:
            body += "\n## TODOs\n"
        body += f"- [{iso}] {content}\n"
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
                out.append(f"- [{new_iso}] {target_content}")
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
