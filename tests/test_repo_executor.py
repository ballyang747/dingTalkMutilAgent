from datetime import date, timedelta
from agents.executor.repo import parse_relative_date, RepoExecutor


def test_relative_today(today=None):
    # 用 monkeypatch 的固定日期见下
    assert parse_relative_date("明天", base=date(2026, 6, 23)) == date(2026, 6, 24)


def test_relative_after_tomorrow():
    assert parse_relative_date("后天", base=date(2026, 6, 23)) == date(2026, 6, 25)


def test_relative_monday():
    # 2026-06-23 是周二；下周一 = 2026-06-29
    assert parse_relative_date("周一", base=date(2026, 6, 23)) == date(2026, 6, 29)


def test_iso_date():
    assert parse_relative_date("2026-07-01") == date(2026, 7, 1)


def test_invalid_returns_none():
    assert parse_relative_date("乱七八糟") is None


def test_write_note_creates_file(tmp_path):
    ex = RepoExecutor(vault_path=str(tmp_path), oss=None)
    ex.write_note(content="开会", date="2026-06-23", time="10:00", user_id="u1")
    text = (tmp_path / "日程" / "2026-06.md").read_text(encoding="utf-8")
    assert "- 2026-06-23 10:00 开会" in text


def test_query_todo_empty(tmp_path):
    ex = RepoExecutor(vault_path=str(tmp_path), oss=None)
    assert "为空" in ex.query_todo(user_id="u1") or "无" in ex.query_todo(user_id="u1")


def test_write_then_query_todo(tmp_path):
    ex = RepoExecutor(vault_path=str(tmp_path), oss=None)
    ex.write_todo(content="买牛奶", date="2026-06-23", user_id="u1")
    out = ex.query_todo(user_id="u1")
    assert "买牛奶" in out


def test_repo_methods_absorb_extra_ctx(tmp_path):
    from agents.executor.repo import RepoExecutor
    ex = RepoExecutor(vault_path=str(tmp_path), oss=None)
    extra = dict(step=object(), results={}, action="X", session_id="s", user_input="hi")
    # each call must not raise TypeError from extra kwargs
    ex.write_note(content="x", date="2026-06-23", time="10:00", user_id="u1", **extra)
    ex.write_todo(content="t", date="2026-06-23", user_id="u1", **extra)
    assert "x" in ex.read_note(date="2026-06-23", user_id="u1", **extra)
    assert isinstance(ex.query_todo(user_id="u1", **extra), str)
    assert isinstance(ex.delete_todo(content="nope", date="2026-06-23", user_id="u1", **extra), str)
    assert isinstance(ex.update_todo(content="nope", date="2026-06-23", user_id="u1", **extra), str)
    assert isinstance(ex.delete_note(content="nope", date="2026-06-23", user_id="u1", **extra), str)


def test_delete_todo_only_removes_from_todos_section(tmp_path):
    from agents.executor.repo import RepoExecutor
    ex = RepoExecutor(vault_path=str(tmp_path), oss=None)
    ex.write_note(content="买牛奶", date="2026-06-23", time="10:00", user_id="u1")
    ex.write_todo(content="买牛奶", date="2026-06-23", user_id="u1")
    ex.delete_todo(content="买牛奶", date="2026-06-23", user_id="u1")
    text = (tmp_path / "日程" / "2026-06.md").read_text(encoding="utf-8")
    # the schedule note must survive; only the TODO line removed
    assert "10:00 买牛奶" in text
    assert "[2026-06-23] 买牛奶" not in text


def test_delete_todo_no_match_returns_message(tmp_path):
    from agents.executor.repo import RepoExecutor
    ex = RepoExecutor(vault_path=str(tmp_path), oss=None)
    ex.write_todo(content="real", date="2026-06-23", user_id="u1")
    assert ex.delete_todo(content="nope", date="2026-06-23", user_id="u1") == "未找到匹配条目"


def test_update_todo_changes_content(tmp_path):
    from agents.executor.repo import RepoExecutor
    ex = RepoExecutor(vault_path=str(tmp_path), oss=None)
    ex.write_todo(content="买牛奶", date="2026-06-23", user_id="u1")
    ex.update_todo(content="买牛奶", date="2026-06-23", new_content="买酸奶", user_id="u1")
    out = ex.query_todo(user_id="u1")
    assert "买酸奶" in out
    assert "[2026-06-23] 买牛奶" not in out


def test_update_todo_no_match(tmp_path):
    from agents.executor.repo import RepoExecutor
    ex = RepoExecutor(vault_path=str(tmp_path), oss=None)
    ex.write_todo(content="real", date="2026-06-23", user_id="u1")
    assert ex.update_todo(content="nope", date="2026-06-23", user_id="u1") == "未找到匹配条目"


# --- write_todo / write_note fallback: extract content+date from user_input ---

def test_extract_fields_strips_command_and_date():
    from agents.executor.repo import _extract_fields
    content, date_str = _extract_fields("加入todo list 我明天要開發新的項目")
    assert date_str == "明天"
    assert "開發新的項目" in content
    assert "加入todo" not in content
    assert "明天" not in content


def test_extract_fields_iso_date():
    from agents.executor.repo import _extract_fields
    content, date_str = _extract_fields("记录 2026-07-01 完成报告")
    assert date_str == "2026-07-01"
    assert content == "完成报告"


def test_extract_fields_no_date():
    from agents.executor.repo import _extract_fields
    content, date_str = _extract_fields("加入待办 买牛奶")
    assert date_str == ""
    assert content == "买牛奶"


def test_write_todo_extracts_from_user_input_when_content_empty(tmp_path):
    """The simple execute path passes user_input (not pre-parsed content/date);
    write_todo must extract content + relative date from it."""
    from agents.executor.repo import RepoExecutor
    from datetime import date, timedelta
    ex = RepoExecutor(vault_path=str(tmp_path), schedule_folder="日程")
    msg = "已添加待办" in ex.write_todo(user_input="加入todo list 我明天要開發新的項目", user_id="u1")
    assert msg
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    f = tmp_path / "日程" / f"{tomorrow[:7]}.md"
    assert f.exists()
    body = f.read_text(encoding="utf-8")
    assert f"- [ ] [{tomorrow}]" in body
    assert "開發新的項目" in body


# --- A: checkbox template for todos ---

def test_write_todo_uses_checkbox_template(tmp_path):
    from agents.executor.repo import RepoExecutor
    ex = RepoExecutor(vault_path=str(tmp_path), schedule_folder="日程")
    ex.write_todo(content="開發新的項目", date="2026-06-25", user_id="u1")
    body = (tmp_path / "日程" / "2026-06.md").read_text(encoding="utf-8")
    assert "- [ ] [2026-06-25] 開發新的項目" in body


def test_complete_todo_marks_done(tmp_path):
    from agents.executor.repo import RepoExecutor
    ex = RepoExecutor(vault_path=str(tmp_path), schedule_folder="日程")
    ex.write_todo(content="買牛奶", date="2026-06-23", user_id="u1")
    msg = ex.complete_todo(content="買牛奶", date="2026-06-23", user_id="u1")
    assert "完成" in msg
    body = (tmp_path / "日程" / "2026-06.md").read_text(encoding="utf-8")
    assert "- [x] [2026-06-23] 買牛奶" in body
    assert "- [ ] [2026-06-23] 買牛奶" not in body


def test_complete_todo_no_match(tmp_path):
    from agents.executor.repo import RepoExecutor
    ex = RepoExecutor(vault_path=str(tmp_path), schedule_folder="日程")
    ex.write_todo(content="real", date="2026-06-23", user_id="u1")
    assert ex.complete_todo(content="nope", date="2026-06-23", user_id="u1") == "未找到匹配条目"


def test_complete_todo_only_affects_todos_section(tmp_path):
    from agents.executor.repo import RepoExecutor
    ex = RepoExecutor(vault_path=str(tmp_path), schedule_folder="日程")
    ex.write_note(content="買牛奶", date="2026-06-23", time="10:00", user_id="u1")
    ex.write_todo(content="買牛奶", date="2026-06-23", user_id="u1")
    ex.complete_todo(content="買牛奶", date="2026-06-23", user_id="u1")
    body = (tmp_path / "日程" / "2026-06.md").read_text(encoding="utf-8")
    # schedule note untouched (no checkbox to flip)
    assert "- 2026-06-23 10:00 買牛奶" in body
    assert "- [x] [2026-06-23] 買牛奶" in body


# --- Chinese month-day date + delete/complete extraction ---

def test_relative_chinese_month_day():
    assert parse_relative_date("6月27日", base=date(2026, 6, 23)) == date(2026, 6, 27)


def test_extract_fields_chinese_date_and_delete_cmd():
    from agents.executor.repo import _extract_fields
    content, date_str = _extract_fields("刪除代辦信息 6月27日要和aa哥開會")
    assert date_str == "6月27日"
    assert "aa哥開會" in content
    assert "刪除" not in content


def test_extract_fields_bare_traditional_delete_prefix():
    """Bare '刪除代辦' (trad, no 信息) must strip cleanly so the leftover
    '代辦' noun doesn't break line matching. Regression for the bug where
    only the 2-char '刪除' matched, yielding content='代辦 要和aa哥開會'."""
    from agents.executor.repo import _extract_fields
    content, date_str = _extract_fields("刪除代辦 6月27日要和aa哥開會")
    assert date_str == "6月27日"
    assert "代辦" not in content
    assert "aa哥開會" in content


def test_delete_todo_bare_traditional_prefix_matches(tmp_path):
    from agents.executor.repo import RepoExecutor
    ex = RepoExecutor(vault_path=str(tmp_path), schedule_folder="日程")
    ex.write_todo(content="6月27日要和aa哥開會", date="2026-06-27", user_id="u1")
    msg = ex.delete_todo(user_input="刪除代辦 6月27日要和aa哥開會", user_id="u1")
    assert msg == "已删除"
    body = (tmp_path / "日程" / "2026-06.md").read_text(encoding="utf-8")
    assert "aa哥開會" not in body


def test_delete_todo_extracts_from_user_input(tmp_path):
    from agents.executor.repo import RepoExecutor
    ex = RepoExecutor(vault_path=str(tmp_path), schedule_folder="日程")
    # pre-existing entry stored under today (the old buggy write)
    ex.write_todo(content="6月27日要和aa哥開會", date="2026-06-24", user_id="u1")
    msg = ex.delete_todo(user_input="刪除代辦信息 6月27日要和aa哥開會", user_id="u1")
    assert "刪除" in msg or "已" in msg
    body = (tmp_path / "日程" / "2026-06.md").read_text(encoding="utf-8")
    assert "aa哥開會" not in body


def test_complete_todo_extracts_from_user_input(tmp_path):
    from agents.executor.repo import RepoExecutor
    ex = RepoExecutor(vault_path=str(tmp_path), schedule_folder="日程")
    ex.write_todo(content="買牛奶", date="2026-06-23", user_id="u1")
    msg = ex.complete_todo(user_input="完成待办 買牛奶", user_id="u1")
    assert "完成" in msg
    body = (tmp_path / "日程" / "2026-06.md").read_text(encoding="utf-8")
    assert "- [x] [2026-06-23] 買牛奶" in body


def test_complete_todo_strips_done_prefix(tmp_path):
    """'已完成todo X' must route to complete (not write) and match the stored X."""
    from agents.executor.repo import RepoExecutor, _extract_fields
    content, date_str = _extract_fields("已完成todo 6月27日要和aa哥開會")
    assert "已完成todo" not in content
    assert "aa哥開會" in content
    ex = RepoExecutor(vault_path=str(tmp_path), schedule_folder="日程")
    ex.write_todo(content="6月27日要和aa哥開會", date="2026-06-24", user_id="u1")
    msg = ex.complete_todo(user_input="已完成todo 6月27日要和aa哥開會", user_id="u1")
    assert "完成" in msg
    body = (tmp_path / "日程" / "2026-06.md").read_text(encoding="utf-8")
    assert "- [x] [2026-06-24] 6月27日要和aa哥開會" in body
