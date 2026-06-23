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
