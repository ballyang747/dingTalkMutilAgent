"""Tests for the shared memory-recall formatter.

The formatter turns raw Milvus hit dicts (content/role/created_at) into a
role-marked, deduped, time-sorted string used both by the `recall` tool and
by graph build_context. Keeping it a pure function lets us unit-test it
without Milvus.
"""
from agents.memory import format_history, format_facts, is_duplicate_fact


def test_format_history_marks_roles():
    items = [
        {"content": "你好", "role": "user"},
        {"content": "您好，有什么可以帮您？", "role": "assistant"},
    ]
    out = format_history(items)
    assert "[用户] 你好" in out
    assert "[助手] 您好，有什么可以帮您？" in out


def test_format_history_dedupes_same_role_content():
    items = [
        {"content": "查天气", "role": "user"},
        {"content": "查天气", "role": "user"},
    ]
    out = format_history(items)
    assert out.count("查天气") == 1


def test_format_history_sorts_by_created_at_ascending():
    # newest inserted first (unsorted input); output must be chronological
    items = [
        {"content": "later", "role": "assistant", "created_at": "2026-06-24T10:00:00+00:00"},
        {"content": "earlier", "role": "user", "created_at": "2026-06-24T09:00:00+00:00"},
    ]
    out = format_history(items)
    assert out.index("earlier") < out.index("later")


def test_format_history_skips_empty_content():
    items = [
        {"content": "", "role": "user"},
        {"content": "keep", "role": "user"},
    ]
    out = format_history(items)
    assert "keep" in out
    assert out.count("[用户]") == 1


def test_format_history_handles_missing_role_and_created_at():
    # Real hits always carry role/created_at, but the formatter must not crash
    # on partial dicts (e.g. legacy rows or fakes that omit fields).
    out = format_history([{"content": "bare"}])
    assert "bare" in out


# --- fact formatting + dedup (long-term memory) ---

def test_format_facts_marks_each():
    facts = [{"content": "喜欢用 python", "kind": "preference"},
             {"content": "角色是後端工程師", "kind": "profile"}]
    out = format_facts(facts)
    assert "[长期记忆] 喜欢用 python" in out
    assert "[长期记忆] 角色是後端工程師" in out


def test_format_facts_skips_empty():
    out = format_facts([{"content": ""}, {"content": "keep"}])
    assert "keep" in out
    assert out.count("[长期记忆]") == 1


def test_format_facts_handles_strings():
    out = format_facts(["bare fact"])
    assert "[长期记忆] bare fact" in out


def test_is_duplicate_exact_match():
    assert is_duplicate_fact("喜欢 python", [{"content": "喜欢 python"}]) is True


def test_is_duplicate_substring_either_direction():
    # new is substring of existing
    assert is_duplicate_fact("喜欢 python", [{"content": "我喜欢 python 写脚本"}]) is True
    # existing is substring of new
    assert is_duplicate_fact("我喜欢 python 写脚本", [{"content": "喜欢 python"}]) is True


def test_is_duplicate_distinct_fact():
    assert is_duplicate_fact("喜欢 python", [{"content": "角色是工程師"}]) is False


def test_is_duplicate_empty_new_is_duplicate():
    assert is_duplicate_fact("", [{"content": "anything"}]) is True
