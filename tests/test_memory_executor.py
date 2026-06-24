import pytest
from agents.executor.memory import MemoryExecutor


class FakeStore:
    """Test double matching MilvusStore.search's contract: list of dicts
    with content/role (and optionally created_at)."""
    def __init__(self):
        self.added = []
    async def add_message(self, *a, **k):
        self.added.append(a)
    async def search(self, sid, q, top_k=5):
        return [{"content": f"hit:{q}", "role": "user"}]


@pytest.mark.asyncio
async def test_store_and_recall():
    s = FakeStore()
    m = MemoryExecutor(store=s)
    await m.store(session_id="s1", user_id="u1", content="hi")
    assert s.added
    out = await m.recall(session_id="s1", query="hi")
    assert isinstance(out, str)
    assert "hit:hi" in out
    # role-marked, not a raw dict repr
    assert "[用户]" in out
    assert "{" not in out


@pytest.mark.asyncio
async def test_store_disabled():
    m = MemoryExecutor(store=None)
    assert "未启用" in await m.store(content="hi")
    assert await m.recall(query="hi") == ""


@pytest.mark.asyncio
async def test_recall_absorbs_step_kwarg():
    s = FakeStore()
    m = MemoryExecutor(store=s)
    out = await m.recall(session_id="s1", query="hi", step="x")
    assert "hit:hi" in out


@pytest.mark.asyncio
async def test_recall_empty_when_no_hits():
    class EmptyStore:
        async def add_message(self, *a, **k):
            pass
        async def search(self, sid, q, top_k=5):
            return []
    m = MemoryExecutor(store=EmptyStore())
    out = await m.recall(session_id="s1", query="hi")
    assert out == ""


# --- long-term facts (store_fact / recall_facts) ---

class FakeFactStore:
    def __init__(self):
        self.facts = []
    async def add_fact(self, user_id, content, kind="general"):
        self.facts.append({"user_id": user_id, "content": content, "kind": kind})
    async def search_facts(self, user_id, query, top_k=5):
        return [{"content": f["content"], "kind": f["kind"]} for f in self.facts]


@pytest.mark.asyncio
async def test_store_fact_strips_remember_prefix():
    fs = FakeFactStore()
    m = MemoryExecutor(store=None, fact_store=fs)
    msg = await m.store_fact(user_id="u1", user_input="记住我喜欢用 python")
    assert "已记住" in msg or "记住" in msg
    assert fs.facts[0]["content"] == "我喜欢用 python"


@pytest.mark.asyncio
async def test_store_fact_disabled_without_fact_store():
    m = MemoryExecutor(store=None, fact_store=None)
    out = await m.store_fact(user_id="u1", user_input="记住X")
    assert "未启用" in out


@pytest.mark.asyncio
async def test_recall_facts_returns_formatted_string():
    fs = FakeFactStore()
    m = MemoryExecutor(store=None, fact_store=fs)
    await m.store_fact(user_id="u1", user_input="记住我喜欢用 python")
    out = await m.recall_facts(user_id="u1", query="python")
    assert isinstance(out, str)
    assert "我喜欢用 python" in out
    assert "{" not in out


@pytest.mark.asyncio
async def test_recall_facts_empty_when_no_facts():
    m = MemoryExecutor(store=None, fact_store=FakeFactStore())
    out = await m.recall_facts(user_id="u1", query="anything")
    assert out == ""

