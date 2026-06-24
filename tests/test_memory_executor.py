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
