import pytest
from agents.executor.memory import MemoryExecutor


class FakeStore:
    def __init__(self):
        self.added = []
    async def add_message(self, *a, **k):
        self.added.append(a)
    async def search(self, sid, q, top_k=5):
        return [f"hit:{q}"]


@pytest.mark.asyncio
async def test_store_and_recall():
    s = FakeStore()
    m = MemoryExecutor(store=s)
    await m.store(session_id="s1", user_id="u1", content="hi")
    assert s.added
    out = await m.recall(session_id="s1", query="hi")
    assert "hit:hi" in out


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
