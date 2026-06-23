import pytest
from agents.memory.embedding import EmbeddingService


class FakeClient:
    def __init__(self):
        self.calls = 0
    async def create(self, model, input):
        self.calls += 1
        return {"data": [{"embedding": [0.1, 0.2, 0.3]} for _ in input]}


@pytest.mark.asyncio
async def test_embed_single():
    svc = EmbeddingService(api_key="x", base="x", model="m", client=FakeClient())
    v = await svc.embed("hello")
    assert v == [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_embed_batch():
    fake = FakeClient()
    svc = EmbeddingService(api_key="x", base="x", model="m", client=fake)
    vs = await svc.embed_batch(["a", "b"])
    assert len(vs) == 2
    assert fake.calls == 1
