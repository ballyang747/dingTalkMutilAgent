import pytest
from agents.memory.milvus_store import MilvusStore


class FakeEmbed:
    async def embed(self, text):
        return [len(text) * 0.1, 0.0]


class FakeClient:
    def __init__(self):
        self.rows = []
    def has_collection(self, name):
        return False
    def create_collection(self, **kw):
        self.coll = kw["collection_name"]
    def create_index(self, **kw):
        pass
    def insert(self, collection_name, data):
        self.rows.extend(data)
    def search(self, collection_name, data, **kw):
        # 返回 [(id, distance, {fields})]
        return [[(i, 0.1, {"content": r["content"], "role": r["role"]}) for i, r in enumerate(self.rows)]]


@pytest.mark.asyncio
async def test_add_and_search():
    store = MilvusStore(collection="conversations", client=FakeClient(), embedding=FakeEmbed())
    store.ensure_collection()
    await store.add_message("s1", "u1", "user", "hello world")
    res = await store.search("s1", "hello", top_k=5)
    assert len(res) == 1
    assert res[0]["content"] == "hello world"


class FilterCapturingClient(FakeClient):
    def __init__(self):
        super().__init__()
        self.last_filter = None
    def search(self, collection_name, data, **kw):
        self.last_filter = kw.get("filter")
        return super().search(collection_name, data, **kw)


@pytest.mark.asyncio
async def test_search_escapes_session_id_in_filter():
    """A session_id containing a quote/backslash must not break the filter literal."""
    store = MilvusStore(collection="conversations", client=FilterCapturingClient(), embedding=FakeEmbed())
    await store.search('evil"; DROP == "x', "q", top_k=5)
    # the quote is escaped, so the filter stays a single balanced literal
    assert store._client.last_filter == 'session_id == "evil\\"; DROP == \\"x"'
