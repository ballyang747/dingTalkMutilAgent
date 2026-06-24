import pytest
from agents.memory.milvus_store import MilvusStore


class FakeEmbed:
    async def embed(self, text):
        return [len(text) * 0.1, 0.0]


class FakeClient:
    def __init__(self):
        self.rows = []
        self.loaded = False
    def has_collection(self, name):
        return False
    def create_collection(self, **kw):
        self.coll = kw["collection_name"]
    def create_index(self, **kw):
        pass
    def load_collection(self, collection_name, **kw):
        self.loaded = True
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


class DataCapturingClient(FakeClient):
    def __init__(self):
        super().__init__()
        self.last_data = None
    def search(self, collection_name, data, **kw):
        self.last_data = data
        return super().search(collection_name, data, **kw)


@pytest.mark.asyncio
async def test_search_passes_data_as_list_of_vectors():
    """pymilvus 3.0's MilvusClient.search requires `data` to be a list of
    vectors (data=[vec]), not a bare vector — otherwise it raises
    ParamError "search_data value [...] is illegal"."""
    store = MilvusStore(collection="conversations", client=DataCapturingClient(), embedding=FakeEmbed())
    await store.search("s1", "q", top_k=5)
    emb = await FakeEmbed().embed("q")
    assert store._client.last_data == [emb], (
        f"expected data=[vec] (nested), got data={store._client.last_data!r}"
    )


def test_ensure_collection_loads_collection():
    """A loaded collection is required for search to return sealed-segment data;
    ensure_collection must call load_collection after creating/ensuring it."""
    store = MilvusStore(collection="conversations", client=FakeClient(), embedding=FakeEmbed())
    store.ensure_collection()
    assert store._client.loaded is True


def test_ensure_collection_loads_existing_collection():
    """When the collection already exists, ensure_collection must still load it."""
    class ExistingClient(FakeClient):
        def has_collection(self, name):
            return True
    client = ExistingClient()
    MilvusStore(collection="conversations", client=client, embedding=FakeEmbed()).ensure_collection()
    assert client.loaded is True


class DictHitClient(FakeClient):
    """Mimics pymilvus 3.0 MilvusClient.search return: a list of lists of
    Hit-like dicts with an 'entity' key (not (id, dist, fields) tuples)."""
    def search(self, collection_name, data, **kw):
        return [[{"id": 1, "distance": 0.1, "entity": {"content": "hello", "role": "user"}}]]


@pytest.mark.asyncio
async def test_search_parses_pymilvus3_dict_hits():
    store = MilvusStore(collection="c", client=DictHitClient(), embedding=FakeEmbed())
    res = await store.search("s1", "q", top_k=5)
    assert len(res) == 1
    assert res[0]["content"] == "hello"
    assert res[0]["role"] == "user"
