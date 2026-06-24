"""Tests for UserFactStore — long-term, user-scoped facts (preferences,
background, skills) stored separately from conversation messages."""
import pytest
from agents.memory.user_fact_store import UserFactStore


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
        return [[(i, 0.1, {"content": r["content"], "kind": r["kind"]})
                 for i, r in enumerate(self.rows)]]


@pytest.mark.asyncio
async def test_add_and_search_fact():
    fs = UserFactStore(collection="user_facts", client=FakeClient(), embedding=FakeEmbed())
    fs.ensure_collection()
    await fs.add_fact("u1", "偏好用 python 写脚本", kind="preference")
    res = await fs.search_facts("u1", "python", top_k=5)
    assert len(res) == 1
    assert res[0]["content"] == "偏好用 python 写脚本"
    assert res[0]["kind"] == "preference"


def test_ensure_collection_loads():
    client = FakeClient()
    UserFactStore(collection="user_facts", client=client, embedding=FakeEmbed()).ensure_collection()
    assert client.loaded is True


class FilterCapturingClient(FakeClient):
    def __init__(self):
        super().__init__()
        self.last_filter = None
    def search(self, collection_name, data, **kw):
        self.last_filter = kw.get("filter")
        return super().search(collection_name, data, **kw)


@pytest.mark.asyncio
async def test_search_facts_filters_on_user_id():
    fs = UserFactStore(collection="user_facts", client=FilterCapturingClient(), embedding=FakeEmbed())
    await fs.search_facts("u1", "q", top_k=5)
    assert fs._client.last_filter == 'user_id == "u1"'


@pytest.mark.asyncio
async def test_search_facts_escapes_user_id():
    fs = UserFactStore(collection="user_facts", client=FilterCapturingClient(), embedding=FakeEmbed())
    await fs.search_facts('evil"; DROP == "x', "q", top_k=5)
    assert fs._client.last_filter == 'user_id == "evil\\"; DROP == \\"x"'


class DictHitClient(FakeClient):
    def search(self, collection_name, data, **kw):
        return [[{"id": 1, "distance": 0.1,
                  "entity": {"content": "喜欢深色主题", "kind": "preference"}}]]


@pytest.mark.asyncio
async def test_search_facts_parses_pymilvus3_dict_hits():
    fs = UserFactStore(collection="user_facts", client=DictHitClient(), embedding=FakeEmbed())
    res = await fs.search_facts("u1", "q", top_k=5)
    assert res[0]["content"] == "喜欢深色主题"
    assert res[0]["kind"] == "preference"


# --- regression: pymilvus 3.0 create_collection needs explicit schema ---

class _ParamError(Exception):
    pass


class Pymilvus3FactClient:
    def __init__(self):
        self.loaded = False
        self.schema_passed = None
    def has_collection(self, name):
        return False
    def create_collection(self, collection_name, schema=None, dimension=None, **kw):
        if schema is None:
            raise _ParamError("missing required argument: [dimension]")
        self.schema_passed = schema
    def create_index(self, **kw):
        pass
    def load_collection(self, collection_name, **kw):
        self.loaded = True


def test_ensure_collection_passes_explicit_schema():
    client = Pymilvus3FactClient()
    fs = UserFactStore(collection="user_facts", client=client, embedding=FakeEmbed())
    fs.ensure_collection()  # must not raise
    assert client.schema_passed is not None
    assert client.loaded is True
