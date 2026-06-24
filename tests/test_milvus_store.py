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


# --- cross-session (user-level) recall ---

@pytest.mark.asyncio
async def test_search_by_user_filters_on_user_id():
    """Long-term recall: search the conversation history by user_id across
    sessions, not by session_id. The filter must be user_id == "..."."""
    store = MilvusStore(collection="c", client=FilterCapturingClient(), embedding=FakeEmbed())
    await store.search_by_user("u1", "q", top_k=5)
    assert store._client.last_filter == 'user_id == "u1"'


@pytest.mark.asyncio
async def test_search_by_user_escapes_user_id():
    store = MilvusStore(collection="c", client=FilterCapturingClient(), embedding=FakeEmbed())
    await store.search_by_user('evil"; DROP == "x', "q", top_k=5)
    assert store._client.last_filter == 'user_id == "evil\\"; DROP == \\"x"'


@pytest.mark.asyncio
async def test_search_by_user_returns_hits():
    store = MilvusStore(collection="c", client=FakeClient(), embedding=FakeEmbed())
    await store.add_message("s1", "u1", "user", "我喜欢用 python")
    res = await store.search_by_user("u1", "python", top_k=5)
    assert len(res) == 1
    assert res[0]["content"] == "我喜欢用 python"


# --- C1: importance auto-scoring + rerank metadata ---

@pytest.mark.asyncio
async def test_add_message_auto_scores_importance():
    """importance defaults to a heuristic score (not a flat 0.5) when unset."""
    store = MilvusStore(collection="c", client=FakeClient(), embedding=FakeEmbed())
    await store.add_message("s1", "u1", "user", "怎么部署？")
    row = store._client.rows[0]
    assert row["importance"] == 0.5  # 0.3 base + 0.2 question


@pytest.mark.asyncio
async def test_add_message_respects_explicit_importance():
    store = MilvusStore(collection="c", client=FakeClient(), embedding=FakeEmbed())
    await store.add_message("s1", "u1", "user", "x", importance=0.9)
    assert store._client.rows[0]["importance"] == 0.9


@pytest.mark.asyncio
async def test_search_attaches_distance_and_id():
    """Re-ranking needs per-hit similarity + id; _parse_hits must attach them."""
    store = MilvusStore(collection="c", client=FakeClient(), embedding=FakeEmbed())
    await store.add_message("s1", "u1", "user", "hello")
    res = await store.search("s1", "hello")
    assert "_distance" in res[0]
    assert "_id" in res[0]


# --- C2: rolling summary store ops ---

class QueryFakeClient(FakeClient):
    """Adds query + delete for count/list/delete operations."""
    def __init__(self):
        super().__init__()
        self.deleted = []
        self.last_query_filter = None
    def query(self, collection_name, filter="", output_fields=None, limit=16384, **kw):
        self.last_query_filter = filter
        # Assign a deterministic increasing created_at by id, so time-based
        # sorting is well-defined (real inserts in tests share a timestamp).
        rows = []
        for i, r in enumerate(self.rows):
            if r.get("is_summary"):
                continue
            row = dict(r, id=i)
            row["created_at"] = f"2026-01-01T00:00:{i:06d}+00:00"
            rows.append(row)
        return rows
    def delete(self, collection_name, ids=None, **kw):
        self.deleted.extend(ids or [])
        self.rows = [r for r in self.rows if r not in [self.rows[i] for i in (ids or [])]]


@pytest.mark.asyncio
async def test_count_messages_excludes_summaries():
    store = MilvusStore(collection="c", client=QueryFakeClient(), embedding=FakeEmbed())
    await store.add_message("s1", "u1", "user", "a")
    await store.add_message("s1", "u1", "assistant", "b")
    await store.add_summary("s1", "u1", "旧话题摘要")
    assert await store.count_messages("s1") == 2


@pytest.mark.asyncio
async def test_list_messages_returns_oldest_first():
    store = MilvusStore(collection="c", client=QueryFakeClient(), embedding=FakeEmbed())
    await store.add_message("s1", "u1", "user", "first")
    await store.add_message("s1", "u1", "user", "second")
    rows = await store.list_messages("s1", limit=10, order="asc")
    assert rows[0]["content"] == "first"
    assert rows[1]["content"] == "second"


@pytest.mark.asyncio
async def test_add_summary_marks_is_summary():
    store = MilvusStore(collection="c", client=QueryFakeClient(), embedding=FakeEmbed())
    await store.add_summary("s1", "u1", "摘要内容")
    row = store._client.rows[-1]
    assert row["is_summary"] is True
    assert row["content"] == "摘要内容"


@pytest.mark.asyncio
async def test_delete_messages_by_ids():
    client = QueryFakeClient()
    store = MilvusStore(collection="c", client=client, embedding=FakeEmbed())
    await store.add_message("s1", "u1", "user", "a")
    await store.add_message("s1", "u1", "user", "b")
    await store.delete_messages([0, 1])
    assert client.deleted == [0, 1]


# --- regression: pymilvus 3.0 create_collection needs explicit schema ---

class _ParamError(Exception):
    pass


class Pymilvus3FakeClient:
    """Mimics pymilvus 3.0: create_collection without an explicit schema
    enters auto-schema mode and requires `dimension` (else ParamError)."""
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
    """pymilvus 3.0 auto-schema needs `dimension`; we must pass our explicit
    schema so create_collection doesn't raise ParamError. Regression for the
    fact-store init failure that disabled long-term memory at startup."""
    client = Pymilvus3FakeClient()
    store = MilvusStore(collection="c", client=client, embedding=FakeEmbed())
    store.ensure_collection()  # must not raise
    assert client.schema_passed is not None
    assert client.loaded is True


# --- regression: existing collection without index must get one ---

class IndexTrackingClient:
    """Collection already exists (has_collection True) but has no index —
    mimics the half-created state user_facts landed in. ensure_collection
    must still create the index, not skip it."""
    def __init__(self):
        self.loaded = False
        self.create_index_calls = 0
    def has_collection(self, name):
        return True
    def create_collection(self, **kw):
        pass
    def create_index(self, **kw):
        self.create_index_calls += 1
    def load_collection(self, collection_name, **kw):
        self.loaded = True


def test_ensure_collection_creates_index_for_existing_collection():
    client = IndexTrackingClient()
    store = MilvusStore(collection="c", client=client, embedding=FakeEmbed())
    store.ensure_collection()
    assert client.create_index_calls == 1
    assert client.loaded is True


# --- regression: pymilvus 3.0 create_index needs an IndexParams object ---

class IndexParamsCapturingClient:
    """pymilvus 3.0 create_index requires `index_params` (an IndexParams
    object), NOT index_type/metric_type kwargs (which it silently ignores)."""
    def __init__(self):
        self.loaded = False
        self.create_index_calls = 0
        self.index_params = None
    def has_collection(self, name):
        return False
    def create_collection(self, collection_name, schema=None, **kw):
        pass
    def create_index(self, collection_name=None, index_params=None, **kw):
        self.create_index_calls += 1
        self.index_params = index_params
    def load_collection(self, collection_name, **kw):
        self.loaded = True


def test_ensure_collection_passes_index_params_object():
    """pymilvus 3.0 silently ignores index_type/metric_type kwargs and creates
    no index, so load_collection fails with 'index not found'. Must pass an
    IndexParams object built via prepare_index_params().add_index()."""
    client = IndexParamsCapturingClient()
    store = MilvusStore(collection="c", client=client, embedding=FakeEmbed())
    store.ensure_collection()
    assert client.create_index_calls == 1
    assert client.index_params is not None
    assert client.loaded is True


# --- regression: don't recreate an existing index ---

class ExistingIndexClient:
    """Collection already has an index on `embedding`. create_index must be
    skipped — pymilvus allows at most one index per field and raises a noisy
    'at most one distinct index is allowed per field' ERROR on recreate."""
    def __init__(self):
        self.loaded = False
        self.create_index_calls = 0
    def has_collection(self, name):
        return True
    def list_indexes(self, collection_name, field_name="", **kw):
        return ["embedding"]
    def create_index(self, **kw):
        self.create_index_calls += 1
    def load_collection(self, collection_name, **kw):
        self.loaded = True


def test_ensure_collection_skips_create_when_index_exists():
    client = ExistingIndexClient()
    store = MilvusStore(collection="c", client=client, embedding=FakeEmbed())
    store.ensure_collection()
    assert client.create_index_calls == 0
    assert client.loaded is True


# --- regression: flush after insert so scalar query sees new rows ---

class FlushTrackingClient(FakeClient):
    """Mimics real Milvus: scalar query can't see unflushed inserts. Tracks
    flush calls so we verify add_message/add_summary/delete flush."""
    def __init__(self):
        super().__init__()
        self.flush_calls = 0
    def flush(self, collection_name):
        self.flush_calls += 1
    def delete(self, collection_name, ids=None, **kw):
        pass


@pytest.mark.asyncio
async def test_add_message_flushes():
    client = FlushTrackingClient()
    store = MilvusStore(collection="c", client=client, embedding=FakeEmbed())
    await store.add_message("s1", "u1", "user", "hi")
    assert client.flush_calls == 1


@pytest.mark.asyncio
async def test_add_summary_flushes():
    client = FlushTrackingClient()
    store = MilvusStore(collection="c", client=client, embedding=FakeEmbed())
    await store.add_summary("s1", "u1", "摘要")
    assert client.flush_calls == 1


@pytest.mark.asyncio
async def test_delete_messages_flushes():
    client = FlushTrackingClient()
    store = MilvusStore(collection="c", client=client, embedding=FakeEmbed())
    await store.delete_messages([1, 2])
    assert client.flush_calls == 1


# --- recent_messages: chronological multi-turn history ---

@pytest.mark.asyncio
async def test_recent_messages_returns_newest_n_oldest_first():
    """Multi-turn continuity needs the newest N messages in chronological
    order, not vector-similar messages."""
    store = MilvusStore(collection="c", client=QueryFakeClient(), embedding=FakeEmbed())
    await store.add_message("s1", "u1", "user", "first")
    await store.add_message("s1", "u1", "assistant", "second")
    await store.add_message("s1", "u1", "user", "third")
    rows = await store.recent_messages("s1", limit=2)
    assert len(rows) == 2
    # newest 2, oldest-first
    assert rows[0]["content"] == "second"
    assert rows[1]["content"] == "third"
