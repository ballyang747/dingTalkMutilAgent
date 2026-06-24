"""Milvus-backed memory store for conversation messages.

Provides an idempotent ``ensure_collection`` plus async ``add_message`` /
``search`` over a Milvus collection. ``client`` and ``embedding`` are
injectable so unit tests can pass a fake client/embedding (no real Milvus
required).
"""
import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


def _escape_filter_value(value: str) -> str:
    """Escape backslash and double-quote for a Milvus filter string literal.

    session_id originates from the DingTalk conversation id (external input),
    so it must not be able to break out of the quoted filter expression.
    """
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


def _parse_hits(results) -> list:
    """Normalize pymilvus search results into a list of field dicts.

    pymilvus 3.0 MilvusClient.search yields Hit dicts with an 'entity' key;
    older/fake clients yield (id, dist, fields) tuples. Shared by every store.
    """
    out = []
    for r in results:
        for hit in r:
            if isinstance(hit, tuple):
                out.append(hit[2])
            else:
                out.append(hit.get("entity", hit))
    return out


class MilvusStore:
    def __init__(self, collection: str, dim: int = 1536, client=None, embedding=None):
        self.collection = collection
        self.dim = dim
        self._client = client
        self._embedding = embedding

    def _get_client(self):
        if self._client is not None:
            return self._client
        from pymilvus import MilvusClient
        from config import get_settings
        s = get_settings()
        self._client = MilvusClient(uri=f"http://{s.milvus_host}:{s.milvus_port}",
                                    user=s.milvus_user, password=s.milvus_password, db_name="default")
        return self._client

    def ensure_collection(self):
        c = self._get_client()
        if not c.has_collection(self.collection):
            self._create(c)
        # Load the collection so search can see sealed-segment data. Without
        # this, MilvusClient.search returns empty (segments not in memory).
        # load_collection on an already-loaded collection is a no-op.
        try:
            c.load_collection(self.collection)
        except Exception as e:
            logger.warning("load_collection failed (search may return empty): %s", e)

    def _create(self, c):
        from pymilvus import CollectionSchema, FieldSchema, DataType
        fields = [
            FieldSchema("id", DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema("session_id", DataType.VARCHAR, max_length=128),
            FieldSchema("user_id", DataType.VARCHAR, max_length=64),
            FieldSchema("role", DataType.VARCHAR, max_length=16),
            FieldSchema("content", DataType.VARCHAR, max_length=4096),
            FieldSchema("embedding", DataType.FLOAT_VECTOR, dim=self.dim),
            FieldSchema("importance", DataType.FLOAT),
            FieldSchema("is_summary", DataType.BOOL),
            FieldSchema("created_at", DataType.VARCHAR, max_length=32),
        ]
        schema = CollectionSchema(fields)
        # 真实：c.create_collection(self.collection, schema=schema); create_index
        # 兼容 fake 的 create_collection(collection_name=...)
        try:
            c.create_collection(collection_name=self.collection)
        except TypeError:
            c.create_collection(self.collection, schema=schema)
            c.create_index(collection_name=self.collection, field_name="embedding",
                           index_type="AUTOINDEX", metric_type="COSINE")

    async def add_message(self, session_id, user_id, role, content, importance=0.5):
        emb = await self._embedding.embed(content)
        c = self._get_client()
        c.insert(self.collection, [{
            "session_id": session_id, "user_id": user_id, "role": role,
            "content": content, "embedding": emb, "importance": importance,
            "is_summary": False, "created_at": datetime.now(timezone.utc).isoformat(),
        }])

    async def search(self, session_id, query, top_k=5):
        """Recall within a single conversation (session-scoped)."""
        safe_sid = _escape_filter_value(session_id)
        return await self._search(filter=f'session_id == "{safe_sid}"',
                                  query=query, top_k=top_k)

    async def search_by_user(self, user_id, query, top_k=5):
        """Long-term recall across all of a user's conversations (user-scoped).

        Used for cross-session memory: "what has this user told me before",
        independent of which DingTalk conversation it happened in.
        """
        safe_uid = _escape_filter_value(user_id)
        return await self._search(filter=f'user_id == "{safe_uid}"',
                                  query=query, top_k=top_k)

    async def _search(self, filter, query, top_k):
        emb = await self._embedding.embed(query)
        c = self._get_client()
        # pymilvus 3.0 MilvusClient.search requires `data` as a list of vectors
        # (data=[emb]); a bare vector raises ParamError "search_data value [...] is illegal".
        results = c.search(self.collection, [emb], filter=filter,
                           limit=top_k, output_fields=["content", "role", "created_at"])
        return _parse_hits(results)
