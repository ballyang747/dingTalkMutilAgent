"""Milvus-backed store for long-term, user-scoped facts.

Distinct from MilvusStore (which keeps conversation messages per session):
this holds curated facts about a user — preferences, background, skills —
keyed by user_id so they survive across conversations. ``client`` and
``embedding`` are injectable for unit tests (no real Milvus required).
"""
import logging
from datetime import datetime, timezone

from agents.memory.milvus_store import _escape_filter_value, _parse_hits

logger = logging.getLogger(__name__)


class UserFactStore:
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
        # Always ensure the vector index exists (collection may be half-created
        # without one). Idempotent — see MilvusStore.ensure_collection.
        self._ensure_index(c)
        try:
            c.load_collection(self.collection)
        except Exception as e:
            logger.warning("load_collection failed (search may return empty): %s", e)

    def _ensure_index(self, c):
        try:
            c.create_index(collection_name=self.collection, field_name="embedding",
                           index_type="AUTOINDEX", metric_type="COSINE")
        except Exception as e:
            logger.debug("create_index skipped: %s", e)

    def _create(self, c):
        from pymilvus import CollectionSchema, FieldSchema, DataType
        fields = [
            FieldSchema("id", DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema("user_id", DataType.VARCHAR, max_length=64),
            FieldSchema("content", DataType.VARCHAR, max_length=4096),
            FieldSchema("kind", DataType.VARCHAR, max_length=32),
            FieldSchema("embedding", DataType.FLOAT_VECTOR, dim=self.dim),
            FieldSchema("created_at", DataType.VARCHAR, max_length=32),
        ]
        schema = CollectionSchema(fields)
        # pymilvus 3.0 needs an explicit schema (else auto-schema requires
        # `dimension` and raises ParamError). See MilvusStore._create.
        try:
            c.create_collection(collection_name=self.collection, schema=schema)
        except TypeError:
            c.create_collection(collection_name=self.collection)

    async def add_fact(self, user_id, content, kind="general"):
        emb = await self._embedding.embed(content)
        c = self._get_client()
        c.insert(self.collection, [{
            "user_id": user_id, "content": content, "kind": kind,
            "embedding": emb,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }])

    async def search_facts(self, user_id, query, top_k=5):
        emb = await self._embedding.embed(query)
        c = self._get_client()
        safe_uid = _escape_filter_value(user_id)
        results = c.search(self.collection, [emb], filter=f'user_id == "{safe_uid}"',
                           limit=top_k, output_fields=["content", "kind", "created_at"])
        return _parse_hits(results)
