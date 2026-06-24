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


def _decay_half_life_days() -> float:
    """Recency decay half-life (days), read from settings with a sane default.

    Kept as a function (not cached) so tests that flip the setting are seen.
    """
    try:
        from config import get_settings
        return float(get_settings().memory_decay_half_life_days)
    except Exception:
        return 7.0


def _flush(c, collection_name: str):
    """Flush inserted/deleted rows so scalar ``query`` can see them.

    Milvus puts new inserts into a growing segment that vector ``search`` reads
    immediately, but scalar ``query`` (used by count_messages / list_messages
    for the rolling-summary path) only sees sealed segments — so without a
    flush, count/list undercount and summarize can't find the oldest rows.
    Best-effort: silently skipped if the client doesn't support flush.
    """
    try:
        c.flush(collection_name)
    except Exception:
        pass


def _ensure_vector_index(c, collection_name: str):
    """Create the embedding vector index if missing. Idempotent.

    pymilvus 3.0 changed ``create_index`` to require an ``IndexParams`` object
    (built via ``MilvusClient.prepare_index_params().add_index(...)``); passing
    ``index_type``/``metric_type`` as kwargs is silently ignored and creates
    no index, which makes ``load_collection`` fail with "index not found".

    pymilvus also allows at most one index per field, so we must check
    ``list_indexes`` first — calling ``create_index`` on an already-indexed
    field raises a noisy ERROR traceback (logged by pymilvus itself) on every
    startup, even though we'd swallow the exception.
    """
    try:
        if c.list_indexes(collection_name, field_name="embedding"):
            return  # index already exists — nothing to do
    except Exception:
        pass  # client doesn't support list_indexes (e.g. test fakes) — proceed
    from pymilvus import MilvusClient
    index_params = MilvusClient.prepare_index_params()
    index_params.add_index(field_name="embedding", index_type="AUTOINDEX", metric_type="COSINE")
    try:
        c.create_index(collection_name=collection_name, index_params=index_params)
    except Exception as e:
        # Index already exists, or client doesn't support it — safe to ignore.
        logger.debug("create_index skipped: %s", e)


def _parse_hits(results) -> list:
    """Normalize pymilvus search results into a list of field dicts.

    pymilvus 3.0 MilvusClient.search yields Hit dicts with an 'entity' key;
    older/fake clients yield (id, dist, fields) tuples. Shared by every store.
    Attaches ``_distance`` (similarity) and ``_id`` so the re-ranker can blend
    them and so callers can delete summarized rows by id.
    """
    out = []
    for r in results:
        for hit in r:
            if isinstance(hit, tuple):
                _id, dist, fields = hit
                fields = dict(fields)
                fields["_id"] = _id
                fields["_distance"] = dist
            else:
                fields = dict(hit.get("entity", hit))
                fields["_id"] = hit.get("id")
                fields["_distance"] = hit.get("distance")
            out.append(fields)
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
        # Always make sure the vector index exists — a collection can land in
        # a half-created state (exists but no index) after a failed/interrupted
        # create, which makes load_collection fail with "index not found".
        # create_index is idempotent: a "already exists" error is ignored.
        self._ensure_index(c)
        # Load the collection so search can see sealed-segment data. Without
        # this, MilvusClient.search returns empty (segments not in memory).
        # load_collection on an already-loaded collection is a no-op.
        try:
            c.load_collection(self.collection)
        except Exception as e:
            logger.warning("load_collection failed (search may return empty): %s", e)

    def _ensure_index(self, c):
        _ensure_vector_index(c, self.collection)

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
        # pymilvus 3.0 MilvusClient.create_collection enters auto-schema mode
        # (which requires `dimension`) when no schema is supplied — pass our
        # explicit schema so it doesn't raise ParamError. Fake clients that
        # only accept collection_name still work (schema is just an extra kwarg).
        try:
            c.create_collection(collection_name=self.collection, schema=schema)
        except TypeError:
            c.create_collection(collection_name=self.collection)

    async def add_message(self, session_id, user_id, role, content, importance=None):
        # Auto-score importance (heuristic) when the caller doesn't supply one,
        # so the decay re-ranker has signal without an extra LLM call.
        if importance is None:
            from agents.memory import score_importance
            importance = score_importance(content)
        emb = await self._embedding.embed(content)
        c = self._get_client()
        c.insert(self.collection, [{
            "session_id": session_id, "user_id": user_id, "role": role,
            "content": content, "embedding": emb, "importance": importance,
            "is_summary": False, "created_at": datetime.now(timezone.utc).isoformat(),
        }])
        _flush(c, self.collection)  # make scalar query (count/list) see the new row

    async def search(self, session_id, query, top_k=5, emb=None):
        """Recall within a single conversation (session-scoped).

        ``emb`` lets a caller pass a pre-computed query embedding so multiple
        searches (e.g. conversation + facts) share one embedding call.
        """
        safe_sid = _escape_filter_value(session_id)
        return await self._search(filter=f'session_id == "{safe_sid}"',
                                  query=query, top_k=top_k, emb=emb)

    async def search_by_user(self, user_id, query, top_k=5, emb=None):
        """Long-term recall across all of a user's conversations (user-scoped).

        Used for cross-session memory: "what has this user told me before",
        independent of which DingTalk conversation it happened in.
        """
        safe_uid = _escape_filter_value(user_id)
        return await self._search(filter=f'user_id == "{safe_uid}"',
                                  query=query, top_k=top_k, emb=emb)

    async def _search(self, filter, query, top_k, emb=None):
        from agents.memory import rerank_hits
        if emb is None:
            emb = await self._embedding.embed(query)
        c = self._get_client()
        # pymilvus 3.0 MilvusClient.search requires `data` as a list of vectors
        # (data=[emb]); a bare vector raises ParamError "search_data value [...] is illegal".
        # Fetch a wider window then re-rank by similarity * importance * recency
        # so recall prefers memorable, recent turns over old noise. The decay
        # half-life is read from settings (default 7 days).
        fetch_k = top_k * 2 if top_k else top_k
        results = c.search(self.collection, [emb], filter=filter,
                           limit=fetch_k, output_fields=["content", "role", "created_at", "importance"])
        hits = _parse_hits(results)
        half_life = _decay_half_life_days()
        return rerank_hits(hits, half_life_days=half_life)[:top_k]

    # --- rolling summary support (C2) ---

    async def count_messages(self, session_id):
        """Number of non-summary messages in a session (for the summary trigger)."""
        c = self._get_client()
        safe_sid = _escape_filter_value(session_id)
        rows = c.query(self.collection,
                       filter=f'session_id == "{safe_sid}" and is_summary == false',
                       output_fields=["id"], limit=16384)
        return len(rows)

    async def list_messages(self, session_id, limit=10, order="asc"):
        """Return up to ``limit`` non-summary messages, oldest-first by default.

        pymilvus query doesn't sort reliably, so we fetch and sort client-side
        by created_at. ``_id`` is attached so callers can delete the originals.
        """
        c = self._get_client()
        safe_sid = _escape_filter_value(session_id)
        rows = c.query(self.collection,
                       filter=f'session_id == "{safe_sid}" and is_summary == false',
                       output_fields=["content", "role", "created_at", "importance", "id"],
                       limit=16384)
        rows.sort(key=lambda r: r.get("created_at") or "", reverse=(order == "desc"))
        out = rows[:limit]
        for r in out:
            r["_id"] = r.get("id")
        return out

    async def recent_messages(self, session_id, limit=10):
        """Newest N messages in chronological (oldest-first) order.

        Unlike vector ``search`` (which returns semantically-similar messages),
        this returns the actual conversation flow — what multi-turn continuity
        needs. Used by build_context so "summarize our chat" sees the real
        recent turns, not just messages similar to the latest one.
        """
        rows = await self.list_messages(session_id, limit=limit, order="desc")
        rows.reverse()  # newest-first → oldest-first for display
        return rows

    async def add_summary(self, session_id, user_id, content):
        emb = await self._embedding.embed(content)
        c = self._get_client()
        c.insert(self.collection, [{
            "session_id": session_id, "user_id": user_id, "role": "system",
            "content": content, "embedding": emb, "importance": 1.0,
            "is_summary": True, "created_at": datetime.now(timezone.utc).isoformat(),
        }])
        _flush(c, self.collection)

    async def delete_messages(self, ids):
        if not ids:
            return
        c = self._get_client()
        c.delete(self.collection, ids=ids)
        _flush(c, self.collection)  # make scalar query stop seeing deleted rows
