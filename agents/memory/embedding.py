"""Embedding service backed by DashScope (OpenAI-compatible) embeddings.

Exposes a unified ``create(model, input)`` interface for both the injected
fake test client and the real ``AsyncOpenAI`` (wrapped in ``_Adapter``).
"""
import logging

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, api_key: str, base: str, model: str, dim: int = 1536, client=None):
        self.api_key = api_key
        self.base = base
        self.model = model
        self.dim = dim
        self._client = client

    def _get_client(self):
        if self._client is not None:
            return self._client
        from openai import AsyncOpenAI
        raw = AsyncOpenAI(api_key=self.api_key, base_url=self.base)

        class _Adapter:
            async def create(self, model, input):
                r = await raw.embeddings.create(model=model, input=input)
                return {"data": [{"embedding": d.embedding} for d in r.data]}

        self._client = _Adapter()
        return self._client

    async def embed(self, text: str) -> list[float]:
        res = await self._get_client().create(model=self.model, input=text)
        return res["data"][0]["embedding"]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        res = await self._get_client().create(model=self.model, input=texts)
        data = res["data"]
        return [d["embedding"] for d in data]
