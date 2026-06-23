class MemoryExecutor:
    def __init__(self, store=None):
        self._store = store
    async def store(self, session_id="", user_id="", content="", role="user", **ctx):
        if self._store is None:
            return "记忆未启用"
        await self._store.add_message(session_id, user_id, role, content)
        return "已记忆"
    async def recall(self, session_id="", query="", user_input="", **ctx):
        q = query or user_input
        if self._store is None or not q:
            return ""
        return await self._store.search(session_id, q)
