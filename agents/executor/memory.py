import re

from agents.memory import format_history

# Leading phrases that ask the bot to remember something — stripped so the
# stored fact is just the content, not the instruction.
_REMEMBER_PREFIXES = [
    "帮我记住", "帮我記住", "请记住", "請記住", "记住", "記住", "记一下", "記一下",
    "remember that", "remember", "note that",
]


def _strip_remember_prefix(text: str) -> str:
    if not text:
        return ""
    lower = text.lower()
    for p in sorted(_REMEMBER_PREFIXES, key=len, reverse=True):
        if lower.startswith(p.lower()):
            return text[len(p):].strip(" :：，,")
    return text.strip()


class MemoryExecutor:
    def __init__(self, store=None, fact_store=None):
        self._store = store
        self._fact_store = fact_store

    async def store(self, session_id="", user_id="", content="", role="user", **ctx):
        if self._store is None:
            return "记忆未启用"
        await self._store.add_message(session_id, user_id, role, content)
        return "已记忆"

    async def recall(self, session_id="", query="", user_input="", **ctx):
        q = query or user_input
        if self._store is None or not q:
            return ""
        hits = await self._store.search(session_id, q)
        # Return a role-marked, deduped, time-sorted string — not the raw
        # list — so downstream synthesize doesn't render a dict repr.
        return format_history(hits)

    async def store_fact(self, user_id="", content="", user_input="", kind="general", **ctx):
        if self._fact_store is None:
            return "长期记忆未启用"
        body = content or _strip_remember_prefix(user_input)
        if not body:
            return "请告诉我要记住什么"
        await self._fact_store.add_fact(user_id, body, kind=kind)
        return f"已记住: {body}"

    async def recall_facts(self, user_id="", query="", user_input="", **ctx):
        q = query or user_input
        if self._fact_store is None or not q:
            return ""
        hits = await self._fact_store.search_facts(user_id, q)
        return format_history(hits)
