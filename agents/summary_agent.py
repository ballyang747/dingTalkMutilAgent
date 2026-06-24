"""Rolling summary for long conversations.

When a session accumulates more than a threshold of messages, the oldest
batch is compressed by an LLM into a single ``is_summary`` row and the
originals are deleted — so recall over a long session isn't dominated by
many fragmented old turns. ``maybe_summarize`` is the best-effort trigger
called once per turn from ``build_context``.
"""
import logging

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class SummaryOutput(BaseModel):
    summary: str = Field(default="", description="对话消息的简明摘要")


SYSTEM_PROMPT = """把以下对话消息压缩成一段简明摘要（2-4 句）。
要求:
- 保留关键事实、用户意图、已做的决策、未完成的待办。
- 丢弃寒暄、重复内容、已过期的一次性信息。
- 用第三人称客观陈述，不要逐条复述。
以 JSON 格式输出结构化结果。"""


class SummaryAgent:
    def __init__(self, llm=None):
        self._llm = llm

    def _get_llm(self):
        if self._llm is not None:
            return self._llm
        from agents.llm import get_llm
        self._llm = get_llm()
        return self._llm

    async def summarize(self, messages: list) -> str:
        if not messages:
            return ""
        body = "\n".join(
            f"[{m.get('role', 'user')}] {m.get('content', '')}" for m in messages
        )
        try:
            bound = self._get_llm().with_structured_output(SummaryOutput)
            result = await bound.ainvoke([("system", SYSTEM_PROMPT), ("human", body)])
        except Exception as e:
            logger.warning("summarize failed: %s", e)
            return ""
        if isinstance(result, SummaryOutput):
            return result.summary.strip()
        if isinstance(result, dict):
            return (result.get("summary", "") or "").strip()
        return ""


async def maybe_summarize(store, session_id, user_id, summary_agent,
                          threshold: int = 20, batch: int = 10, count: int = None):
    """Compress the oldest ``batch`` messages into one summary if the session
    has more than ``threshold`` non-summary messages.

    Best-effort: any error or below-threshold state is a no-op. Crucially, if
    the LLM returns an empty summary the originals are NOT deleted (we'd rather
    keep raw messages than lose them to a failed compression). Returns the
    summary text, or None if nothing was summarized.

    ``count`` lets the caller pass a pre-computed message count (e.g. from an
    in-memory counter) so we can skip the ``count_messages`` Milvus query —
    that query was the dominant build_context cost (10s/turn) when run every
    turn.
    """
    if not store or not summary_agent:
        return None
    if count is None:
        try:
            count = await store.count_messages(session_id)
        except Exception as e:
            logger.warning("count_messages failed: %s", e)
            return None
    if count <= threshold:
        return None
    try:
        old = await store.list_messages(session_id, limit=batch, order="asc")
    except Exception as e:
        logger.warning("list_messages failed: %s", e)
        return None
    if not old:
        return None
    summary = await summary_agent.summarize(old)
    if not summary:
        return None
    try:
        await store.add_summary(session_id, user_id, summary)
        ids = [m.get("_id") for m in old if m.get("_id") is not None]
        if ids:
            await store.delete_messages(ids)
    except Exception as e:
        logger.warning("summary persist/delete failed: %s", e)
        return None
    return summary
