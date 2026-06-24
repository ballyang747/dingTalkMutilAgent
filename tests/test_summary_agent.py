"""Tests for SummaryAgent + maybe_summarize (rolling summary of long sessions)."""
import pytest
from agents.summary_agent import SummaryAgent, SummaryOutput, maybe_summarize


class FakeLLM:
    def __init__(self, payload):
        self.payload = payload
    def with_structured_output(self, schema):
        outer = self
        class _Bound:
            async def ainvoke(self, messages):
                return outer.payload
        return _Bound()


@pytest.mark.asyncio
async def test_summarize_returns_string():
    llm = FakeLLM(SummaryOutput(summary="用户问了部署，助手给了步骤"))
    out = await SummaryAgent(llm=llm).summarize([{"role": "user", "content": "怎么部署？"}])
    assert out == "用户问了部署，助手给了步骤"


@pytest.mark.asyncio
async def test_summarize_empty_messages_returns_empty():
    out = await SummaryAgent(llm=FakeLLM(SummaryOutput(summary="x"))).summarize([])
    assert out == ""


@pytest.mark.asyncio
async def test_summarize_fallback_on_llm_failure():
    class BadLLM:
        def with_structured_output(self, schema):
            class _Bound:
                async def ainvoke(self, messages):
                    raise RuntimeError("boom")
            return _Bound()
    out = await SummaryAgent(llm=BadLLM()).summarize([{"role": "user", "content": "hi"}])
    assert out == ""


def test_system_prompt_contains_json_keyword():
    from agents.summary_agent import SYSTEM_PROMPT
    assert "json" in SYSTEM_PROMPT.lower()


# --- maybe_summarize orchestration ---

class FakeStore:
    def __init__(self, count=0, oldest=None):
        self._count = count
        self._oldest = oldest or []
        self.summaries = []
        self.deleted = []
    async def count_messages(self, sid):
        return self._count
    async def list_messages(self, sid, limit=10, order="asc"):
        return list(self._oldest)[:limit]
    async def add_summary(self, sid, uid, content):
        self.summaries.append(content)
    async def delete_messages(self, ids):
        self.deleted.extend(ids or [])


class FakeSummaryAgent:
    def __init__(self, out="SUMMARY"):
        self.out = out
    async def summarize(self, msgs):
        return self.out


@pytest.mark.asyncio
async def test_maybe_summarize_noop_below_threshold():
    fs = FakeStore(count=5)
    out = await maybe_summarize(fs, "s1", "u1", FakeSummaryAgent(), threshold=20, batch=10)
    assert out is None
    assert fs.summaries == []
    assert fs.deleted == []


@pytest.mark.asyncio
async def test_maybe_summarize_compresses_oldest():
    old = [{"_id": 1, "content": "a"}, {"_id": 2, "content": "b"}]
    fs = FakeStore(count=25, oldest=old)
    out = await maybe_summarize(fs, "s1", "u1", FakeSummaryAgent("摘要"), threshold=20, batch=10)
    assert out == "摘要"
    assert fs.summaries == ["摘要"]
    assert fs.deleted == [1, 2]


@pytest.mark.asyncio
async def test_maybe_summarize_preserves_originals_when_summary_empty():
    """If the LLM returns no summary, do NOT delete the originals — safer."""
    fs = FakeStore(count=25, oldest=[{"_id": 1, "content": "a"}])
    out = await maybe_summarize(fs, "s1", "u1", FakeSummaryAgent(""), threshold=20, batch=10)
    assert out is None
    assert fs.summaries == []
    assert fs.deleted == []


@pytest.mark.asyncio
async def test_maybe_summarize_noop_without_store_or_agent():
    out1 = await maybe_summarize(None, "s1", "u1", FakeSummaryAgent())
    out2 = await maybe_summarize(FakeStore(count=999), "s1", "u1", None)
    assert out1 is None and out2 is None


@pytest.mark.asyncio
async def test_maybe_summarize_uses_provided_count_skips_count_query():
    """When count is supplied (e.g. from the in-memory counter), the slow
    count_messages Milvus query must NOT run — it was 10s/turn when called
    every turn."""
    class CountTrackingStore(FakeStore):
        def __init__(self):
            super().__init__(count=999, oldest=[{"_id": 1, "content": "a"}])
            self.count_calls = 0
        async def count_messages(self, sid):
            self.count_calls += 1
            return 999

    fs = CountTrackingStore()
    out = await maybe_summarize(fs, "s1", "u1", FakeSummaryAgent("S"),
                                threshold=20, batch=10, count=25)
    assert out == "S"
    assert fs.count_calls == 0  # count_messages skipped
    assert fs.summaries == ["S"]
