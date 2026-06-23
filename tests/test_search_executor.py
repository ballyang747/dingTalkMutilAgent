import pytest
from agents.executor.search import SearchExecutor


class FakeLLM:
    async def ainvoke(self, q):
        class R:
            content = f"answer:{q}"
        return R


@pytest.mark.asyncio
async def test_search_uses_query():
    r = await SearchExecutor(llm=FakeLLM()).search_web(query="天气")
    assert r == "answer:天气"


@pytest.mark.asyncio
async def test_search_fallback_user_input():
    r = await SearchExecutor(llm=FakeLLM()).search_web(user_input="天气")
    assert r == "answer:天气"


@pytest.mark.asyncio
async def test_search_empty():
    assert "关键词" in await SearchExecutor(llm=FakeLLM()).search_web()


@pytest.mark.asyncio
async def test_search_absorbs_step_kwarg():
    # Dispatcher merges step.args AND keeps `step` key; **ctx must absorb it.
    r = await SearchExecutor(llm=FakeLLM()).search_web(query="天气", step="x")
    assert r == "answer:天气"
