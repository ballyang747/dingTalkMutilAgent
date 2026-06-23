import pytest
from agents.executor.domain import DomainExecutor


class FakeLLM:
    async def ainvoke(self, q):
        class R:
            content = f"reply:{q}"
        return R


@pytest.mark.asyncio
async def test_domain_answer():
    r = await DomainExecutor(llm=FakeLLM()).answer(user_input="你好")
    assert r == "reply:你好"


@pytest.mark.asyncio
async def test_domain_empty():
    assert "收到" in await DomainExecutor(llm=FakeLLM()).answer()


@pytest.mark.asyncio
async def test_domain_absorbs_step_kwarg():
    r = await DomainExecutor(llm=FakeLLM()).answer(user_input="你好", step="x")
    assert r == "reply:你好"
