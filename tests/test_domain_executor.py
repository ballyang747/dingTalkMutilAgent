from types import SimpleNamespace

import pytest
from agents.executor.domain import DomainExecutor


class FakeLLM:
    def __init__(self):
        self.last_messages = None
    async def ainvoke(self, messages):
        self.last_messages = messages
        return SimpleNamespace(content="ok")


@pytest.mark.asyncio
async def test_domain_answer():
    llm = FakeLLM()
    r = await DomainExecutor(llm=llm).answer(user_input="你好")
    assert r == "ok"
    # the user message is in the prompt sent to the LLM
    flat = " ".join(str(m) for m in llm.last_messages)
    assert "你好" in flat


@pytest.mark.asyncio
async def test_domain_empty():
    assert "收到" in await DomainExecutor(llm=FakeLLM()).answer()


@pytest.mark.asyncio
async def test_domain_absorbs_step_kwarg():
    llm = FakeLLM()
    await DomainExecutor(llm=llm).answer(user_input="你好", step="x")
    assert "你好" in " ".join(str(m) for m in llm.last_messages)


@pytest.mark.asyncio
async def test_domain_answer_includes_history():
    """The ANSWER path must pass conversation history to the LLM, else
    'summarize our chat' gets 'no prior conversation'."""
    llm = FakeLLM()
    await DomainExecutor(llm=llm).answer(
        user_input="总结一下以上的对话内容",
        history="[用户] java 和 spring boot 的最新版本\n[助手] Java 21, Spring Boot 4.1.0...")
    flat = " ".join(str(m) for m in llm.last_messages)
    assert "java 和 spring boot" in flat
    assert "总结一下以上的对话内容" in flat
