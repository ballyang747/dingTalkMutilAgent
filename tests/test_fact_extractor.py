"""Tests for FactExtractor — the per-turn LLM pass that pulls memorable
facts out of a user message (mem0-style auto extraction).

FactExtractor uses a plain ainvoke + JSON parse (NOT with_structured_output,
which hangs on DashScope for the single-list-field schema). These fakes
return a ``content`` string mimicking the LLM reply.
"""
from types import SimpleNamespace

import pytest
from agents.fact_extractor import FactExtractor, SYSTEM_PROMPT


class FakeLLM:
    def __init__(self, content):
        self.content = content
    async def ainvoke(self, messages):
        return SimpleNamespace(content=self.content)


@pytest.mark.asyncio
async def test_extract_returns_facts():
    llm = FakeLLM('{"facts": ["喜欢用 python", "角色是後端工程師"]}')
    facts = await FactExtractor(llm=llm).extract("我喜欢用 python，我是後端工程師")
    assert facts == ["喜欢用 python", "角色是後端工程師"]


@pytest.mark.asyncio
async def test_extract_bare_array_form():
    """DashScope sometimes returns a bare array instead of {"facts": [...]}."""
    llm = FakeLLM('["喜欢 python"]')
    facts = await FactExtractor(llm=llm).extract("msg")
    assert facts == ["喜欢 python"]


@pytest.mark.asyncio
async def test_extract_empty_array():
    llm = FakeLLM('[]')
    facts = await FactExtractor(llm=llm).extract("msg")
    assert facts == []


@pytest.mark.asyncio
async def test_extract_empty_input_returns_empty():
    facts = await FactExtractor(llm=FakeLLM('["x"]')).extract("")
    assert facts == []


@pytest.mark.asyncio
async def test_extract_strips_empties_and_whitespace():
    llm = FakeLLM('{"facts": ["  喜欢python  ", "", "   "]}')
    facts = await FactExtractor(llm=llm).extract("msg")
    assert facts == ["喜欢python"]


@pytest.mark.asyncio
async def test_extract_handles_prose_around_json():
    llm = FakeLLM('好的，结果如下：\n{"facts": ["喜欢深色主题"]}\n以上。')
    facts = await FactExtractor(llm=llm).extract("msg")
    assert facts == ["喜欢深色主题"]


@pytest.mark.asyncio
async def test_extract_handles_list_content():
    """Some providers return content as a list of parts; join before parsing."""
    llm = FakeLLM(None)
    llm.content = ['{"facts": ["x"]}']
    facts = await FactExtractor(llm=llm).extract("msg")
    assert facts == ["x"]


@pytest.mark.asyncio
async def test_extract_failure_returns_empty():
    class BadLLM:
        async def ainvoke(self, messages):
            raise RuntimeError("boom")
    facts = await FactExtractor(llm=BadLLM()).extract("msg")
    assert facts == []


def test_system_prompt_contains_json_keyword():
    """DashScope json_mode requires the literal word 'json' in the messages."""
    assert "json" in SYSTEM_PROMPT.lower()
