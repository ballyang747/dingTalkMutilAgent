"""Tests for FactExtractor — the per-turn LLM pass that pulls memorable
facts out of a user message (mem0-style auto extraction)."""
import pytest
from agents.fact_extractor import FactExtractor, FactExtraction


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
async def test_extract_returns_facts():
    llm = FakeLLM(FactExtraction(facts=["喜欢用 python", "角色是後端工程師"]))
    facts = await FactExtractor(llm=llm).extract("我喜欢用 python，我是後端工程師")
    assert facts == ["喜欢用 python", "角色是後端工程師"]


@pytest.mark.asyncio
async def test_extract_accepts_dict_payload():
    llm = FakeLLM({"facts": ["喜欢深色主题"]})
    facts = await FactExtractor(llm=llm).extract("我喜欢深色主题")
    assert facts == ["喜欢深色主题"]


@pytest.mark.asyncio
async def test_extract_empty_input_returns_empty():
    facts = await FactExtractor(llm=FakeLLM(FactExtraction(facts=["x"]))).extract("")
    assert facts == []


@pytest.mark.asyncio
async def test_extract_strips_empties_and_whitespace():
    llm = FakeLLM(FactExtraction(facts=["  喜欢python  ", "", "   "]))
    facts = await FactExtractor(llm=llm).extract("msg")
    assert facts == ["喜欢python"]


@pytest.mark.asyncio
async def test_extract_fallback_on_llm_failure():
    class BadLLM:
        def with_structured_output(self, schema):
            class _Bound:
                async def ainvoke(self, messages):
                    raise RuntimeError("boom")
            return _Bound()
    facts = await FactExtractor(llm=BadLLM()).extract("anything")
    assert facts == []


def test_system_prompt_contains_json_keyword():
    """DashScope json_mode requires the literal word 'json' in the messages."""
    from agents.fact_extractor import SYSTEM_PROMPT
    assert "json" in SYSTEM_PROMPT.lower()
