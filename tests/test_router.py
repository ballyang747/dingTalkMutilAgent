from types import SimpleNamespace

import pytest
from agents.router import Router, SYSTEM_PROMPT
from agents.structured_output import ReasonerOutput


class FakeLLM:
    def __init__(self, content):
        self.content = content
    async def ainvoke(self, messages):
        return SimpleNamespace(content=self.content)


@pytest.mark.asyncio
async def test_classify_parses_json():
    llm = FakeLLM('{"action": "SEARCH_WEB", "intent": "web_search"}')
    r = await Router(llm=llm).classify("查天气", {})
    assert r.action == "SEARCH_WEB"


@pytest.mark.asyncio
async def test_classify_parses_json_with_surrounding_prose():
    llm = FakeLLM('好的，分类结果：\n{"action": "WRITE_TODO", "intent": "todo"}\n以上。')
    r = await Router(llm=llm).classify("加个待办", {})
    assert r.action == "WRITE_TODO"


@pytest.mark.asyncio
async def test_classify_tolerates_extra_fields():
    llm = FakeLLM('{"action": "QUERY_TODO", "intent": "todo", "extra": "ignored"}')
    r = await Router(llm=llm).classify("我的待办", {})
    assert r.action == "QUERY_TODO"


@pytest.mark.asyncio
async def test_classify_falls_back_to_answer_on_failure():
    class BadLLM:
        async def ainvoke(self, messages):
            raise RuntimeError("boom")
    r = await Router(llm=BadLLM()).classify("随便", {})
    assert r.action == "ANSWER"


@pytest.mark.asyncio
async def test_classify_falls_back_on_unparseable_text():
    llm = FakeLLM("我无法理解")
    r = await Router(llm=llm).classify("x", {})
    assert r.action == "ANSWER"


def test_system_prompt_contains_json_keyword():
    """DashScope json_mode requires the literal word 'json' in the messages."""
    assert "json" in SYSTEM_PROMPT.lower()


@pytest.mark.asyncio
async def test_classify_wiki_ingest():
    llm = FakeLLM('{"action": "WIKI_INGEST", "intent": "wiki_archive"}')
    r = await Router(llm=llm).classify("归档这篇文章: ...", {})
    assert r.action == "WIKI_INGEST"


@pytest.mark.asyncio
async def test_classify_wiki_query():
    llm = FakeLLM('{"action": "WIKI_QUERY", "intent": "wiki_query"}')
    r = await Router(llm=llm).classify("知识库里关于 Rust 的内容", {})
    assert r.action == "WIKI_QUERY"


@pytest.mark.asyncio
async def test_classify_wiki_lint():
    llm = FakeLLM('{"action": "WIKI_LINT", "intent": "wiki_lint"}')
    r = await Router(llm=llm).classify("检查一下知识库健康", {})
    assert r.action == "WIKI_LINT"
